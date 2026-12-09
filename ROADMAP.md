# Roadmap

Plans for Ristretto's further development, grouped by area. They are directions rather than
commitments; the order within a section does not imply priority.

## Package and maintenance

### Load time

`using Ristretto` takes about 2 s with the PrecompileTools workload (`src/precompile.jl`), which
makes the first solve fast; `precompile_workload = false` in `LocalPreferences.toml` turns it
off. The aim is 0.5–1 s:

- The workload compiles the serial paths only, so with 8 threads the first solve still takes
  7–8 s. Covering the threaded paths would remove most of that.
- About half of the load is Ristretto's own package image, most of it the workload, so trimming
  dependencies alone cannot reach the aim.
- SparseArrays arrives through StatsBase (Ristretto uses only its weighted sampling, which a small
  helper can replace), IterativeSolvers (only the vendored ProximalOperators' iterative quadratic
  and least-squares functions call its CG) and the vendored ProximalOperators' direct and sparse
  functions (`quadraticDirect`, `leastSquaresDirect`, `IndAffine`, `IndGraph`,
  `epicomposeQuadratic`). Dropping it needs all three removed or made dense-only.
- Optional features are switched off through Preferences.jl opt-outs rather than package
  extensions, since an extension cannot add new names and it is not obvious to users which package
  enables which feature. File export stays in package extensions.
- If measurements justify it, the package could be split into simulation / preprocessing and
  reconstruction / post-processing packages over a shared core. The heavy dependencies (FFTs,
  NFFT, the operator stack) are shared by both halves, so the deciding measurement is how much of
  the package image belongs to code a reconstruction-only user never calls (a per-file breakdown
  with PkgCacheInspector).

### Vendored packages

The comments in the vendored packages are to be shortened on the fork branches that own the code,
including the ones that still name the package by an earlier abbreviation. A trademark check of
the name precedes registration.

### Upstream reports

To be reported upstream: complex broadcast on RecursiveArrayTools' `ArrayPartition` (its
`norm`/`dot` belong in the existing RecursiveArrayTools#676); slow N-d broadcast with a small
leading dimension, with a minimal reproducer. The JET constant-propagation workaround
(`@constprop :none` in AbstractOperators) matches a JET issue that is closed as fixed, so it is
to be removed if the `:jet` items pass without it.
### Internal design

Each of these changes a design rather than a few lines, so each needs a decision first.

- **A carrier for components.** The component path uses `ReconImage` for its intermediate results,
  with an empty `Header()`; `_with_header` (`reconstruct.jl`) then has to tell a `ReconImage` from a
  plain array to put the real header in. As a result, `ReconImage` also means "has components":
  `stack_slices_like` and `maybe_rescale_results!` on a `ReconImage` call `components(img)`, which throws for one
  without components, and an `on_iteration` callback receives a header-less `ReconImage` on the
  component path but a bare `NamedDimsArray` on the plain path. A small internal carrier (the total
  plus a `NamedTuple` of components), or dispatch on `ReconImage{…, <:NamedTuple}`, would attach the
  header in one place and hand callbacks the same type on both paths.
- **`tags` as an ordinary header field.** `tags` is a third kind of key next to the known keys and
  `extra`; its `k === :tags` branch is repeated in `_isset`, `_getkey`, `setindex!`, `delete!` and
  `_set_keys`, and `_HEADER_KNOWN_KEYS` repeats `fieldnames(Header)`. One "unset" rule over
  `fieldnames(Header)` would make `tags` a plain field.
- **Saver registration.** The NIfTI and DICOM extensions' `__init__` both register the saver and
  move it to the front of FileIO's list. A shared helper in `src/export/export.jl` becomes worth
  adding with a third format.
- **Math syntax of the tutorials.** `docs/make.jl` rewrites notebook-style `$x$`/`$$x$$` into
  Documenter math with hand-written regexes (`documenter_math`, `_math_prose`). Literate converts
  the other way by default (`Literate.notebook` turns ```` ```math ```` blocks and ``` ``x`` ``` into
  `$$…$$` and `$x$`), so writing the scripts in Documenter syntax would remove the post-processing
  step, at the cost of rewriting the math in every tutorial.

## Performance

- **CUDA graphs for small GPU solves.** Small 2D solves (TV, for example) are launch-bound on a
  GPU: an iteration issues hundreds of small kernels and the device is idle most of the time.
  The operator applications contain no host synchronization and can be captured as CUDA graphs
  already; a per-operator capture in the GPU extension would remove part of the launch overhead
  without touching the algorithms. Capturing a whole iteration requires that it does not read
  scalars back to the host, as CG's step sizes, the residual norms, the stopping tests and the
  restart rules do now; those would have to stay on the device as 0-dimensional arrays, with the
  stopping test checked every few iterations.
- **Quasi-Newton solvers.** PANOC, PANOCplus and ZeroFPR (already in ProximalAlgorithms) are to be
  compared with FISTA and POGM by time to accuracy. They do not work with LLR or PlugAndPlay. They
  receive the data term as a function composed with the encoding operator, whose value and
  gradient differ in scale by the image size, since Ristretto's Fourier `'` is Aᴴ/N; their line
  searches compare the two, so this has to be fixed before the comparison means anything. They
  also report no metrics to `on_iteration`.
- **NFFT.** The vendored NFFT adds one feature on top of NFFT.jl's main branch, a plan whose
  frames each have their own nodes (batched NFFT with a different trajectory per slice or frame),
  discussed in [JuliaMath/NFFT.jl#190](https://github.com/JuliaMath/NFFT.jl/issues/190); the aim is
  to upstream it.
- **Threaded vector updates in CG and ADMM.** CG's and ADMM's level-1 work (axpy-style updates,
  dot products, norms) runs on BLAS, serially unless a large CG step is granted BLAS threads.
  Running it in fixed-size chunks on Julia's threads instead, within the NestedThreading budget and
  with the partial sums added in chunk order (so the result does not depend on the thread count),
  was expected to shorten large solves such as 3D TV when the threads span several NUMA domains.
  An implementation is on the `perf/threaded-vector-updates` branches of Ristretto and of the
  ProximalAlgorithms fork, rebased onto ADMM's budgeted block loop; on a shared test node it was
  slower than BLAS within one domain and across two, so its adoption waits for a measurement on a
  whole, quiet node with a solve dominated by level-1 work. Inside a budgeted block loop the
  updates could also use each block's share of the threads.


## New methods

### Learned reconstruction

In a separate package, so it never affects the core's load time: ChainRules `rrule`s for the
operators (using the true adjoint, since Ristretto's Fourier `'` is Aᴴ/N); pretrained denoisers
(e.g. SNRAware, Hugging Face weights) through the existing `PlugAndPlay` and as post-processing;
MoDL/VarNet in Lux with fastMRI weight import; RAKI; implicit neural representations; diffusion
models (via PythonCall); transformers (import only). Weight licenses are checked one by one.
Unrolled networks (VarNet: Hammernik et al., MRM 2018, doi:10.1002/mrm.26977; MoDL: Aggarwal et
al., IEEE TMI 2019, doi:10.1109/TMI.2018.2865356) train the regularizer and the step sizes end to
end through the forward operator, an execution model `reconstruct` does not have; that is why
they belong in their own package.

### Post-processing

Phase unwrapping, geometric distortion correction, DC artifact removal, Gaussian smoothing, Dixon,
QSM and MR fingerprinting, preferably by integrating existing packages whose licenses allow it.
Water–fat separation: a multi-echo signal model with multi-peak fat and a field map, IDEAL (Reeder
et al., doi:10.1002/mrm.20624) and graph-cut field-map estimation (Hernando et al.,
doi:10.1002/mrm.22177). Joint water/fat/field-map estimation is non-linear and depends on the
solver strategy of joint image and sensitivity estimation (below).

### Motion correction and self-navigation

Retrospective rigid autofocusing, joint image and motion estimation, navigator-based correction,
and motion-compensated dynamic reconstruction with registration in the loop. Self-navigation
signals (respiratory or cardiac, e.g. from repeated k-space centre samples) would drive binning
and motion-resolved reconstruction: the reconstruction half of XD-GRASP (Feng et al.,
doi:10.1002/mrm.25665) is already expressible with `TemporalTotalVariation` over the motion-state
dimensions, while the self-gating signal, the sorting into motion states and the per-bin
trajectories are not yet. PROPELLER / BLADE belongs here as well: blade-wise rotation, translation
and phase estimation from the commonly sampled k-space centre, correlation weighting or rejection
of corrupted blades, then gridding (Pipe,
doi:10.1002/(SICI)1522-2594(199911)42:5<963::AID-MRM17>3.0.CO;2-L).

### Joint image and sensitivity estimation (JSENSE, NLINV)

Estimating the image and the coil sensitivities together instead of calibrating the maps first:
JSENSE (Ying & Sheng, doi:10.1002/mrm.21245) alternates between the two; NLINV (Uecker et al.,
doi:10.1002/mrm.21691) solves the bilinear problem by the iteratively regularized Gauss–Newton
method. The non-linear solver strategy (an IRGNM in Ristretto, an alternating layer over the
existing linear solvers, or a general non-linear optimizer) is open, and the choice also shapes
water–fat separation and model-based parameter mapping.

### B₀ off-resonance correction

A forward operator with off-resonance (and optionally R₂* decay) during the readout, made fast by
time segmentation or multi-frequency interpolation into a short sum of NFFTs (Sutton, Noll &
Fessler, doi:10.1109/TMI.2002.808360; Man et al., doi:10.1002/mrm.1910370523; Fessler et al.,
doi:10.1109/TSP.2005.853152), supplied
through the method's `signal_model` like `TemporalBasis`. Model factors stay on the method, so one
acquisition can be reconstructed with and without correction.

### EPI Nyquist ghost correction

Even/odd echo phase correction from navigator lines, as a preprocessing step that returns a
corrected `AcquisitionInfo` (Hu & Le, doi:10.1002/mrm.1910360126), followed by entropy-based and
reference-free variants. Two steps precede it, since Ristretto does neither yet: reversing the
lines acquired with negative readout polarity (`ACQ_IS_REVERSE` in MRD), and regridding
ramp-sampled readouts (Bruder et al., doi:10.1002/mrm.1910230211). The examples include EPI data to
test it on.

### Virtual conjugate coils

The conjugate of the point-reflected k-space as extra virtual channels, so that SENSE and GRAPPA
exploit the phase constraint of partial Fourier without an explicit phase estimate (Blaimer et al.,
doi:10.1002/mrm.21652).

### Simultaneous multi-slice

SMS encoding with blipped-CAIPI shifts and slice-GRAPPA / split slice-GRAPPA (Setsompop et al.,
doi:10.1002/mrm.23097; Cauley et al., doi:10.1002/mrm.24898). Slices are then no longer separable,
so task splitting has to treat the slice dimension as coupled, as `get_affected_dims` does for a
regularizer, or split over groups of simultaneously excited slices; it also assumes that the
k-space has as many slices as the image, which SMS data do not.

### Model-based parameter mapping

T₁, T₂ and T₂* maps estimated directly from k-space through a signal equation in the forward
model, instead of fitting reconstructed contrast images (Block, Uecker & Frahm,
doi:10.1109/TMI.2009.2023119; Sumpf et al., doi:10.1002/jmri.22634; Wang et al.,
doi:10.1002/mrm.26726). Its linearized form, subspace reconstruction, exists as `TemporalBasis`;
the non-linear form depends on the solver strategy above. `NonNegative` and `BoxConstraint`
already cover the regularization side.

## Access and integration

- **KomaMRI.** KomaMRI outputs MRIBase `RawAcquisitionData`, which Ristretto already reads, so an
  extension is cheap once both resolve in one environment (KomaMRICore requires an older
  KernelAbstractions than Ristretto's FFT backend). It labels every trajectory as custom, so
  Cartesian simulations would be read as non-Cartesian. It simulates from a sequence rather than a trajectory, so it complements
  `simulate` rather than replacing it.
- **Non-Julia users.** A Python wrapper through juliacall; a container image with a sysimage
  (Apptainer on HPC, Docker elsewhere); a CLI that hands jobs to a persistent server, since startup
  would otherwise dwarf a reconstruction; MATLAB through Python or the CLI.
- **Reconstruction pipelines.** Integration with OpenRecon and Gadgetron, e.g. Ristretto as an MRD
  streaming reconstruction server.
