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
- The vendored DSPOperators is loaded although no Ristretto code uses it: the vendored
  StructuredOptimization binds its `mimofilt`.
- SparseArrays arrives through IterativeSolvers, StatsBase and ProximalOperators.
- Optional features are switched off through Preferences.jl opt-outs rather than package
  extensions, since an extension cannot add new names and it is not obvious to users which package
  enables which feature. File export stays in package extensions.
- If measurements justify it, the package could be split into simulation / preprocessing and
  reconstruction / post-processing packages over a shared core.

### Vendored packages

The comments in the vendored packages are to be shortened on the fork branches that own the code,
including the ones that still name the package by an earlier abbreviation. A trademark check of
the name precedes registration.

### Upstream reports

To be reported upstream: complex broadcast and `norm`/`dot` on RecursiveArrayTools'
`ArrayPartition`; slow N-d broadcast with a small leading dimension; a JET constant-propagation
workaround. NFFT.jl contains a table it says was taken from NFFT3 (GPL);
this is to be raised with its maintainers.

### Internal design

Each of these changes a design rather than a few lines, so each needs a decision first.

- **A carrier for components.** The component path uses `ReconImage` for its intermediate results,
  with an empty `Header()`; `_with_header` (`reconstruct.jl`) then has to tell a `ReconImage` from a
  plain array to put the real header in. As a result, `ReconImage` also means "has components":
  `stack_slices_like` and `rescale!` on a `ReconImage` call `components(img)`, which throws for one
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
  GPU. Capturing an iteration as a CUDA graph would remove most launch overhead, but capture
  requires that the iteration does not read scalars back to the host, as the stopping tests and
  step-size rules do now; those would have to stay on the device.
- **Quasi-Newton solvers.** PANOC, PANOCplus and ZeroFPR (already in ProximalAlgorithms) are to be
  compared with FISTA and POGM by time to accuracy. They do not work with LLR or PlugAndPlay.
- **NFFT.** The vendored NFFT adds one optimization on top of NFFT.jl's master, discussed in
  [JuliaMath/NFFT.jl#190](https://github.com/JuliaMath/NFFT.jl/issues/190); the aim is to
  upstream it.
- **Batch dimensions last.** Task splitting slices the batch dimensions (`:time`, `:echo`, the
  slices of a 2D multi-slice acquisition, …); a slice over a trailing dimension is contiguous, one
  over an inner dimension is strided. `AcquisitionInfo` or `reconstruct` could permute the k-space,
  the maps and any per-batch pattern so that these dimensions come last, and permute the result
  back. Whether it pays off is to be measured first (a solve with `:time` before `:coil` against
  the same data with `:time` last, for a Cartesian cine and a multi-slice case). The costs: the
  permutation copies the k-space and the maps; in `AcquisitionInfo` it changes the order
  `acq.kspace_data` has, in `reconstruct` every solve pays for the copy; plain arrays carry no
  names, so the result must be permuted back; and per-batch subsampling vectors,
  `PartitionedArray` and sensitivity maps with batch dimensions must follow the same permutation.
- **Threaded vector updates in CG and ADMM.** CG's and ADMM's level-1 work (axpy-style updates,
  dot products, norms) runs on BLAS, serially unless a large CG step is granted BLAS threads.
  Running it in fixed-size chunks on Julia's threads instead, within the NestedThreading budget and
  with the partial sums added in chunk order (so the result does not depend on the thread count),
  shortens large solves such as 3D TV when the threads span several NUMA domains, but not within
  one domain, where the solve is bandwidth bound. An implementation is on the
  `perf/threaded-vector-updates` branches of Ristretto and of the ProximalAlgorithms fork; it has
  to be rebased onto ADMM's budgeted block loop, and its adoption depends on whether the target
  machines run solves across NUMA domains.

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
doi:10.1002/mrm.21692) solves the bilinear problem by the iteratively regularized Gauss–Newton
method. The non-linear solver strategy (an IRGNM in Ristretto, an alternating layer over the
existing linear solvers, or a general non-linear optimizer) is open, and the choice also shapes
water–fat separation and model-based parameter mapping.

### B₀ off-resonance correction

A forward operator with off-resonance (and optionally R₂* decay) during the readout, made fast by
time segmentation or multi-frequency interpolation into a short sum of NFFTs (Sutton, Noll &
Fessler, doi:10.1109/TMI.2002.808360; Fessler et al., doi:10.1109/TSP.2005.853152), supplied
through the method's `signal_model` like `TemporalBasis`. Model factors stay on the method, so one
acquisition can be reconstructed with and without correction.

### EPI Nyquist ghost correction

Even/odd echo phase correction from navigator lines, as a preprocessing step that returns a
corrected `AcquisitionInfo` (Bruder et al., doi:10.1002/mrm.1910230211), followed by entropy-based
and reference-free variants. The examples include EPI data to test it on.

### Virtual conjugate coils

The conjugate of the point-reflected k-space as extra virtual channels, so that SENSE and GRAPPA
exploit the phase constraint of partial Fourier without an explicit phase estimate (Blaimer et al.,
doi:10.1002/mrm.21652).

### Simultaneous multi-slice

SMS encoding with blipped-CAIPI shifts and slice-GRAPPA / split slice-GRAPPA (Setsompop et al.,
doi:10.1002/mrm.23097; Cauley et al., doi:10.1002/mrm.24898). Slices are then no longer separable,
so task splitting has to treat the slice dimension as coupled, as `get_affected_dims` does for a
regularizer.

### Model-based parameter mapping

T₁, T₂ and T₂* maps estimated directly from k-space through a signal equation in the forward
model, instead of fitting reconstructed contrast images (Block, Uecker & Frahm,
doi:10.1109/TMI.2009.2023119; Sumpf et al., doi:10.1002/jmri.22633; Wang et al.,
doi:10.1002/mrm.26726). Its linearized form, subspace reconstruction, exists as `TemporalBasis`;
the non-linear form depends on the solver strategy above. `NonNegative` and `BoxConstraint`
already cover the regularization side.

## Access and integration

- **KomaMRI.** KomaMRI outputs MRIBase `RawAcquisitionData`, which Ristretto already reads, so an
  extension is cheap. It simulates from a sequence rather than a trajectory, so it complements
  `simulate` rather than replacing it.
- **Non-Julia users.** A Python wrapper through juliacall; a container image with a sysimage
  (Apptainer on HPC, Docker elsewhere); a CLI that hands jobs to a persistent server, since startup
  would otherwise dwarf a reconstruction; MATLAB through Python or the CLI.
- **Reconstruction pipelines.** Integration with OpenRecon and Gadgetron, e.g. Ristretto as an MRD
  streaming reconstruction server.
