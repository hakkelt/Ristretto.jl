# AcquisitionInfo and data conventions

Documentation: `docs/src/high-level/acquisition_info.md`, tutorial `docs/literate/02_acquisition_info.jl`.
Source: `src/acquisition_data/*.jl`.

## Constructor

```julia
AcquisitionInfo(kspace_data = nothing; trajectory = nothing, is3D = nothing, sensitivity_maps = nothing,
    image_size = nothing, subsampling = nothing, dcf = nothing, header = nothing, frame_dims = nothing,
    extra_profiles = nothing)
```

(`src/acquisition_data/acquisition_info.jl`). Without a `trajectory` it builds a
`CartesianAcquisitionInfo`, with one a `NonCartesianAcquisitionInfo` (both are `public`, not exported).
`dcf` and `frame_dims` are accepted only with a trajectory and `subsampling` only without one.
`extra_profiles` is a vector of `ProfileGroup`s carried next to the k-space (noise, calibration). `kspace_data = nothing` sets up a template for simulation.
`AcquisitionInfo(acq; field = value)` makes a copy with some fields replaced and validates it again,
which is how maps are attached or a DCF removed. Copies share the header unless a new one is passed. A
non-Cartesian copy keeps `frame_dims`, except that one given a new `trajectory` infers it again from the
new arrays unless `frame_dims` is passed too.

## Cartesian

| Item | Layout |
|---|---|
| k-space 2D | `(kx, ky, [coil], [batch…])`; for 2D multi-slice the slices come after the coil axis |
| k-space 3D | `(kx, ky, kz, [coil], [batch…])` |
| maps 2D | `(nx, ny, nc)`, or per slice `(nx, ny, nc, nz)` |
| maps 3D | `(nx, ny, nz, nc)` |
| names | k-space `:kx, :ky, [:kz], :coil`; image and maps `:x, :y, :z, :coil`; the slices of 2D multi-slice data are `:z`; any other name (`:time`, `:contrast`, `:echo`) is a batch dimension |

- Plain arrays need `is3D` (or an `image_size` of length 2 or 3); a `NamedDimsArray` is recognized as 3D by
  its `:kz` axis.
- Named k-space with maps must have a `:coil` axis, and maps and k-space must share the element type.
- `subsampling` is a Bool mask over the encoded axes, `(:, mask_ky)`, a tuple of ranges or index vectors
  (`(:, 1:2:64)`), or an array of such specifications, one per batch element (dynamic patterns). The
  k-space holds **only the acquired samples**. After subsampling, the axes are named `(:kx, :ky)` for
  `(:, mask)` and `(:kxy,)` for a 2D Bool mask (`src/encoding/subsampling_operators.jl`). `image_size` is
  inferred from Bool masks and `:`, and must be given otherwise.
- Ragged frames (a different number of samples per frame) use `PartitionedArray`, which is not an
  `AbstractArray`: use `parts` and `size(ksp, d)` away from the ragged dimension. `add_noise`,
  prewhitening, coil compression (one matrix from all frames) and pseudo-replica (per-frame
  acceleration) and sensitivity estimation accept it; the partial-Fourier band, GRAPPA, SPIRiT
  and `KSpaceToImage` reject it. A non-Cartesian series with different spoke
  counts per frame holds its `trajectory` and `dcf` as `PartitionedArray`s too (one part per frame,
  ragged along the same sample axis); `AcquisitionInfo(raw)` builds it when the last batch axis has
  differing profile counts. There, sensitivity estimation, density compensation and gradient delays
  (spokes pooled over frames) work, in host memory. FISTA, POGM, ADMM and `ChambollePock` solve a model that couples
  such frames (`test/test_per_frame_trajectory.jl`).
- `create_sampling_pattern` returns `(:, mask)` by default (`subsample_freq_encoding = false`).

## FFT-shift conventions

Both domains are always centered, as scanners and BART store them: the k-space DC sits at index
`N ÷ 2 + 1` of each axis and the image origin at voxel `N ÷ 2 + 1`, for Cartesian and non-Cartesian
data alike. A point source at that voxel has flat k-space phase, and the forward model to simulate data
by hand is `fftshift(fft(ifftshift(img, dims), dims), dims)`. There is no keyword for another
convention: `fftshift`
k-space stored with DC at index 1 along its spatial axes before building the acquisition, and pass
centered maps, initial guesses and prior images. To move the reconstructed image by half a FOV or any
other amount, use `shift_fov(acq, shift)` (`preprocessing.md`).

`AcquisitionInfo(raw::RawAcquisitionData)` (after `using MRIBase`, which MRIFiles and MRITestData load) recenters the samples
by `encoding_limits.center`. It keeps noise, calibration-only and
other non-image profiles as `extra_profiles(acq)` (`ProfileGroup`s by kind and readout shape: `:noise`,
`:calibration`, `:phase_correction`, ...; a line flagged only `ACQ_IS_PARALLEL_CALIBRATION` goes to
`:calibration` and not into the k-space, while `_AND_IMAGING` calibration lines stay in the k-space and are
copied into `:calibration`), throws when two
Cartesian image profiles fill one k-space line, gives an array of patterns when the lines differ between
batches (a `PartitionedArray` when their number does too) and `(:kx, :kyz, ...)` k-space when a 3D scan
skips ky-kz combinations, and keeps a non-Cartesian trajectory that changes between batches as
`(:coord, :sample, :readout, frame axes...)`. `estimate_sensitivities` returns
centered maps (also the bare-array method).
Centered k-space has its DC at `N ÷ 2 + 1` for odd and even N, as `fftshift`, numpy and BART place it.

## Non-Cartesian

```julia
traj = radial_trajectory(256, 64)                       # NamedDimsArray{(:coord, :sample, :spoke)}, Float32
ksp  = NamedDimsArray{(:sample, :spoke, :coil)}(data)   # ComplexF32 = Complex{eltype(traj)}
acq  = AcquisitionInfo(ksp; trajectory = traj, image_size = (128, 128), sensitivity_maps = smaps)
acq0 = AcquisitionInfo(; trajectory = traj, image_size = (128, 128))   # simulation template
```

The constructor (`NonCartesianAcquisitionInfo` in `src/acquisition_data/noncartesian_acquisition_info.jl`)
checks:

- The trajectory's first axis is `:coord` (or `:dim`) of size 2 or 3 (3 means 3D), and `image_size` has
  the matching length.
- Trajectory units are cycles per pixel with nodes in **[-0.5, 0.5)** (the NFFT requirement). The
  generators sample `(-extent, extent)` with `extent ≤ 0.5`.
- The k-space element type is exactly `Complex{eltype(trajectory)}`. Named k-space requires a named
  trajectory with identical sample-axis names. `dcf` is real, has the trajectory's element type and the
  shape `size(traj)[2:end]`.
- `:coil` may not be a trajectory axis. Maps are `(nx, ny, nc)`, `(nx, ny, nc, nz)` or, for 3D,
  `(nx, ny, nz, nc)`.
- `dcf = nothing` means **no** density compensation, so the adjoint is the true adjoint;
  `density_compensation(acq)` attaches one and turns the adjoint into gridding.
- Non-Cartesian MRD raw data arrive as `(:sample, :readout, :coil, batch…)` with the trajectory
  `(:coord, :sample, :readout)`. A counter that changes with every profile becomes part of `:readout`, so
  split a dynamic series into frames yourself.
- A trajectory with trailing per-frame axes (one trajectory per frame) and the `frame_dims` keyword are
  described in `dynamic-noncartesian.md`.

## Header and results

`header = (; fov = (240, 180), TE = 4.2)` (a NamedTuple, a Dict or a `Header`). Known keys are `fov`,
`spacing`, `voxel_size`, `slice_thickness`, `orientation`, `offset`, `TE`, `TR`, `TI`, `flip_angle` and
`field_strength` (in mm, ms, degrees and T, with LPS geometry). Read them with `Ristretto.header(acq).TE`;
`settag!(x, key, value)`, `gettag(x, key[, default])` and `tags` handle free-form tags.

`reconstruct` returns a `ReconImage <: AbstractArray` (`src/reconstruction/recon_image.jl`). It behaves as
its data (a `NamedDimsArray` with image-side names when the k-space was named) and carries a copy of the
header. `parent(img)`, `unname(img)`, `Array(img)` and `dimnames(img)` unwrap it, and keyword indexing such
as `img[z = 5]` updates the geometry. Arithmetic and broadcasting on a `ReconImage` return the array type of
its data, without the header. The components of an L+S solve are `img.<name>`, `components(img)`, `total_image(img)` and
`drop_components(img)`.
