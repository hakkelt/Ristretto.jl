# Simulation, analysis and export

Documentation: `docs/src/high-level/simulation.md`, `analysis.md` and `export.md`; tutorial
`03_simulation.jl`. Source: `src/simulation/*.jl`, `src/analysis/*.jl`, `ext/RistrettoNIfTIExt.jl`,
`ext/RistrettoDICOMExt.jl` and `ext/RistrettoMRIFilesExt/`.

## Phantoms and maps

Phantoms come from GeometricMedicalPhantoms.jl, a separate package by the same author:
`create_shepp_logan_phantom(nx, ny, :axial; ti = MRISheppLoganIntensities(), eltype = ComplexF32)`, the 3D
form `create_shepp_logan_phantom(nx, ny, nz; …)`, and `supersample = 4` for area sampling.
Ristretto's own `coil_sensitivities([T = ComplexF32,] (nx, ny), nc)` returns an `Array{T, 3}` and
`coil_sensitivities((nx, ny, nz), nc)` a 4-D one. Every trajectory generator below takes an optional
leading element type (`radial_trajectory(Float64, 256, 64)`; default `Float32`), and
`create_sampling_pattern(…; rng)` draws from `rng`, so a seeded `Random.Xoshiro` reproduces a pattern.

## Simulating data

```julia
acq0 = AcquisitionInfo(; image_size = (128, 128), subsampling = pattern, sensitivity_maps = smaps_fine)
acq  = simulate_acquisition(phantom, acq0; inverse_crime_check = true, keep_sensitivity_maps = nothing)
acq  = add_noise(acq; snr_db = 30)              # or noise_std = σ; for bare data arrays also snr (image SNR)
```

- The result is a copy of the template with k-space data. **The maps are dropped** unless
  `keep_sensitivity_maps = true`, which resamples them to `image_size`. Without maps, the coil axis of
  unnamed data is a batch axis.
- The phantom grid may be finer than `image_size` (same FOV), and the maps must match the phantom grid. To
  avoid the inverse crime, rasterize the phantom area-sampled about 1.6 times finer per axis (for example
  202² for a 128² reconstruction); a phantom of exactly `image_size`, or an integer multiple of it, triggers
  a warning. Score against the area-sampled phantom at `image_size`.
- Non-Cartesian simulation uses a more accurate NFFT than reconstruction does. Per-frame templates work.
  Simulated single-coil per-frame k-space without maps is `(:sample, :spoke, :time)`, an ambiguous layout,
  so give the template `frame_dims = 1` (`dynamic-noncartesian.md`).

## Cartesian sampling patterns

```julia
pattern = create_sampling_pattern(VariableDensitySampling(PolynomialDistribution(3), 4.0; center_fraction = 0.05), (nx, ny))
```

`subsample_freq_encoding = false` (the default) gives `(:, mask_ky)`; `number_of_trials = 5`. The
patterns (`src/simulation/subsampling.jl`):

- `UniformRandomSampling(acceleration; center_fraction = 0.1)`
- `VariableDensitySampling(distribution, acceleration; center_fraction = 0.1)` with
  `GaussianDistribution(std = 1/3)` or `PolynomialDistribution(p = 4)`
- `PoissonDiskSampling(acceleration; center_fraction = 0.1)` (2D needs `subsample_freq_encoding = true`)
- `RegularLatticeSampling(acceleration; center_fraction = 0.0)`
- `PartialFourierSampling(fraction)`

`to_displayable_mask(pattern, dims)` turns a pattern into a Bool mask for plotting.

## Trajectories (all `NamedDimsArray`, Float32, cycles per pixel)

| Function | Axes |
|---|---|
| `radial_trajectory(nsamples, nspokes; ordering = GoldenAngle(), extent = 0.5, center_out = false)` | `(:coord, :sample, :spoke)` |
| `stack_of_stars_trajectory(nsamples, nspokes, npartitions; kwargs…)` | `(:coord, :sample, :spoke, :partition)` |
| `kooshball_trajectory(nsamples, nspokes; extent = 0.5, center_out = false)` | `(:coord, :sample, :spoke)` |
| `phyllotaxis_trajectory(nsamples, nspokes; interleaves = 1, extent = 0.5, center_out = false)` | `(:coord, :sample, :spoke)` |
| `spiral_trajectory(nsamples, ninterleaves; variant = Archimedean() \| VariableDensity(2.0), nturns = 8, extent = 0.5)` | `(:coord, :sample, :interleave)` |
| `floret_trajectory(nsamples, ninterleaves; nhubs = 3, nturns = 4, max_elevation, extent = 0.5)` | `(:coord, :sample, :interleave, :hub)` |
| `sparkling_trajectory(nsamples, nshots; ndims = 2, cutoff = 0.1, decay = 2, …)` | `(:coord, :sample, :shot)` |

The orderings are `LinearOrdering()`, `GoldenAngle()` and `TinyGoldenAngle(index = 2)`. Full spokes use
angles modulo π and `center_out` rays modulo 2π. Full spokes sample strictly inside `(-extent, extent)`.
For a per-frame series, reshape a long golden-angle trajectory into `(:coord, :sample, :spoke, :time)`
yourself.

## Analysis

```julia
pr  = pseudo_replica(acq, method; replicas = 64, noise_std = 1.0, rng, reference = nothing, scaling = NoScaling())
pr.mean, pr.std, pr.snr, pr.g_factor
snr = estimate_snr(img; signal_box = nothing, noise_box = nothing, corners = :all)
sig, noise = snr_masks(img; signal_box, noise_box, corners = :all)
```

`pseudo_replica` returns a NamedTuple `(; mean, std, snr, g_factor)`, forwards other keywords to
`reconstruct`, requires `NoScaling` or `FixedScaling` (it uses `NoScaling` by default), adds noise to every
frame of a `PartitionedArray` k-space, and rejects a partitioned `reference`. `R` comes from sample counts. Without `reference` the g-factor uses the analytic noise
level (exact for one coil or maps with Σ|S|² = 1) and is `nothing` for non-Cartesian data; with
`reference` (a fully sampled acquisition of the same grid and coils, reconstructed the same way) it is
measured, for non-Cartesian data too.

## Export (FileIO `save`; each format is a package extension)

| Call | Load first |
|---|---|
| `save("recon.nii", img)` writes a BIDS JSON sidecar too (`sidecar = false` skips it); a `.nii.gz` needs `save(File{format"NIfTI"}("r.nii.gz"), img)` | `using FileIO, NIfTI` |
| `save("recon.dcm", img; series_description, series_number)` writes one file per slice or index, as uint16 magnitude | `using FileIO, DICOM` |
| `save(ISMRMRDFile("recon.h5"), img; group = "image_0")`, not `save("x.h5", …)` | `using MRIFiles` |

Geometry comes from the image header (LPS, converted to RAS for NIfTI). A header with neither `spacing`
nor `fov` makes export throw an `ArgumentError`; a missing orientation or offset is filled in (identity,
image center at the origin). NIfTI and MRD keep complex data; save `abs.(img)` for
a magnitude NIfTI.
