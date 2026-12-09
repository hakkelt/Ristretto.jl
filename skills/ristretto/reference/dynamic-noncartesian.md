# Dynamic and per-frame non-Cartesian reconstruction

Documentation: `docs/src/high-level/acquisition_info.md` ("Per-frame trajectories"),
`task_splitting.md`, `image_decomposition.md`; tutorials `docs/literate/07_dynamic_and_decomposition.jl`,
`08_non_cartesian.jl` and `10_real_data_dynamic.jl`. Tests: `test/test_per_frame_trajectory.jl`.

## Shared and per-frame trajectories

- Shared: trajectory `(:coord, :sample, :spoke)` with k-space `(:sample, :spoke, :coil, :time)`. Every
  frame uses the same spokes, so there is no temporal incoherence.
- Per-frame (for example a golden-angle series): trajectory `(:coord, :sample, :spoke, :time)` with k-space
  `(:sample, :spoke, :coil, :time)`. Each frame gets its own NFFT, `density_compensation` computes weights
  per frame, `estimate_sensitivities` averages over `average_dims = (:time,)` before calibrating, and
  gradient-delay estimation pools the spokes of all frames.

The number of trailing trajectory axes that are frame axes is set by the `frame_dims` keyword of
`NonCartesianAcquisitionInfo` (and of `AcquisitionInfo` with a trajectory). Without it, the count is
inferred: the trajectory's non-coordinate axes are first tried as sample axes only, and if they equal the
leading k-space axes (by name for named arrays, by size for plain ones) the trajectory is **shared**.
Only otherwise are its trailing axes matched against the trailing k-space axes as frame axes. Some
layouts are ambiguous and are read as shared by default:

- single-coil k-space `(:sample, :spoke, :time)` with the trajectory `(:coord, :sample, :spoke, :time)`;
- plain arrays whose coil count equals the frame count, or plain arrays without a coil axis.

Pass `frame_dims = 1` for these. The count is stored in the acquisition and kept through task splitting
and the preprocessing functions, so a sliced or preprocessed copy keeps its per-frame meaning. A copy
made with `AcquisitionInfo(acq; trajectory = new)` infers the count again from the new trajectory unless
`frame_dims` is passed as well.

## Recipe (multi-coil, with maps)

```julia
traj = NamedDimsArray{(:coord, :sample, :spoke, :time)}(T)    # Float32, nodes in [-0.5, 0.5)
ksp  = NamedDimsArray{(:sample, :spoke, :coil, :time)}(Y)     # ComplexF32
acq  = AcquisitionInfo(ksp; trajectory = traj, image_size = (n, n))
acq  = estimate_sensitivities(density_compensation(acq))      # maps from the time-averaged gridding
acq  = AcquisitionInfo(acq; dcf = nothing)                    # iterate with the true adjoint
x    = reconstruct(acq, IterativeReconstruction(TemporalTotalVariation(0.2), TotalVariation(0.3); maxit = 50))
```

With maps the image dimensions are `(:x, :y, :time)`; the temporal term couples `:time`, so nothing is
split.

## Single coil or no maps

Without maps the `:coil` axis stays in the image as a batch axis, giving `(:x, :y, :coil, :time)`.
Single-coil data either carry a singleton `:coil` axis or are given as `(:sample, :spoke, :time)` with
`frame_dims = 1`. With a singleton coil axis:

- `TemporalTotalVariation` and `L1TemporalFourier` couple only `:time`, so task splitting splits over
  `:coil` and solves each coil on its own.
- `LocallyLowRank(λ; block_size = 8)` treats the `:coil` axis as one full block (`coil_dim = :coil`), so the
  blocks are `(8, 8)` over `(x, y)` with the coils stacked.

Attaching a map of ones, `sensitivity_maps = ones(ComplexF32, n, n, 1)` (named `(:x, :y, :coil)` if the
k-space is named), removes the coil axis from the image instead; this route has not been tested.

## Task splitting with time

The split dimensions are the image's batch dimensions minus everything `get_affected_dims` reports for the
regularizers and the signal model (`src/reconstruction/task_splitting/plan.jl:24-33`). Temporal terms
couple `:time`; `LowRank`, `LocallyLowRank` and `MultiScaleLowRank` couple every axis up to and including
`time_dim`; `L1Image`, `L2Image`, `L1Wavelet`, `L1TemporalFourier`,
`TemporalTotalVariation` and `ReferencePrior` with an array λ couple everything. Per-frame trajectories are sliced along with the task
(`slice_frames`, `src/reconstruction/task_splitting/slicing.jl:44`). Split and unsplit solves differ
slightly because each task stops on its own, unless `reltol = 0`. On a GPU splitting is off by default. A
non-Cartesian direct or unregularized solve is not split on the host either (`_splitting_buys_nothing`,
`src/reconstruction/config.jl:148-150`).

## L+S and subspace models

```julia
m = IterativeReconstruction(Component(:L, LowRank(10.0; column_dim = :time)),
                            Component(:S, TemporalTotalVariation(0.2; time_dim = :time)); maxit = 100)
img = reconstruct(acq, m); img.L; img.S
m2 = IterativeReconstruction(L1Wavelet(0.2); signal_model = TemporalBasis(Φ; time_dim = :time))  # Φ: Nt × K
```

`x₀` for components is a Tuple (in component order) or a NamedTuple. `Component`s and bare terms cannot be
mixed. A rank-constrained low-rank part is `Component(:L, LowRank(; max_rank = 3, column_dim = :time))`.

## Practical numbers (measured on an NVIDIA A100 and a shared CPU node)

- The first non-Cartesian `reconstruct` in a fresh session compiles for about 2 minutes; later calls take
  under a second.
- `PipeMenonDCF` is recomputed on every `density_compensation` call (about 2 s for 256 × 465 samples);
  keep the density-compensated acquisition when only the data change.
- 650 per-frame radial frames on an A100: LLR-type models took 2 to 6 minutes.
- Nothing in Ristretto chunks over time: solve real-time series with thousands of frames in chunks
  yourself.
