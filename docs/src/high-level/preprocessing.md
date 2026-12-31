# Pre-processing

*Tutorials: [Real Cartesian data](../tutorials/09_real_data_cartesian.md), [Non-Cartesian](../tutorials/08_non_cartesian.md).*

`Ristretto` provides functional pre-processing transforms for multi-coil MRI data.
All pre-processing functions operate on `AcquisitionInfo` instances as pure functions `AcquisitionInfo -> AcquisitionInfo`, preserving all acquisition metadata and dimension names.

```mermaid
graph LR
    Raw[Raw AcquisitionInfo] --> Prewhiten[prewhiten]
    Prewhiten --> Compress[compress_coils]
    Compress --> Sens[estimate_sensitivities]
    Sens --> Norm[normalize_sensitivity_maps]
    Norm --> Recon[reconstruct]
```

## Noise Prewhitening

Inter-coil noise correlation degrades reconstruction SNR and compromises optimal regularizer tuning.
Noise prewhitening estimates the noise covariance matrix $\Psi \in \mathbb{C}^{N_c \times N_c}$ from noise-only calibration data and decorrelates both k-space and sensitivity maps by applying $L^{-1}$, where $\Psi = L L^*$.
`prewhiten(acq)` estimates $\Psi$ from the acquisition's `:noise` [`extra_profiles`](@ref), which
`AcquisitionInfo(raw)` fills from an MRD file's noise scan. Prewhitening and coil compression transform
the extra profiles with the k-space.
The whitened noise has identity covariance, so the plain $\ell_2$ data term becomes the
maximum-likelihood fit; it is also the first step of reconstruction in SNR units (Kellman &
McVeigh 2005).

```@docs
estimate_noise_covariance
prewhiten
```

### When to use:
- Multi-channel array acquisitions with non-negligible cross-coil noise coupling.
- Always apply prior to coil compression and sensitivity estimation.

## Receiver Coil Compression

Coil compression transforms multi-coil array data with $N_c$ channels into a smaller set of $N_v$ virtual coils ($N_v \ll N_c$), drastically speeding up iterative reconstruction while retaining $>99\%$ of the signal energy.
`SVDCompression` (Buehrer et al. 2007, Huang et al. 2008) applies one compression matrix to the
whole data set; `GeometricCompression` (Zhang et al. 2013) computes one per position along the
fully sampled readout and aligns them, which keeps more signal for the same number of virtual coils.
It needs a Cartesian readout and throws on non-Cartesian data, which `SVDCompression` handles.

`compress_coils(acq, n)` returns the compressed acquisition, like every other preprocessing step, so
the steps chain. `coil_compression_matrix(acq, n)` returns the matrix alone, and
`compress_coils(acq, C)` applies a given one — to compress a scan with the matrix computed from its
calibration scan, for example.

```@docs
CoilCompression
SVDCompression
GeometricCompression
compress_coils
coil_compression_matrix
```

### When to use:
- High-channel arrays (e.g., 32–128 channels) where iterative reconstruction runtime scales linearly with the channel count.

## Coil Sensitivity Estimation

Parallel imaging reconstruction relies on accurate spatial sensitivity profiles $S_c(r)$. `Ristretto` provides three complementary sensitivity estimation algorithms:

```@docs
SensitivityEstimation
SelfCalibrating
AdaptiveCombine
ESPIRiT
estimate_sensitivities
```

### Batch dimensions

Coil sensitivities differ from slice to slice but not between the frames, contrasts or repetitions
of one slice. The batch axes named in `average_dims`, by default `(:time,)`, are averaged before
calibration, each k-space sample over the batches that acquired it. A cine whose frames each have too
few lines for calibration can therefore still be calibrated from all of them together. Every slice
(`:z`) gets maps of its own, `(:x, :y, :coil, :z)`, the per-slice layout [`AcquisitionInfo`](@ref)
accepts.

A Cartesian acquisition with any other batch axis needs a decision, and `estimate_sensitivities` throws
until `average_dims` names the axis. Averaging is right for repetitions, but signals of opposite sign or
phase cancel in the mean, as between inversion times or the velocity encodings of a phase-contrast scan;
estimate the maps from one of these batches instead.

An array of k-space carries no such meaning: every slab past the coil axis gets one set of maps, in
the layout of the k-space.

### Non-Cartesian acquisitions

`estimate_sensitivities(acq::NonCartesianAcquisitionInfo; ...)` calibrates radial, spiral and
arbitrary-trajectory data **directly** — no hand-rolled gridding round trip. It grids the samples
with a density-compensated NFFT adjoint (one image per coil), transforms those back onto a
Cartesian grid of `acq.image_size`, and runs the chosen estimator there, returning maps on the
centered image grid the non-Cartesian reconstruction itself uses.

- `dcf` defaults to `acq.dcf` when the acquisition carries one — vendor weights, or the output of
  [`density_compensation`](@ref) — and to `:auto` (NFFTOperators' own estimator) otherwise. It
  cannot be `nothing`: gridding without density compensation weights the calibration region by
  how densely the trajectory samples it.
- `average_dims` (default `(:time,)`) names the batch dimensions averaged over before
  calibration. The averaging happens on the samples, which the shared trajectory and the
  linearity of gridding make equivalent to averaging the gridded images, at one gridding pass
  instead of one per frame. One frame of a real-time or cine non-Cartesian series is usually
  far too undersampled to calibrate from, while the coils do not move between frames. Batch
  dimensions not named here are estimated slab by slab; pass
  `average_dims = ()` for one set of maps per frame.

A slab whose calibration region holds no signal yields all-zero maps, and Ristretto warns rather than
returning them silently. Two file-level causes account for almost every occurrence: a header whose
`center_sample` does not match where the k-space energy is, and a 3D acquisition loaded with a
single partition, where the calibration region cannot fit along `:kz` — reconstruct that one as 2D
instead. `examples/mridata/` demonstrates both.

### Methods:
- `SelfCalibrating(; calib_size = 24)`: Smooth low-resolution calibration from central k-space auto-calibration signal (ACS) lines, normalized by root-sum-of-squares (McKenzie et al. 2002). Fastest method for Cartesian data with an ACS region.
- `AdaptiveCombine(; kernel_size = 5)`: Local array correlation matrix eigenanalysis (Walsh et al. 2000). Needs no calibration region and provides SNR-optimal coil combination, but it transforms the whole k-space as given, so the k-space must be fully sampled: on undersampled data the coil images are aliased, and so are the maps.
- `ESPIRiT(; calib_size = 24, kernel_size = 6, eigenvalue_threshold = 0.8)`: Calibration matrix null-space / subspace eigenanalysis (Uecker et al. 2014) yielding sensitivity maps with compact spatial support. The per-pixel eigenvalues lie in $[0, 1]$, independent of the data scale and image size: close to 1 inside the object, lower in the background. Pixels below `eigenvalue_threshold` (0.8, the crop value of BART's `ecalib`) get zero maps; `eigenvalue_threshold = 0` keeps every pixel.

### FFT-shift convention

Sensitivity maps live in the image domain, so they must sit on the same image grid as the
reconstruction that multiplies them. Both methods return maps centered in the field of view, like
the images Ristretto reconstructs (see [FFT Shift Conventions](@ref)), so maps from the raw-array
method `estimate_sensitivities(kspace; ...)` can be attached to an acquisition as they are. Maps
from elsewhere that are stored in FFT order must be `fftshift`ed first: maps rolled by half the FOV
relative to the images they multiply do not merely displace the reconstruction, they make it wrong
everywhere.

## Sensitivity Map Normalization

The overall scale of a sensitivity map set is arbitrary: it depends on how the maps were estimated,
not on the anatomy. `normalize_sensitivity_maps` divides them by $\sqrt{\sum_c |S_c(r)|^2}$ so the
coil sum of squares is one wherever there is signal, which is the conventional SENSE scaling
(Pruessmann et al. 1999, Roemer et al. 1990).

```@setup preprocessing
using Ristretto
using GeometricMedicalPhantoms: create_shepp_logan_phantom, MRISheppLoganIntensities
x = create_shepp_logan_phantom(64, 64, :axial; ti = MRISheppLoganIntensities(), eltype = ComplexF32)
acq = AcquisitionInfo(simulate_acquisition(x, AcquisitionInfo(; image_size = (64, 64), sensitivity_maps = coil_sensitivities((64, 64), 8)); inverse_crime_check = false))
```

```@docs
normalize_sensitivity_maps
```

```@example preprocessing
acq = estimate_sensitivities(acq; method = ESPIRiT())
acq = normalize_sensitivity_maps(acq)
```

### When not to use it

The docstring above lists what normalization buys and why it is not the default. One limit it does
not state: the $\|\mathcal{A}\| \le 1$ argument holds for a plain projection-times-unitary encoding
chain, with equality for fully sampled Cartesian SENSE. Put an NUFFT, density compensation or coil
compression in the chain and the bound no longer follows from the maps alone, so the other two
benefits remain but the free operator norm does not.

## Non-Cartesian Gradient Delay Correction

Eddy currents and gradient hardware timing delays displace non-Cartesian trajectory samples from their nominal positions, causing blurring and ring artifacts in radial and spiral acquisitions.

Both estimators are auto-calibrated from the radial data itself and estimate the symmetric delay
tensor $S$ of the model $\mathbf k_\text{actual} = \mathbf k_\text{nominal} + S\mathbf n$, where
$\mathbf n$ is the direction of a spoke (Peters et al. 2003; Moussavi et al. 2014). The estimate is
returned as `(dx = Sxx, dy = Syy, dxy = Sxy)` in trajectory units.

- `OpposingSpokes` (Block & Uecker 2011) pairs every spoke with the one pointing the opposite way.
  Both are moved by the same amount $\mathbf n^T S\mathbf n$ along their own direction, so the
  sub-sample shift that aligns one complex profile with the reversed profile of its partner is twice
  the delay; the per-spoke delays are then fitted with $\mathbf n^T S\mathbf n$. It needs spokes
  over the full circle (golden angle, 360° orderings), and it neglects the sideways displacement
  an anisotropic delay also causes, which biases it slightly for extended, off-center objects.
- `RING` (Rosenzweig et al. 2019) uses the fact that ideal spokes all cross at $k = 0$. With
  delays two non-parallel spokes meet elsewhere, at the point where they measure the same complex
  value; the intersection of each spoke with its nearest-to-orthogonal partner is found on finely
  interpolated profiles and gives two linear equations in $S$. It works on any ordering, including
  180° ones, and from few spokes. It is the default.

  The per-pair intersections are only a start: RING then refines $S$ by Gauss–Newton on the
  intersection condition of all pairs at once. With a single coil and an object that fills the
  field of view, two profiles can also agree at spurious points, so the start matters. `init`
  selects it: `:opposing` (the `OpposingSpokes` estimate, several times faster), `:grid` (a
  coarse search of the joint condition), `:intersections` (the paper's per-pair estimate, combined
  robustly) or `:auto` (the default: `:opposing` when the spokes cover the full circle, `:grid`
  otherwise). `phase = true` also fits a per-spoke phase $\psi_x\cos\theta + \psi_y\sin\theta$
  from B0 eddy currents (Moussavi et al. 2014), which otherwise biases RING on single-coil data;
  it is off by default because the two extra unknowns make the estimate noisier.

`correct_gradient_delays` moves every spoke by the full displacement $S\mathbf n$, including the
part across the spoke that an anisotropic delay causes (as `bart traj -q … -O` does; without `-O`,
BART applies only the part along the spoke). The spokes must be straight with uniformly spaced
samples, and must pass through $k = 0$ with at least `region` (`RING`) or `max_delay`
(`OpposingSpokes`) samples on both sides of it, so center-out spokes are rejected.

```@docs
GradientDelay
OpposingSpokes
RING
estimate_gradient_delays
correct_gradient_delays
```

### When to use:
- Radial projection acquisitions (such as golden-angle or 3D stack-of-stars) suffering from trajectory delay artifacts.
- Golden-angle or 360° data: either estimator; 180° orderings or few spokes: `RING`.

## Custom Methods

Each step dispatches on a public abstract type: [`DensityCompensation`](@ref Ristretto.DensityCompensation),
[`CoilCompression`](@ref Ristretto.CoilCompression), [`SensitivityEstimation`](@ref Ristretto.SensitivityEstimation)
and [`GradientDelay`](@ref Ristretto.GradientDelay). A new method subtypes one of them and adds a method,
with the method object first, to the function that does the computation:

| Supertype | Implement |
|---|---|
| `Ristretto.DensityCompensation` | `density_compensation(method, trajectory, image_size; array_type)` |
| `Ristretto.CoilCompression` | `coil_compression_matrix(method, data, n_virtual, coil_dim)` |
| `Ristretto.SensitivityEstimation` | `estimate_sensitivities(method, kspace, coil_dim, is3D)` |
| `Ristretto.GradientDelay` | `estimate_gradient_delays(method, trajectory, kspace, image_width)` |

The docstrings above give what each receives and returns. The acquisition-level forms, such as
`estimate_sensitivities(acq; method)`, then accept the new method unchanged:

```julia
struct FlatMaps <: Ristretto.SensitivityEstimation end

# One unnamed slab in, maps of the same size and element type out (FFT order).
Ristretto.estimate_sensitivities(::FlatMaps, kspace, coil_dim::Integer, is3D) =
    fill!(similar(kspace), one(eltype(kspace)) / sqrt(size(kspace, coil_dim)))

acq = estimate_sensitivities(acq; method = FlatMaps())
```

## References

- Roemer, P. B., Edelstein, W. A., Hayes, C. E., Souza, S. P., & Mueller, O. M. (1990). *The NMR phased array.* Magnetic Resonance in Medicine, 16(2), 192-225. <https://doi.org/10.1002/mrm.1910160203> — coil combination and the sum-of-squares normalization of the sensitivity maps.
- Pruessmann, K. P., Weiger, M., Scheidegger, M. B., & Boesiger, P. (1999). *SENSE: Sensitivity encoding for fast MRI.* Magnetic Resonance in Medicine, 42(5), 952-962. <https://doi.org/10.1002/(SICI)1522-2594(199911)42:5%3C952::AID-MRM16%3E3.0.CO;2-S>
- Walsh, D. O., Gmitro, A. F., & Marcellin, M. W. (2000). *Adaptive reconstruction of phased array MR imagery.* Magnetic Resonance in Medicine, 43(5), 682-690. <https://doi.org/10.1002/(SICI)1522-2594(200005)43:5%3C682::AID-MRM10%3E3.0.CO;2-G> — [`AdaptiveCombine`](@ref).
- McKenzie, C. A., Yeh, E. N., Ohliger, M. A., Price, M. D., & Sodickson, D. K. (2002). *Self-calibrating parallel imaging with automatic coil sensitivity extraction.* Magnetic Resonance in Medicine, 47(3), 529-538. <https://doi.org/10.1002/mrm.10087> — [`SelfCalibrating`](@ref).
- Bydder, M., Larkman, D. J., & Hajnal, J. V. (2002). *Combination of signals from array coils using image-based estimation of coil sensitivity profiles.* Magnetic Resonance in Medicine, 47(3), 539-548. <https://doi.org/10.1002/mrm.10092>
- Kellman, P., & McVeigh, E. R. (2005). *Image reconstruction in SNR units: A general method for SNR measurement.* Magnetic Resonance in Medicine, 54(6), 1439-1447. <https://doi.org/10.1002/mrm.20713> — [`prewhiten`](@ref).
- Buehrer, M., Pruessmann, K. P., Boesiger, P., & Kozerke, S. (2007). *Array compression for MRI with large coil arrays.* Magnetic Resonance in Medicine, 57(6), 1131-1139. <https://doi.org/10.1002/mrm.21237> — [`SVDCompression`](@ref).
- Huang, F., Vijayakumar, S., Li, Y., Hertel, S., & Duensing, G. R. (2008). *A software channel compression technique for faster reconstruction with many channels.* Magnetic Resonance Imaging, 26(1), 133-141. <https://doi.org/10.1016/j.mri.2007.04.010>
- Zhang, T., Pauly, J. M., Vasanawala, S. S., & Lustig, M. (2013). *Coil compression for accelerated imaging with Cartesian and non-Cartesian sampling.* Magnetic Resonance in Medicine, 69(2), 571-582. <https://doi.org/10.1002/mrm.24267> — [`GeometricCompression`](@ref).
- Uecker, M., et al. (2014). *ESPIRiT — an eigenvalue approach to autocalibrating parallel MRI: Where SENSE meets GRAPPA.* Magnetic Resonance in Medicine, 71(3), 990-1001. <https://doi.org/10.1002/mrm.24751> — [`ESPIRiT`](@ref).
- Peters, D. C., Derbyshire, J. A., & McVeigh, E. R. (2003). *Centering the projection reconstruction trajectory: Reducing gradient delay errors.* Magnetic Resonance in Medicine, 50(1), 1-6. — the delay model.
- Block, K. T., & Uecker, M. (2011). *Simple method for adaptive gradient-delay compensation in radial MRI.* Proc. Intl. Soc. Mag. Reson. Med. 19, 2816. — [`OpposingSpokes`](@ref).
- Moussavi, A., Untenberger, M., Uecker, M., & Frahm, J. (2014). *Correction of gradient-induced phase errors in radial MRI.* Magnetic Resonance in Medicine, 71(1), 308-312. <https://doi.org/10.1002/mrm.24643> — the quadratic delay model fitted by [`OpposingSpokes`](@ref).
- Rosenzweig, S., Holme, H. C. M., & Uecker, M. (2019). *Simple auto-calibrated gradient delay estimation from few spokes using radial intersections (RING).* Magnetic Resonance in Medicine, 81(3), 1898-1906. <https://doi.org/10.1002/mrm.27506> — [`RING`](@ref).
