"""
    normalize_sensitivity_maps(acq::AcquisitionInfo; threshold = 1.0e-4)
    normalize_sensitivity_maps(maps::AbstractArray; threshold = 1.0e-4, coil_dim = nothing)

Return a copy of the sensitivity maps rescaled so that `Σ_c |S_c(r)|² = 1` at every voxel that
carries signal (the conventional SENSE scaling). The maps are divided by the real, positive,
per-voxel factor `sqrt(Σ_c |S_c|²)`, which keeps the relative magnitude and phase between coils.

Voxels where `Σ_c |S_c|²` is below `threshold` times its maximum are set to zero instead: there the
sum is noise, and dividing by it would amplify that noise. `threshold` must lie in `[0, 1)`.

The coil axis of an acquisition's maps is their `:coil` dimension, else the axis after the spatial
image axes. For an array it is `coil_dim`, else the `:coil` dimension of a `NamedDimsArray`, else
dimension 4 of an array with four or more dimensions and dimension 3 otherwise. An acquisition
without sensitivity maps is returned unchanged.

# Notes
After normalization the sensitivity operator is a contraction, so `‖𝒜‖ ≤ ‖ℱ‖`, the norm of the
single-coil (subsampled) Fourier operator, whatever the maps. For a Cartesian acquisition that bound
is `√N`, `N` the voxel count of the transformed axes (`nx·ny` or `nx·ny·nz`; the DFT is
unnormalized), reached at full sampling. The image and the regularization strengths `λ` then have
a scale that is comparable across datasets. Normalization is not applied automatically: it changes the units of
the reconstructed image, and maps from other sources are generally not normalized.

# Examples
```julia
using Random
Random.seed!(0)
ksp = NamedDimsArray{(:kx, :ky, :coil)}(rand(ComplexF32, 32, 32, 4))
maps = NamedDimsArray{(:x, :y, :coil)}(rand(ComplexF32, 32, 32, 4))
acq = AcquisitionInfo(ksp; sensitivity_maps = maps)
normalized = normalize_sensitivity_maps(acq)
```
"""
function normalize_sensitivity_maps(
        acq::AcquisitionInfo;
        threshold::Real = 1.0e-4,
    )
    isnothing(acq.sensitivity_maps) && return acq
    normalized = normalize_sensitivity_maps(acq.sensitivity_maps; threshold, coil_dim = _maps_coil_dim(acq))
    return AcquisitionInfo(acq; sensitivity_maps = normalized)
end

function normalize_sensitivity_maps(
        maps::AbstractArray;
        threshold::Real = 1.0e-4,
        coil_dim = nothing,
    )
    _check_one_based("maps", maps)
    @argcheck 0 <= threshold < 1 "threshold ($threshold) must be in [0, 1)"
    c_idx = _resolve_coil_dim(maps, coil_dim)
    T = real(eltype(maps))
    total = sum(abs2, maps; dims = c_idx)
    cutoff = T(threshold) * maximum(total)
    return @. maps * _normalization_scale(total, cutoff)
end

# A voxel with no signal keeps its zeros rather than being divided by noise. Written as a named
# function so it fuses into the broadcast above instead of materializing a whole array of factors.
_normalization_scale(total::T, cutoff::T) where {T} =
    (total > 0 && total >= cutoff) ? inv(sqrt(total)) : zero(T)
