"""
    PartialFourierFilter

Supertype of the k-space weightings accepted as `filter` by [`Homodyne`](@ref):
[`LinearRamp`](@ref) and [`StepRamp`](@ref).
"""
abstract type PartialFourierFilter end

"""
    LinearRamp() <: PartialFourierFilter

Homodyne weighting that falls linearly from 2 to 0 across the symmetric band around the k-space
center, toward the unacquired side; 2 on the rest of the acquired side.
"""
struct LinearRamp <: PartialFourierFilter end

"""
    StepRamp() <: PartialFourierFilter

Homodyne weighting with a step: 1 across the symmetric band around the k-space center, 2 on the
rest of the acquired side, 0 on the unacquired side.
"""
struct StepRamp <: PartialFourierFilter end

"""
    partial_fourier_band(acq::CartesianAcquisitionInfo) -> NamedTuple

Find the partially acquired dimension of a Cartesian acquisition from its sampling mask and return
`(dim, symmetric_range, acquired_range, total_size)`: the dimension, the band acquired
symmetrically around the k-space center `N ÷ 2 + 1`, the acquired range and the dimension's size.

Only dimensions 1 and 2 are inspected. `dim` is the one of them whose acquired range is truncated
when the other is fully sampled, and 2 otherwise (neither or both truncated). Throws an
`ArgumentError` when the acquisition has no sampling mask or the acquired range does not extend
past the k-space center on both sides.
"""
function partial_fourier_band(acq::CartesianAcquisitionInfo)
    _reject_partitioned(acq.kspace_data, "partial-Fourier band detection")
    @argcheck !isnothing(acq.subsampling) "Acquisition has no subsampling mask"
    img_sz = get_image_size(acq)
    spatial_sz = (img_sz[1], img_sz[2])
    mask = to_displayable_mask(acq.subsampling, spatial_sz)

    # Check for asymmetry along dimension 1 (kx) or dimension 2 (ky)
    proj_y = vec(any(mask; dims = 1))
    proj_x = vec(any(mask; dims = 2))

    y_acq = findall(proj_y)
    x_acq = findall(proj_x)

    dim, acq_idx, N = if length(y_acq) < spatial_sz[2] && length(x_acq) == spatial_sz[1]
        (2, y_acq, spatial_sz[2])
    elseif length(x_acq) < spatial_sz[1] && length(y_acq) == spatial_sz[2]
        (1, x_acq, spatial_sz[1])
    else
        (2, y_acq, spatial_sz[2])
    end

    k_min = first(acq_idx)
    k_max = last(acq_idx)
    k_center = N ÷ 2 + 1

    half_band = min(k_center - k_min, k_max - k_center)
    # The phase estimate comes from the band acquired on both sides of the center; without one,
    # there is no symmetric band and the Homodyne ramp divides by zero.
    half_band >= 1 || throw(
        ArgumentError(
            "partial-Fourier reconstruction needs the acquired $(dim == 1 ? "kx" : "ky") range to extend past the " *
                "k-space center on both sides, but the acquired range is $(k_min):$(k_max) and the center is $k_center."
        )
    )
    sym_range = (k_center - half_band):(k_center + half_band)

    return (
        dim = dim,
        symmetric_range = sym_range,
        acquired_range = k_min:k_max,
        total_size = N,
    )
end

# A partial-Fourier method's `coil_combination` applied to its per-coil images `x` (coil axis `c`):
# `AdjointSensitivity` sums them weighted by the conjugate maps, keeping the coil axis as a
# singleton so that `_pf_finish` can drop it; the other combinations need the per-coil images.
function _pf_combine_adjoint(x, coil_combination, acq, c)
    coil_combination isa AdjointSensitivity && c != 0 || return x
    return sum(x .* conj.(unname(acq.sensitivity_maps)); dims = c)
end

# The image a partial-Fourier method returns from its per-coil (or, for `AdjointSensitivity`,
# already combined) images `x`.
function _pf_finish(acq, x, coil_combination, c)
    c == 0 && return _pf_finalize(acq, coil_combination isa RootSumSquares ? abs.(x) : x, false, 0)
    coil_combination isa AdjointSensitivity && return _pf_finalize(acq, x, true, c)
    coil_combination isa RootSumSquares && return _pf_finalize(acq, sqrt.(sum(abs2, x; dims = c)), true, c)
    return _pf_finalize(acq, x, false, c)
end

# Takes any `AcquisitionInfo`: the partial-Fourier methods that named it only ever pass a
# Cartesian one, but `DirectReconstruction`'s non-Cartesian coil combination needs exactly the
# same "drop the reduced axis, then reconcile the image's dimension names" step.
function _pf_finalize(acq::AcquisitionInfo, img_out, coil_reduced::Bool, c_dim::Int)
    if coil_reduced && c_dim > 0
        img_out = dropdims(img_out; dims = c_dim)
    end
    if acq.kspace_data isa NamedDimsArray
        # `get_image_dims` describes the *combined* image, so it carries a `:coil` axis only when
        # the acquisition has no sensitivity maps (nothing consumed the coil axis). Both ends have
        # to be reconciled here: drop `:coil` when the channels were combined, and re-insert it at
        # `c_dim` when they were not but the maps had already removed it from the image dims.
        img_dims = get_image_dims(acq)
        out_dims = if coil_reduced
            filter(!=(:coil), img_dims)
        elseif :coil in img_dims || c_dim == 0
            img_dims
        else
            (img_dims[1:(c_dim - 1)]..., :coil, img_dims[c_dim:end]...)
        end
        return NamedDimsArray{out_dims}(unname(img_out))
    end
    return img_out
end

function _get_full_kspace(acq::CartesianAcquisitionInfo)
    raw_ksp = unname(acq.kspace_data)
    if isnothing(acq.subsampling)
        return copy(raw_ksp)
    end
    img_sz = get_image_size(acq)
    spatial_sz = (img_sz[1], img_sz[2])
    mask = to_displayable_mask(acq.subsampling, spatial_sz)

    trailing_dims = if size(raw_ksp, 1) == count(mask)
        size(raw_ksp)[2:end]
    else
        size(raw_ksp)[3:end]
    end
    full_ksp = fill!(similar(raw_ksp, spatial_sz..., trailing_dims...), zero(eltype(raw_ksp)))

    # Integer indices, moved to where the k-space lives, index a device array too.
    if size(raw_ksp, 1) == count(mask)
        full_ksp_flat = reshape(full_ksp, prod(spatial_sz), :)
        sampled = _to_storage_of(raw_ksp, findall(vec(mask)))
        view(full_ksp_flat, sampled, :) .= reshape(raw_ksp, count(mask), :)
    elseif ndims(raw_ksp) >= 2 && size(raw_ksp, 2) == count(any(mask; dims = 1)) && size(raw_ksp, 1) == spatial_sz[1]
        acq_y = _to_storage_of(raw_ksp, findall(vec(any(mask; dims = 1))))
        view(reshape(full_ksp, spatial_sz..., :), :, acq_y, :) .= reshape(raw_ksp, spatial_sz[1], length(acq_y), :)
    elseif ndims(raw_ksp) >= 2 && size(raw_ksp, 1) == count(any(mask; dims = 2)) && size(raw_ksp, 2) == spatial_sz[2]
        acq_x = _to_storage_of(raw_ksp, findall(vec(any(mask; dims = 2))))
        view(reshape(full_ksp, spatial_sz..., :), acq_x, :, :) .= reshape(raw_ksp, length(acq_x), spatial_sz[2], :)
    else
        full_ksp = copy(raw_ksp)
    end
    return full_ksp
end
