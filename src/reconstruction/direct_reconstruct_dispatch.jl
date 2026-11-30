function _direct_reconstruct_components(𝒜, acq_data, method::ReconstructionMethod, config; scale_override = nothing)
    @step "Getting initial estimate" config begin
        x̂ = 𝒜' * _measurement(acq_data.kspace_data)
    end
    scale = _resolve_scale(𝒜, x̂, acq_data, method, config, scale_override)
    # The warm start is rescaled after `scale` is read from `x̂`, so it does not change `scale`.
    x̂s, L, curvature = _scale_default_warm_start(𝒜, x̂, _adjoint_measurement(acq_data), method, config)
    return x̂s, scale, _warm_start_prior(L, curvature)
end

# The scale is either imposed by the caller (task splitting uses one shared scale for every slice),
# derived from the direct estimate, or absent; a zero estimate would blow up the scaled problem, so it
# falls back to no scaling. `𝒜` is the operator `x̂` was formed with.
function _resolve_scale(𝒜, x̂, acq_data, method, config, scale_override)
    if !isnothing(scale_override)
        scale = scale_override
        log_message(config.verbosity, @sprintf("Using scaling factor: %g", scale))
    elseif config.scaling != NoScaling()
        @step "Computing scaling factor" config begin
            x_s, E = _scale_input(𝒜, x̂, acq_data, method, config)
            scale = get_scale(config.scaling, acq_data, x_s, E)
            E === 𝒜 || _release_device_plans!(E, _storage_template(acq_data))
        end
        if scale == 0
            @warn "The computed scale is zero (the direct reconstruction is all zeros); using scale = 1 instead."
            scale = 1
        end
        log_message(config.verbosity, @sprintf("Using scaling factor: %g", scale))
    else
        scale = 1
    end
    return real(eltype(x̂))(scale)
end

# The image the scale is read from, and the operator that formed it: the image-only encoding's
# adjoint when a signal model sits between the variable and the image, else `x̂` and `𝒜` themselves.
function _scale_input(𝒜, x̂, acq_data, method, config)
    method isa IterativeReconstruction && method.signal_model !== nothing || return x̂, 𝒜
    E = get_encoding_operator(acq_data; threaded = config.threaded)
    return E' * _measurement(acq_data.kspace_data), E
end

"""
    _direct_coil_dim(acq::CartesianAcquisitionInfo)

Integer position of the coil axis in `acq.kspace_data`, or `0` when there is none. Resolved from
dimension names when the k-space is a `NamedDimsArray`, else assumed to immediately follow the
sampled k-space dimensions (`3` for a fully sampled 2D grid, `4` for 3D, one fewer for each pair of
axes a subsampling mask joins). [`_direct_image_coil_dim`](@ref) translates it to a position among
the image dimensions.
"""
function _direct_coil_dim(acq::CartesianAcquisitionInfo)
    if _has_dimnames(acq.kspace_data)
        idx = findfirst(==(:coil), dimnames(acq.kspace_data))
        return isnothing(idx) ? 0 : Int(idx)
    end
    sample_dims = _get_sample_dims_count(acq)
    return ndims(acq.kspace_data) > sample_dims ? sample_dims + 1 : 0
end

"""
    _default_coil_combination(acq::AcquisitionInfo)

What a direct method's default (`nothing`) coil combination resolves to. Without sensitivity maps
the coil axis of a multi-coil acquisition is a batch dimension and the reconstruction is one image
per channel, so `NoCoilCombination` is what actually happens and what the method should say it
does. With maps, the default is the SNR-optimal `AdjointSensitivity`.
"""
function _default_coil_combination(acq::AcquisitionInfo)
    return isnothing(acq.sensitivity_maps) && _direct_coil_dim(acq) != 0 ? NoCoilCombination() : AdjointSensitivity()
end

"""
    lower(method::DirectReconstruction, acq::AcquisitionInfo)

Resolve the default (`nothing`) coil combination against the acquisition; see
[`_default_coil_combination`](@ref).
"""
lower(::DirectReconstruction{Nothing}, acq::AcquisitionInfo) = DirectReconstruction(_default_coil_combination(acq))

# The coil combination a direct method applies, or `nothing` for a method without one.
_coil_combination(::ReconstructionMethod) = nothing
_coil_combination(method::Union{DirectReconstruction, GRAPPA, SPIRiT, Homodyne, POCS, PhaseConstrained}) =
    method.coil_combination

"""
    _coil_output(coil_combination, acq, xs, coil)

The dimension names (`xs = get_image_dims(acq)`, `coil = :coil`) or sizes (`xs = get_image_size(acq)`,
`coil` the channel count) of an image reconstructed from `acq` with `coil_combination`, which differ
from the acquisition's image dimensions in two cases:

- a maps-less acquisition whose coil axis is combined (by anything but `NoCoilCombination`) loses
  that axis;
- an acquisition with maps, whose image dimensions have no coil axis, gains one at
  `_direct_image_coil_dim(acq)` when its channels are left uncombined (`NoCoilCombination`).
"""
function _coil_output(coil_combination, acq::AcquisitionInfo, xs, coil)
    c = _direct_image_coil_dim(acq)
    (c == 0 || isnothing(coil_combination)) && return xs
    if isnothing(acq.sensitivity_maps) && !(coil_combination isa NoCoilCombination)
        return (xs[1:(c - 1)]..., xs[(c + 1):end]...)
    elseif !isnothing(acq.sensitivity_maps) && coil_combination isa NoCoilCombination
        return (xs[1:(c - 1)]..., coil, xs[c:end]...)
    end
    return xs
end

# Whether `method` removes the coil axis of a maps-less acquisition's image (see `_coil_output`).
function _combines_coils(method::ReconstructionMethod, acq::AcquisitionInfo)
    cc = _coil_combination(method)
    return isnothing(acq.sensitivity_maps) && _direct_coil_dim(acq) != 0 && !(cc isa Union{Nothing, NoCoilCombination})
end

# Whether `method` adds a coil axis to the image of an acquisition with maps (see `_coil_output`).
function _restores_coils(method::ReconstructionMethod, acq::AcquisitionInfo)
    return !isnothing(acq.sensitivity_maps) && _direct_coil_dim(acq) != 0 && _coil_combination(method) isa NoCoilCombination
end

"""
    _needs_all_coils(method, acq)

Whether task splitting must keep the coil axis of a maps-less acquisition whole. A method that
combines the coils needs every channel at once; slicing the axis would reduce one channel at a time.
GRAPPA and SPIRiT also need every channel when they leave the channels uncombined, because each
channel's missing samples are predicted from all of them.
"""
_needs_all_coils(method::ReconstructionMethod, acq::AcquisitionInfo) = _combines_coils(method, acq)
_needs_all_coils(::Union{GRAPPA, SPIRiT}, acq::AcquisitionInfo) = isnothing(acq.sensitivity_maps) && _direct_coil_dim(acq) != 0

# Whether `method` reads the calibration profiles of the whole acquisition, which a task of a split
# reconstruction does not carry (see `get_acquisition_info_slice`).
_calibrates_on_profiles(::ReconstructionMethod) = false
_calibrates_on_profiles(method::Union{GRAPPA, SPIRiT}) = method.calibration === :extra_profiles

# `method` with its `calibration` keyword resolved against `acq` (see `_calibration_source`).
function _with_calibration_source(method::Union{GRAPPA, SPIRiT}, acq::AcquisitionInfo)
    source = _calibration_source(acq, method.calibration, "calibrate the $(nameof(typeof(method))) kernel on")
    source === method.calibration && return method
    kw = NamedTuple(f => getfield(method, f) for f in fieldnames(typeof(method)))
    return typeof(method).name.wrapper(; kw..., calibration = source)
end

"""
    _direct_image_coil_dim(acq::AcquisitionInfo)

Position of the coil axis among the *image* dimensions of a maps-less acquisition, which is also
where a direct method's per-coil images carry it. It differs from `_direct_coil_dim`, which is a
k-space position, by the same offset task splitting uses to map image dimensions onto k-space
dimensions: a subsampled or partitioned k-space has fewer Fourier dimensions than the image it
encodes.
"""
function _direct_image_coil_dim(acq::CartesianAcquisitionInfo)
    c_dim = _direct_coil_dim(acq)
    c_dim == 0 && return 0
    return c_dim + length(get_fourier_image_dims(acq)) - length(get_fourier_kspace_dims(acq))
end
# The non-Cartesian `_direct_coil_dim` is already an image position.
_direct_image_coil_dim(acq::NonCartesianAcquisitionInfo) = _direct_coil_dim(acq)

# Number of channels, 1 for an acquisition without a coil axis.
_coil_count(acq::AcquisitionInfo) = (c = _direct_coil_dim(acq); c == 0 ? 1 : size(acq.kspace_data, c))

# Number of 2D frames behind the coil axis (all trailing k-space axes when there is none).
function _direct_frames(acq::CartesianAcquisitionInfo)
    c = _direct_coil_dim(acq)
    start = c == 0 ? _get_sample_dims_count(acq) + 1 : c + 1
    return prod(_ksp_trailing_size(acq.kspace_data, start); init = 1)
end

# A full 2D k-space (`_get_full_kspace`) as `Nx × Ny × Nc × frames`, the layout GRAPPA and SPIRiT
# work in. `_check_direct_2d` guarantees the coil axis, if any, is the third.
function _direct_frames_view(full_ksp::AbstractArray, acq::CartesianAcquisitionInfo)
    return reshape(full_ksp, size(full_ksp, 1), size(full_ksp, 2), _coil_count(acq), _direct_frames(acq))
end

function variable_size(method::DirectMethod, acq::AcquisitionInfo)
    return _coil_output(_coil_combination(method), acq, get_image_size(acq), _coil_count(acq))
end
output_dims(method::DirectMethod, acq::AcquisitionInfo) = _coil_output(_coil_combination(method), acq, get_image_dims(acq), :coil)
variable_dims(method::DirectMethod, acq::AcquisitionInfo) = output_dims(method, acq)

# An explicit `AdjointSensitivity` on a multi-coil acquisition without sensitivity maps is an
# error: that combination is defined by the maps.
function _check_adjoint_needs_maps(method::ReconstructionMethod, acq::AcquisitionInfo)
    if isnothing(acq.sensitivity_maps) && _direct_coil_dim(acq) != 0 && _coil_combination(method) isa AdjointSensitivity
        throw(
            ArgumentError(
                "AdjointSensitivity coil combination needs sensitivity maps, and this acquisition carries none. " *
                    "Pass NoCoilCombination() for the per-channel images, RootSumSquares() for the maps-free " *
                    "combination, or attach sensitivity maps (see estimate_sensitivities)."
            )
        )
    end
    return nothing
end

# GRAPPA, SPIRiT and the partial-Fourier methods work on 2D multi-coil k-space with the coil axis,
# if any, right after the two spatial axes.
_check_direct_2d(method::ReconstructionMethod, acq) = _check_direct_2d(string(nameof(typeof(method))), acq)
function _check_direct_2d(name::AbstractString, acq::CartesianAcquisitionInfo)
    acq.is3D && throw(
        ArgumentError(
            "$name reconstructs 2D k-space, but this acquisition is 3D (is3D = true). Use an " *
                "IterativeReconstruction, or reconstruct each 2D slice as its own acquisition."
        )
    )
    c = _direct_image_coil_dim(acq)
    c in (0, 3) || throw(
        ArgumentError(
            "$name expects the coil axis right after the two k-space axes, but it is image dimension $c " *
                "of $(get_image_dims(acq)). Permute the k-space so that :coil is its third axis."
        )
    )
    return nothing
end

"""
    _calibration_region(mask::AbstractMatrix{Bool}, calib_size) -> (rx, ry)

The fully sampled rectangle GRAPPA and SPIRiT calibrate on: grown from the k-space center
(`N ÷ 2 + 1` per axis) one row or column at a time while every sample of the new row or column is
acquired, and never past the `calib_size` window centered there. Empty ranges when the center
itself was not acquired.
"""
function _calibration_region(mask::AbstractMatrix{Bool}, calib_size)
    Nx, Ny = size(mask)
    wx, wy = _centered_window(Nx, calib_size[1]), _centered_window(Ny, calib_size[2])
    cx, cy = Nx ÷ 2 + 1, Ny ÷ 2 + 1
    (cx in wx && cy in wy && mask[cx, cy]) || return 1:0, 1:0
    x0 = x1 = cx
    y0 = y1 = cy
    grown = true
    while grown
        grown = false
        if y1 < last(wy) && all(@view mask[x0:x1, y1 + 1])
            y1 += 1
            grown = true
        end
        if y0 > first(wy) && all(@view mask[x0:x1, y0 - 1])
            y0 -= 1
            grown = true
        end
        if x1 < last(wx) && all(@view mask[x1 + 1, y0:y1])
            x1 += 1
            grown = true
        end
        if x0 > first(wx) && all(@view mask[x0 - 1, y0:y1])
            x0 -= 1
            grown = true
        end
    end
    return x0:x1, y0:y1
end

# The `Nx × Ny` mask of the samples GRAPPA and SPIRiT calibrate on for `source` `:kspace` (the
# acquired samples) or `:extra_profiles` (the samples every slice's calibration profiles reach).
function _calibration_mask(acq::CartesianAcquisitionInfo, source::Symbol)
    img = get_image_size(acq)
    source === :kspace && return to_displayable_mask(acq.subsampling, (img[1], img[2]))
    return _profiles_mask(last(_calibration_grid(acq)))
end
_profiles_mask(sampled) = dropdims(all(sampled; dims = 3); dims = 3)

"""
    _kernel_calibration(acq, source, frames) -> (cal, cal_frame, mask)

The k-space GRAPPA and SPIRiT fit their kernels on: an `Nx × Ny × Nc × n` array `cal`, the index
into its last axis for each frame of `frames` (`_direct_frames_view`), and the `Nx × Ny` mask
of [`_calibration_mask`](@ref). With `source = :kspace` every frame calibrates on itself. With
`:extra_profiles` the calibration profiles, placed on the grid by `_calibration_grid`, hold one
block per slice; each frame calibrates on its slice's block, or on the only one.
"""
function _kernel_calibration(acq::CartesianAcquisitionInfo, source::Symbol, frames)
    source === :kspace && return frames, collect(axes(frames, 4)), _calibration_mask(acq, :kspace)
    grid, sampled = _calibration_grid(acq)
    nz = size(sampled, 3)
    cal = reshape(parent(grid), size(grid, 1), size(grid, 2), size(grid, 3), nz)
    nz == 1 && return cal, fill(1, size(frames, 4)), _profiles_mask(sampled)
    # `_calibration_grid` has matched the slices to the k-space's :z axis.
    ksp = acq.kspace_data
    c = _direct_coil_dim(acq)
    first_frame_axis = c == 0 ? _get_sample_dims_count(acq) + 1 : c + 1
    z = findfirst(==(_SLICE_AXIS), dimnames(ksp)) - first_frame_axis + 1
    frame_index = CartesianIndices(size(ksp)[first_frame_axis:end])
    return cal, [Tuple(i)[z] for i in frame_index], _profiles_mask(sampled)
end

# The `k` indices of `1:n` centered on `n ÷ 2 + 1` (one more below than above when `k` is even),
# clipped to the grid.
function _centered_window(n::Integer, k::Integer)
    lo = n ÷ 2 + 1 - k ÷ 2
    return max(1, lo):min(n, lo + k - 1)
end

function check_applicable(method::DirectReconstruction, acq::AcquisitionInfo)
    _check_adjoint_needs_maps(method, acq)
    return nothing
end

function check_applicable(method::Union{Homodyne, POCS, PhaseConstrained}, acq::CartesianAcquisitionInfo)
    _check_direct_2d(method, acq)
    _check_adjoint_needs_maps(method, acq)
    return nothing
end

function check_applicable(method::Union{GRAPPA, SPIRiT, Homodyne, POCS, PhaseConstrained}, ::NonCartesianAcquisitionInfo)
    throw(
        ArgumentError(
            "$(nameof(typeof(method))) is a Cartesian method: it works on a regular k-space grid. Use an " *
                "IterativeReconstruction (or DirectReconstruction for gridding) on non-Cartesian data."
        )
    )
end

"""
    _direct_reconstruct_coil_combined(acq_data, method::DirectReconstruction, 𝒜)

`DirectReconstruction`'s own coil combination: `𝒜' * kspace_data` bakes in `AdjointSensitivity`
combination whenever sensitivity maps are present (via `_compose_with_sensitivity`) and cannot
express `RootSumSquares` or `NoCoilCombination`, so those are dispatched explicitly here, the same
way the shared `_kspace_to_image` helper (used by GRAPPA/SPIRiT/`KSpaceToImage`) does -- but from a
freshly-built sensitivity-free encoding operator rather than assuming `kspace_data` is already a
complete (zero-filled) grid, since `DirectReconstruction` also runs on subsampled data. The
non-Cartesian method below does the same from the gridding adjoint.

`AdjointSensitivity` is `𝒜'` itself and reuses the operator it is handed. Rebuilding a
sensitivity-free operator for it gives the same image bit for bit, but costs a second operator
build per slice. In a task-split reconstruction (12 slices, 30 cine frames) those builds made up
half of all allocations, and at 8-16 threads the slices spent 30-70 % of the time in GC.
Measured on the torso cine adjoint (EPYC 7763), reusing `𝒜'` took 47.6 → 27.4 ms at 1 thread
and 55.0 → 11.6 ms at 16.
"""
function _direct_reconstruct_coil_combined(
        acq_data::CartesianAcquisitionInfo, method::DirectReconstruction, 𝒜; threaded::Bool = true,
    )
    smaps = acq_data.sensitivity_maps
    if method.coil_combination isa AdjointSensitivity
        # With maps, `𝒜` composes the sensitivity operator (`_compose_with_sensitivity`), so its
        # adjoint is exactly this combination. Without them, `check_applicable` has already
        # rejected any acquisition with a coil axis; what reaches here is single-channel data,
        # where the combination is the bare adjoint.
        return 𝒜' * _measurement(acq_data.kspace_data)
    end
    if _direct_coil_dim(acq_data) == 0
        # No coil axis at all: nothing for any combination choice to do.
        return 𝒜' * _measurement(acq_data.kspace_data)
    end
    # The coil images below are image-shaped, so the coil axis is addressed by its image position:
    # a subsampled k-space (`(:kx, :kyz, :coil)`) has fewer axes in front of it than the image.
    c_dim = _direct_image_coil_dim(acq_data)

    # `𝒜` always bakes sensitivity composition in when `smaps` is present
    # (`_compose_with_sensitivity`); rebuild the bare (sensitivity-free) encoding operator so
    # per-coil images stay correctly zero-filled/gridded even for a Cartesian-subsampled
    # acquisition, then dispatch the combination explicitly.
    ℬ = isnothing(smaps) ? 𝒜 :
        get_encoding_operator(CartesianAcquisitionInfo(acq_data; sensitivity_maps = nothing); threaded)
    coil_imgs = unname(ℬ' * _measurement(acq_data.kspace_data))
    ℬ === 𝒜 || _release_device_plans!(ℬ, _storage_template(acq_data))

    img_out, coil_reduced = if method.coil_combination isa RootSumSquares
        sqrt.(sum(abs2, coil_imgs; dims = c_dim)), true
    elseif method.coil_combination isa NoCoilCombination
        coil_imgs, false
    else
        throw(ArgumentError("Unsupported coil combination: $(typeof(method.coil_combination))"))
    end
    return _pf_finalize(acq_data, img_out, coil_reduced, c_dim)
end
"""
    _direct_coil_dim(acq::NonCartesianAcquisitionInfo)

Integer position of the coil axis in the *image* a sensitivity-free gridding adjoint produces, or
`0` when the acquisition is single-channel. The non-Cartesian adjoint maps samples to the image
grid, so the coil axis sits directly after the spatial dimensions rather than wherever it lives in
the (sample-indexed) k-space array.
"""
function _direct_coil_dim(acq::NonCartesianAcquisitionInfo)
    isnothing(acq.kspace_data) && return 0
    if _has_dimnames(acq.kspace_data)
        :coil ∈ dimnames(acq.kspace_data) || return 0
    else
        # A per-frame trajectory's frame axes end the k-space, so only a k-space with more axes than
        # samples and frames together has a coil axis.
        ndims(acq.kspace_data) > _get_sample_dims_count(acq) + _frame_dims(acq) || return 0
    end
    return length(acq.image_size) + 1
end

function _direct_reconstruct_coil_combined(
        acq_data::NonCartesianAcquisitionInfo, method::DirectReconstruction, 𝒜; threaded::Bool = true,
    )
    smaps = acq_data.sensitivity_maps
    c_dim = _direct_coil_dim(acq_data)
    if c_dim == 0 || (method.coil_combination isa AdjointSensitivity)
        # Single-channel data, or the combination `𝒜'` already performs: nothing extra to do.
        return 𝒜' * _measurement(acq_data.kspace_data)
    end
    # As in the Cartesian case: `𝒜` composes the sensitivity operator in whenever maps are
    # present, so the per-coil gridded images need a freshly built, sensitivity-free operator.
    ℬ = isnothing(smaps) ? 𝒜 :
        get_encoding_operator(AcquisitionInfo(acq_data; sensitivity_maps = nothing); threaded)
    coil_imgs = unname(ℬ' * _measurement(acq_data.kspace_data))
    ℬ === 𝒜 || _release_device_plans!(ℬ, _storage_template(acq_data))
    img_out, coil_reduced = if method.coil_combination isa RootSumSquares
        sqrt.(sum(abs2, coil_imgs; dims = c_dim)), true
    elseif method.coil_combination isa NoCoilCombination
        coil_imgs, false
    else
        throw(ArgumentError("Unsupported coil combination: $(typeof(method.coil_combination))"))
    end
    return _pf_finalize(acq_data, img_out, coil_reduced, c_dim)
end

function _direct_reconstruct(𝒜, acq_data, x₀, method::ReconstructionMethod, config; scale_override = nothing)
    direct_recon_only = method isa DirectMethod
    # `_reconstruct_dispatch_plain` refuses an x₀ for a direct method.
    @assert isnothing(x₀) || !direct_recon_only
    is_default_iterative_adjoint = false
    if isnothing(x₀)
        @step (direct_recon_only ? "Reconstructing image" : "Getting initial estimate") config begin
            threaded = config.threaded
            if method isa DirectReconstruction
                x₀ = _direct_reconstruct_coil_combined(acq_data, method, 𝒜; threaded)
            elseif !(method isa DirectMethod)
                x₀ = 𝒜' * _measurement(acq_data.kspace_data)
                is_default_iterative_adjoint = true
            else
                x₀ = _direct_reconstruct(
                    acq_data, method; progress = progress_tick(config.verbosity), threaded
                )
            end
        end
    end
    # A direct reconstruction is returned in the units of the data: there is no scaled problem,
    # so there is no scale to undo, and `disable_inverse_scale_output` has nothing to skip.
    direct_recon_only && return x₀, one(real(eltype(x₀))), _NO_PRIOR
    scale = _resolve_scale(𝒜, x₀, acq_data, method, config, scale_override)
    # Only the case that actually produced a fresh default adjoint here is rescaled, not a
    # caller-supplied x₀.
    is_default_iterative_adjoint || return x₀, scale, _NO_PRIOR
    x̂, L, curvature = _scale_default_warm_start(𝒜, x₀, _adjoint_measurement(acq_data), method, config)
    return x̂, scale, _warm_start_prior(L, curvature)
end
