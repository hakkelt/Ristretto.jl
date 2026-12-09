struct TaskSplittingPlan{N, M, K <: Tuple, L}
    variable_size::NTuple{N, Int}
    variable_batch_dims::NTuple{M, Int}
    # Not `NTuple{K, Int}`: a partitioned k-space has no size along its ragged dimension, and
    # carries a `Colon` there instead. Every dimension task splitting actually indexes — the batch
    # dimensions — is an `Int` in both layouts.
    kspace_size::K
    kspace_batch_dims::NTuple{L, Int}
    slices_sensitivity_maps::Bool
    # Size of the *reconstructed image* per non-batch layout. Equals `variable_size` unless a
    # shape-changing `signal_model` (e.g. `TemporalBasis` with K < Nt) is in play, in which case
    # the signal-model-affected dims carry their expanded image size here. Used only to allocate
    # the merged output in `stack_*_image_slices`.
    output_size::NTuple{N, Int}
end

function get_task_splitting_plan(acq_data, method::ReconstructionMethod, config)
    (_task_splitting_disabled(config, acq_data, method) || _calibrates_on_profiles(method)) && return nothing
    method = default_spatial_dims(method, acq_data)

    image_dims = get_image_dims(acq_data)
    variable_batch_dims = _variable_batch_dims(method, acq_data, image_dims)

    if variable_batch_dims == () # no batch dimensions, no splitting
        return nothing
    end

    var_size = variable_size(method, acq_data)
    if variable_batch_dims[1] isa Symbol # convert to indices
        variable_batch_dims = tuple(findall(in(variable_batch_dims), collect(image_dims))...)
    end

    out_size = _plan_output_size(method, acq_data, image_dims, var_size)
    kspace_size = _ksp_plan_size(acq_data.kspace_data)
    kspace_batch_dims = _kspace_batch_dims(acq_data, variable_batch_dims)
    slices_sensitivity_maps = (
        !isnothing(acq_data.sensitivity_maps) &&
            ndims(acq_data.sensitivity_maps) == 4 && # if true, the third dimension of the image must be the slice dimension
            3 ∈ variable_batch_dims
    )

    # Everything above is resolved against `image_dims`; the result's layout may differ from it by
    # the coil axis (see `_result_layout_batch_dims`). Done after `kspace_batch_dims` and
    # `slices_sensitivity_maps`, which need the image-layout index.
    variable_batch_dims = _result_layout_batch_dims(method, acq_data, variable_batch_dims)

    return TaskSplittingPlan(
        var_size,
        variable_batch_dims,
        kspace_size,
        kspace_batch_dims,
        slices_sensitivity_maps,
        out_size,
    )
end

# The image/variable dimensions that can be used for task splitting: the non-Fourier image
# dimensions that no regularization, signal model or coil-reading direct method acts on.
function _variable_batch_dims(method, acq_data, image_dims)
    variable_batch_dims = collect(get_nonfourier_image_dims(acq_data))
    variable_batch_dims = _drop_model_affected_dims(variable_batch_dims, method, image_dims)
    # A direct method that reads every channel of a maps-less acquisition at once (see
    # `_needs_all_coils`) consumes the coil axis exactly as a sensitivity operator would: it is
    # not a batch dimension.
    if _needs_all_coils(method, acq_data)
        variable_batch_dims = setdiff(variable_batch_dims, (image_dims[_direct_image_coil_dim(acq_data)],))
    end
    return tuple(variable_batch_dims...)
end

_drop_model_affected_dims(dims, ::ReconstructionMethod, image_dims) = dims
function _drop_model_affected_dims(dims, method::IterativeReconstruction, image_dims)
    for reg in method.regularization
        affected_dims = get_affected_dims(reg, image_dims)
        dims = setdiff(dims, affected_dims)
    end
    if method.signal_model !== nothing
        affected_dims = get_affected_dims(method.signal_model, image_dims)
        dims = setdiff(dims, affected_dims)
    end
    return dims
end

# The merged output has the reconstructed *image* size; it differs from `var_size` only
# where a shape-changing signal model expands a variable dimension (e.g. subspace K -> Nt).
_plan_output_size(::ReconstructionMethod, acq_data, image_dims, var_size) = var_size
function _plan_output_size(method::IterativeReconstruction, acq_data, image_dims, var_size)
    method.signal_model === nothing && return var_size
    img_size = get_image_size(acq_data)
    aff = get_affected_dims(method.signal_model, image_dims)
    aff_idx = findall(in(aff), collect(image_dims))
    return ntuple(d -> d in aff_idx ? img_size[d] : var_size[d], length(var_size))
end

# How the variable batch dimensions map to k-space batch dimensions.
function _kspace_batch_dims(acq_data, variable_batch_dims)
    kspace_fourier_dims = get_fourier_kspace_dims(acq_data)
    image_fourier_dims = get_fourier_image_dims(acq_data)
    dim_index_offset = length(image_fourier_dims) - length(kspace_fourier_dims)
    if !isnothing(acq_data.sensitivity_maps)
        dim_index_offset -= 1 # account for coil dimension in k-space
    end
    return tuple((d - dim_index_offset for d in variable_batch_dims)...)
end

# A direct method's result can differ from `image_dims` by the coil axis (`_coil_output`):
# combining a maps-less acquisition removes it, leaving the channels of an acquisition with maps
# uncombined adds it. `var_size` is already in the result's layout, so the batch dimensions behind
# the coil axis move to match.
function _result_layout_batch_dims(method, acq_data, variable_batch_dims)
    if _combines_coils(method, acq_data)
        c = _direct_image_coil_dim(acq_data)
        return tuple((d > c ? d - 1 : d for d in variable_batch_dims)...)
    elseif _restores_coils(method, acq_data)
        c = _direct_image_coil_dim(acq_data)
        return tuple((d >= c ? d + 1 : d for d in variable_batch_dims)...)
    end
    return variable_batch_dims
end

function map_dims_to_strs(sizes, batch_dims)
    return map(d -> d[1] ∈ batch_dims ? "_$(d[2])_" : string(d[2]), enumerate(sizes))
end

function Base.show(io::IO, plan::TaskSplittingPlan)
    print(io, "TaskSplittingPlan{")
    img_size_strs = map_dims_to_strs(plan.variable_size, plan.variable_batch_dims)
    print(io, "variable_size=(", join(img_size_strs, ", "), "), ")
    ksp_size_strs = map_dims_to_strs(plan.kspace_size, plan.kspace_batch_dims)
    return print(io, "kspace_size=(", join(ksp_size_strs, ", "), ")}")
end

function Base.length(plan::TaskSplittingPlan)
    return prod(plan.variable_size[collect(plan.variable_batch_dims)])
end

function maybe_print_task_splitting_info(plan, config)
    batch_dims = plan.variable_batch_dims
    batch_size = plan.variable_size[collect(batch_dims)]
    msg_part = if length(batch_dims) == 1
        "dimension $(batch_dims[1]) with size $(batch_size[1])"
    else
        "dimensions $batch_dims with sizes $batch_size"
    end
    return log_message(config.verbosity, "Splitting task over $msg_part")
end

function get_slice_id(plan, idx, slice_idx_widths)
    id_parts = []
    counter = 1
    for d in eachindex(plan.variable_size)
        if d in plan.variable_batch_dims
            idx_str = @sprintf("%*s", slice_idx_widths[counter], string(idx[counter]))
            push!(id_parts, idx_str)
            counter += 1
        else
            push!(id_parts, ":")
        end
    end
    return "[" * join(id_parts, ", ") * "]"
end
