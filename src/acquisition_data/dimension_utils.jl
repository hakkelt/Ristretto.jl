_get_sample_dims_count(acq_info::CartesianAcquisitionInfo) =
    isnothing(acq_info.subsampling) ? (acq_info.is3D ? 3 : 2) :
    _get_subsampled_dims_count(acq_info.subsampling)
_get_sample_dims_count(acq_info::NonCartesianAcquisitionInfo) =
    ndims(acq_info.trajectory) - 1 - _frame_dims(acq_info)

function get_image_size(info::AcquisitionInfo)
    @argcheck !isnothing(info.kspace_data) "kspace_data must be provided to infer output dimensions"
    transform_dims_count = _get_sample_dims_count(info)
    batch_dims_start = isnothing(info.sensitivity_maps) ? transform_dims_count + 1 : transform_dims_count + 2
    batch_dims = _ksp_trailing_size(info.kspace_data, batch_dims_start)
    return (info.image_size..., batch_dims...)
end

# Index of the dimension `dim`, a name or an index, in an image with the dimensions `image_dims` (names,
# or `1:ndims`). `what` names the argument in the error messages.
function _resolve_dim(dim, image_dims, what)
    if dim isa Symbol
        @argcheck first(image_dims) isa Symbol "$what must be given as an index for an unnamed image, got :$dim"
        i = findfirst(==(dim), image_dims)
        @argcheck i !== nothing "$what :$dim is not a dimension of the image $(Tuple(image_dims))"
        return i
    end
    @argcheck 1 <= dim <= length(image_dims) "$what = $dim is out of bounds for an image with $(length(image_dims)) dimensions"
    return Int(dim)
end

# Index of the time dimension; `nothing` stands for the one named `:time`.
function get_time_dim(time_dim, image_dims, what = "time_dim")
    @argcheck time_dim !== nothing || first(image_dims) isa Symbol "$what must be given for an image without dimension names"
    return _resolve_dim(something(time_dim, :time), image_dims, what)
end

# `dim` in an image without the dimensions `dropped`: an index moves down by the dropped ones before
# it and becomes `nothing` when it is dropped itself, a name stays.
_shift_dim(dim, dropped) = dim
_shift_dim(dim::Integer, dropped) = dim in dropped ? nothing : dim - count(<(dim), dropped)

function get_fourier_kspace_dims(acq_info::AcquisitionInfo)
    @argcheck !isnothing(acq_info.kspace_data) "kspace_data must be provided in AcquisitionInfo to determine Fourier transformed dimensions"
    transform_dims_count = _get_sample_dims_count(acq_info)
    if _has_dimnames(acq_info.kspace_data)
        return dimnames(acq_info.kspace_data)[1:transform_dims_count]
    else
        return 1:transform_dims_count
    end
end

function get_fourier_image_dims(acq_info::AcquisitionInfo)
    @argcheck !isnothing(acq_info.kspace_data) "kspace_data must be provided in AcquisitionInfo to determine Fourier transformed dimensions"
    if _has_dimnames(acq_info.kspace_data)
        return acq_info.is3D ? (:x, :y, :z) : (:x, :y)
    else
        return 1:(acq_info.is3D ? 3 : 2)
    end
end

function get_nonfourier_image_dims(acq_info::AcquisitionInfo)
    @argcheck !isnothing(acq_info.kspace_data) "kspace_data must be provided in AcquisitionInfo to determine non Fourier transformed dimensions"
    image_dims = get_image_dims(acq_info)
    fourier_image_dims = get_fourier_image_dims(acq_info)
    skipped_dims_count = length(fourier_image_dims)
    return image_dims[(skipped_dims_count + 1):end]
end

function get_nonfourier_kspace_dims(acq_info::AcquisitionInfo)
    @argcheck !isnothing(acq_info.kspace_data) "kspace_data must be provided in AcquisitionInfo to determine non Fourier transformed dimensions"
    ksp = acq_info.kspace_data
    skipped_dims_count = _get_sample_dims_count(acq_info)
    if !isnothing(acq_info.sensitivity_maps)
        skipped_dims_count += 1
    end
    if _has_dimnames(ksp)
        return dimnames(ksp)[(skipped_dims_count + 1):end]
    else
        batch_dim_count = ndims(ksp) - skipped_dims_count
        @argcheck batch_dim_count >= 0 "kspace_data has $(ndims(ksp)) dimensions, fewer than the $skipped_dims_count the sampling and coil dimensions need"
        return (skipped_dims_count + 1):(skipped_dims_count + batch_dim_count)
    end
end

function get_image_dims(acq_data::AcquisitionInfo)
    @argcheck !isnothing(acq_data.kspace_data) "kspace_data must be provided in AcquisitionInfo to determine output dimensions"
    ksp = acq_data.kspace_data
    spacial_dims = get_fourier_image_dims(acq_data)
    nonspacial_dims = get_nonfourier_kspace_dims(acq_data)
    if _has_dimnames(ksp)
        return (spacial_dims..., nonspacial_dims...)
    else
        return 1:(length(spacial_dims) + length(nonspacial_dims))
    end
end
