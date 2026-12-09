"""
    _copy_with_overrides(config::CartesianAcquisitionInfo; kwargs...)

Type-stable copy helper for `CartesianAcquisitionInfo`: overrides fields with `kwargs`
and constructs a new `CartesianAcquisitionInfo`.
"""
function _copy_with_overrides(config::CartesianAcquisitionInfo; kwargs...)
    kw = kwargs
    _check_copy_keywords(config, kw)
    kspace_data = get(kw, :kspace_data, config.kspace_data)
    is3D = get(kw, :is3D, config.is3D)
    image_size = get(kw, :image_size, config.image_size)
    sensitivity_maps = get(kw, :sensitivity_maps, config.sensitivity_maps)
    subsampling = get(kw, :subsampling, config.subsampling)
    header = _copied_header(config, kw, image_size)
    extra_profiles = get(kw, :extra_profiles, config.extra_profiles)
    return CartesianAcquisitionInfo(
        kspace_data;
        is3D,
        image_size,
        sensitivity_maps,
        subsampling,
        header,
        extra_profiles,
    )
end

"""
    _copy_with_overrides(config::NonCartesianAcquisitionInfo; kwargs...)

Type-stable copy helper for `NonCartesianAcquisitionInfo`: overrides non-derived fields with `kwargs`
and constructs a new `NonCartesianAcquisitionInfo`. `is3D` is derived from the trajectory, so an
`is3D` override must agree with it.
"""
function _copy_with_overrides(config::NonCartesianAcquisitionInfo; kwargs...)
    kw = kwargs
    _check_copy_keywords(config, kw)
    kspace_data = get(kw, :kspace_data, config.kspace_data)
    trajectory = get(kw, :trajectory, config.trajectory)
    dcf = get(kw, :dcf, config.dcf)
    sensitivity_maps = get(kw, :sensitivity_maps, config.sensitivity_maps)
    image_size = get(kw, :image_size, config.image_size)
    header = _copied_header(config, kw, image_size)
    # The frame-axis count describes the trajectory: a copy with the same trajectory keeps it, and
    # one with a new trajectory reads it from the new arrays unless it is passed.
    frame_dims = get(kw, :frame_dims, haskey(kw, :trajectory) ? nothing : config.frame_dims)
    extra_profiles = get(kw, :extra_profiles, config.extra_profiles)
    _check_is3D_matches_trajectory(get(kw, :is3D, nothing), trajectory)
    return NonCartesianAcquisitionInfo(
        kspace_data;
        trajectory,
        dcf,
        sensitivity_maps,
        image_size,
        header,
        frame_dims,
        extra_profiles,
    )
end

# A copy overrides fields by name; any other keyword is refused rather than dropped.
function _check_copy_keywords(config::AcquisitionInfo, kw)
    allowed = fieldnames(typeof(config))
    for k in keys(kw)
        k in allowed || throw(ArgumentError("unknown keyword `$k` for a copy of $(nameof(typeof(config))); the fields are $(join(allowed, ", "))"))
    end
    return nothing
end

# The header of a copy: the one passed, else the original's, shared, while the image size stays.
# A copy on another grid gets its own header whose spacing and voxel size are rescaled so the
# field of view stays the same (a 2D image's slice spacing, a third entry, is kept).
function _copied_header(config::AcquisitionInfo, kw, image_size)
    haskey(kw, :header) && return kw[:header]
    old, new = config.image_size, _to_image_size(image_size)
    (isnothing(old) || isnothing(new) || new == old) && return config.header
    h = copy(config.header)
    length(new) == length(old) || return h
    rescale(v) = isnothing(v) ? v : ntuple(i -> i <= length(old) ? v[i] * old[i] / new[i] : v[i], length(v))
    h.spacing = rescale(h.spacing)
    h.voxel_size = rescale(h.voxel_size)
    return h
end

CartesianAcquisitionInfo(config::CartesianAcquisitionInfo; kwargs...) =
    _copy_with_overrides(config; kwargs...)

NonCartesianAcquisitionInfo(config::NonCartesianAcquisitionInfo; kwargs...) =
    _copy_with_overrides(config; kwargs...)

AcquisitionInfo(config::CartesianAcquisitionInfo; kwargs...) =
    _copy_with_overrides(config; kwargs...)

AcquisitionInfo(config::NonCartesianAcquisitionInfo; kwargs...) =
    _copy_with_overrides(config; kwargs...)
