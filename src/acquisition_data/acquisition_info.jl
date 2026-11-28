"""
Abstract type for MRI acquisition information.

Subtypes:
- `CartesianAcquisitionInfo`: Cartesian (regular grid) acquisitions
- `NonCartesianAcquisitionInfo`: Non-Cartesian (trajectory-based) acquisitions
"""
abstract type AcquisitionInfo end

"""
    AcquisitionInfo(
            kspace_data=nothing;
            trajectory=nothing,
            is3D::Union{Bool,Nothing}=nothing,
            sensitivity_maps=nothing,
            image_size=nothing,
            subsampling=nothing,
            dcf=nothing,
            shifted_kspace_dims::Union{Tuple,Integer,Symbol}=(),
            shifted_image_dims::Union{Tuple,Integer,Symbol}=(),
            header=nothing,
            frame_dims=nothing,
            extra_profiles=ProfileGroup[],
    )

Smart constructor that dispatches to either `CartesianAcquisitionInfo` or
`NonCartesianAcquisitionInfo`.

- If `trajectory` is `nothing`, constructs `CartesianAcquisitionInfo`
- If `trajectory` is provided, constructs `NonCartesianAcquisitionInfo`

The image is centered in the field of view, its origin at voxel `N ÷ 2 + 1` along each spatial axis
of `N` voxels, and Cartesian k-space has its DC at the center of each axis, index `N ÷ 2 + 1` (where `fftshift`
puts it). `shifted_image_dims`
lists the spatial axes whose image is stored in FFT order instead (origin at voxel 1), and
`shifted_kspace_dims` the k-space axes whose DC is at index 1.

For non-Cartesian acquisitions, `dcf` may be provided as an optional density
compensation array; `subsampling` and `shifted_kspace_dims` are not allowed,
and `is3D`, when given, must agree with the number of trajectory coordinates. Leaving `dcf` at `nothing` keeps
the encoding operator's adjoint the true adjoint; see [`NonCartesianAcquisitionInfo`](@ref).
`frame_dims` is the number of trailing trajectory axes that are per-frame axes, for a layout that
does not say so by itself (also there).

`extra_profiles` holds data carried next to the k-space that the reconstruction does not encode,
such as noise and calibration scans, as a vector of [`ProfileGroup`](@ref)s; read them with
[`extra_profiles`](@ref). Copies share the vector unless a new one is passed.

`header` holds the acquisition's metadata (geometry, sequence parameters, anything else): a
[`Header`](@ref), stored as given and not copied, or keywords for one as a `NamedTuple` or another
dictionary. An empty header is created when none is given. Read it with [`header`](@ref) and
attach tags with [`settag!`](@ref). Copies made with `AcquisitionInfo(acq; ...)` and by
preprocessing share the header unless a new one is passed. A copy with a different `image_size`
gets a header of its own, with the spacing rescaled so that the field of view stays the same.

`kspace_data` is normally an `AbstractArray` (plain or `NamedDimsArray`). For a Cartesian
acquisition whose frames select *different numbers of samples* it is a [`PartitionedArray`](@ref)
instead, one array per frame — a dense array cannot hold a ragged sample axis.

The k-space, the sensitivity maps and `dcf` may be device (GPU) arrays, all of them or none:
`Adapt.adapt(CuArray, acq)` moves an acquisition, and a reconstruction then runs on the device.
The subsampling pattern and the trajectory stay host arrays. See "GPU Reconstruction" in the manual.

Every array must be indexed from 1; arrays with offset axes (such as an `OffsetArray`) are refused.
"""
function AcquisitionInfo(
        kspace_data = nothing;
        trajectory = nothing,
        is3D::Union{Bool, Nothing} = nothing,
        sensitivity_maps = nothing,
        image_size = nothing,
        subsampling = nothing,
        dcf = nothing,
        shifted_kspace_dims::Union{Tuple, Integer, Symbol} = (),
        shifted_image_dims::Union{Tuple, Integer, Symbol} = (),
        header = nothing,
        frame_dims::Union{Nothing, Integer} = nothing,
        extra_profiles = nothing,
    )
    if isnothing(trajectory)
        @argcheck isnothing(dcf) "dcf can only be used with trajectory-based acquisitions"
        @argcheck isnothing(frame_dims) "frame_dims can only be used with trajectory-based acquisitions"
        return CartesianAcquisitionInfo(
            kspace_data;
            is3D,
            sensitivity_maps,
            image_size,
            subsampling,
            shifted_kspace_dims,
            shifted_image_dims,
            header,
            extra_profiles,
        )
    end
    @argcheck isnothing(subsampling) "subsampling cannot be used with trajectory-based acquisitions"
    @argcheck isnothing(is3D) || is3D == (size(trajectory, 1) == 3) "is3D = $is3D contradicts the trajectory, which has $(size(trajectory, 1)) coordinates per sample"
    return NonCartesianAcquisitionInfo(
        kspace_data;
        trajectory,
        dcf,
        sensitivity_maps,
        image_size,
        shifted_kspace_dims,
        shifted_image_dims,
        header,
        frame_dims,
        extra_profiles,
    )
end

header(info::AcquisitionInfo) = info.header

# The k-space and the arrays reconstructed against it must all be in host memory or all in device
# memory: every operator built from them runs where the k-space lives.
function _check_same_storage(ksp, x, what::AbstractString)
    (isnothing(ksp) || isnothing(x) || x isa Symbol) && return nothing
    _is_device(ksp) == _is_device(x) && return nothing
    throw(
        ArgumentError(
            "k-space ($(nameof(_array_type_of(ksp)))) and $what ($(nameof(_array_type_of(x)))) must both " *
                "be in host memory or both in device memory; move them together with `Adapt.adapt`."
        )
    )
end

# Every array of an acquisition is indexed from 1: the encoding operators, the FFT plans and the
# task splitting all index that way, so offset axes are refused where the data enters.
_check_one_based(name, x) = nothing
_check_one_based(name, x::Tuple) = foreach(v -> _check_one_based(name, v), x)
_check_one_based(name, x::PartitionedArray) = foreach(v -> _check_one_based(name, v), parts(x))
function _check_one_based(name, x::AbstractArray)
    @argcheck !Base.has_offset_axes(x) "$name must be indexed from 1, got axes $(axes(x))"
    return nothing
end
