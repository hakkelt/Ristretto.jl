"""
    AcquisitionInfo

Abstract supertype of the acquisition descriptions a reconstruction takes:
[`CartesianAcquisitionInfo`](@ref) (samples on the Cartesian grid, selected by a subsampling
pattern) and [`NonCartesianAcquisitionInfo`](@ref) (samples at trajectory coordinates). Calling
`AcquisitionInfo(...)` builds the one that fits its arguments.
"""
abstract type AcquisitionInfo end

"""
    AcquisitionInfo(
        kspace_data = nothing;
        trajectory = nothing,
        is3D::Union{Bool, Nothing} = nothing,
        sensitivity_maps = nothing,
        image_size = nothing,
        subsampling = nothing,
        dcf = nothing,
        header = nothing,
        frame_dims::Union{Nothing, Integer} = nothing,
        extra_profiles = nothing,
    )
    AcquisitionInfo(acq::AcquisitionInfo; kwargs...)

Build a [`CartesianAcquisitionInfo`](@ref) when `trajectory` is `nothing`, and a
[`NonCartesianAcquisitionInfo`](@ref) otherwise. The second form copies `acq`, replacing the
fields named in `kwargs`; an unknown keyword throws an `ArgumentError`.

`subsampling` is Cartesian only, and `dcf` and `frame_dims` are non-Cartesian only; passing them
to the other kind throws an `ArgumentError`. A non-Cartesian acquisition requires `image_size`,
and its `is3D` comes from the trajectory: when given, it must agree. See the two constructors for
the accepted layouts.

# Conventions

- The image is centered in the field of view: its origin is voxel `N ÷ 2 + 1` of a spatial axis of
  `N` voxels. Cartesian k-space has its DC at index `N ÷ 2 + 1`, where `fftshift` puts it;
  k-space stored in FFT order must be `fftshift`ed along its spatial axes first. Sensitivity
  maps, initial guesses and prior images are centered images too.
- `kspace_data` is an `AbstractArray` (plain or `NamedDimsArray`), or a
  [`PartitionedArray`](@ref) when the frames hold different numbers of samples.
- `header` is a [`Header`](@ref), stored as given and not copied, or keywords for one as a
  `NamedTuple` or another dictionary; an empty header is created when none is given. Read it with
  [`header`](@ref), tag it with [`settag!`](@ref). Copies share the header unless a new one is
  passed; a copy with a different `image_size` gets its own header, its spacing rescaled so the
  field of view stays the same.
- `extra_profiles` holds data carried next to the k-space that the reconstruction does not
  encode (noise and calibration scans), as [`ProfileGroup`](@ref)s; read them with
  [`extra_profiles`](@ref). Copies share the vector unless a new one is passed.
- The k-space, the sensitivity maps and `dcf` may be device (GPU) arrays, all of them or none;
  `Adapt.adapt(CuArray, acq)` moves an acquisition. The subsampling pattern and the trajectory
  stay host arrays.
- Every array must be indexed from 1; arrays with offset axes (such as an `OffsetArray`) are
  refused.

# Examples

```julia
using Random: Xoshiro
nx, ny, ncoil = 64, 64, 4
smaps = coil_sensitivities((nx, ny), ncoil)            # 64×64×4 ComplexF32
pattern = create_sampling_pattern(
    VariableDensitySampling(GaussianDistribution(), 3), (nx, ny); rng = Xoshiro(1))  # (:, ky_mask)
nky = count(pattern[2])

# Cartesian, unnamed: the acquired samples first, then the coils
ksp = rand(ComplexF32, nx, nky, ncoil)
acq = AcquisitionInfo(ksp; subsampling = pattern, sensitivity_maps = smaps, image_size = (nx, ny))

# Cartesian, named: `(:, mask)` keeps the axes `:kx` and `:ky`; named k-space needs named maps
ksp_named = NamedDimsArray{(:kx, :ky, :coil)}(ksp)
smaps_named = NamedDimsArray{(:x, :y, :coil)}(smaps)
acq = AcquisitionInfo(ksp_named; subsampling = pattern, sensitivity_maps = smaps_named, image_size = (nx, ny))

# Non-Cartesian: a radial trajectory, k-space laid out like its sample axes
traj = radial_trajectory(128, 32)                      # (:coord, :sample, :spoke), Float32
ksp_radial = NamedDimsArray{(:sample, :spoke, :coil)}(rand(ComplexF32, 128, 32, ncoil))
acq = AcquisitionInfo(ksp_radial; trajectory = traj, sensitivity_maps = smaps_named, image_size = (nx, ny))
```
"""
function AcquisitionInfo(
        kspace_data = nothing;
        trajectory = nothing,
        is3D::Union{Bool, Nothing} = nothing,
        sensitivity_maps = nothing,
        image_size = nothing,
        subsampling = nothing,
        dcf = nothing,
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
            header,
            extra_profiles,
        )
    end
    @argcheck isnothing(subsampling) "subsampling cannot be used with trajectory-based acquisitions"
    _check_is3D_matches_trajectory(is3D, trajectory)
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

header(info::AcquisitionInfo) = info.header

function _check_is3D_matches_trajectory(is3D, trajectory)
    return @argcheck isnothing(is3D) || is3D == (size(trajectory, 1) == 3) "is3D = $is3D contradicts the trajectory, which has $(size(trajectory, 1)) coordinates per sample"
end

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
