const _PROFILE_COUNTERS = (:ky, :kz, :slice, :contrast, :phase, :repetition, :set, :average, :segment)
const _PROFILE_KINDS = (
    :noise, :calibration, :phase_correction, :navigator, :dummy_scan, :rt_feedback, :hp_feedback,
    :phase_stabilization, :phase_stabilization_reference,
)

"""
    ProfileGroup(kind::Symbol, samples; counters = (;), flags = nothing, center_sample = nothing,
                 sample_time_us = nothing, trajectory = nothing)

Profiles an acquisition carries next to its image k-space that the reconstruction does not encode
but preprocessing reads, such as a noise scan or a parallel-imaging calibration block, all of one
`kind` and one shape. Attach them with the `extra_profiles` keyword of [`AcquisitionInfo`](@ref)
and read them with [`extra_profiles`](@ref).

- `samples`: a complex array `(sample, coil, profile)`, with the coil count of the acquisition's
  k-space.
- `counters`: a `NamedTuple` of integer vectors, one entry per profile, with any of the keys `ky`,
  `kz`, `slice`, `contrast`, `phase`, `repetition`, `set`, `average` and `segment`; missing
  ones are zero. `ky` and `kz` are offsets from the k-space center (`0` is the line through DC);
  the others are the ISMRMRD counters of the same name.
- `flags`: the ISMRMRD flags of each profile as `UInt64` bit fields; zero when not given.
- `center_sample`: the 0-based readout index of the k-space center, the same for every profile,
  or `nothing` when unknown.
- `sample_time_us`: the readout dwell time in µs, or `nothing` when unknown.
- `trajectory`: a host array `(coord, sample, profile)` for non-Cartesian profiles, `nothing`
  otherwise.

[`AcquisitionInfo(raw)`](@ref AcquisitionInfo) uses the kinds `:noise`, `:calibration`,
`:phase_correction`, `:navigator`, `:dummy_scan`, `:rt_feedback`, `:hp_feedback`,
`:phase_stabilization` and `:phase_stabilization_reference`; any other symbol may name data of
another kind. Inconsistent sizes throw an `ArgumentError`.

`prewhiten`, `compress_coils` and `Adapt.adapt` apply their coil transform to the groups too. A
copy made with `AcquisitionInfo(acq; ...)` shares the vector of groups unless `extra_profiles` is
passed, so attach or remove groups that way rather than by mutating the vector.

# Examples

```julia
noise = ProfileGroup(:noise, randn(ComplexF32, 64, 4, 10))   # 10 noise readouts, 4 coils
ksp = rand(ComplexF32, 64, 64, 4)
acq = AcquisitionInfo(ksp; image_size = (64, 64), extra_profiles = [noise])
extra_profiles(acq, :noise)
```
"""
struct ProfileGroup{S <: AbstractArray{<:Complex, 3}, T <: Union{Nothing, AbstractArray{<:Real, 3}}}
    kind::Symbol
    samples::S
    counters::NamedTuple{_PROFILE_COUNTERS, NTuple{9, Vector{Int}}}
    flags::Vector{UInt64}
    center_sample::Union{Nothing, Int}
    sample_time_us::Union{Nothing, Float64}
    trajectory::T

    function ProfileGroup(
            kind::Symbol, samples::AbstractArray{<:Complex, 3}; counters = (;), flags = nothing,
            center_sample = nothing, sample_time_us = nothing, trajectory = nothing,
        )
        _check_one_based("the samples of a profile group", samples)
        _check_one_based("the trajectory of a profile group", trajectory)
        nsample, _, nprofile = size(samples)
        unknown = setdiff(keys(counters), _PROFILE_COUNTERS)
        @argcheck isempty(unknown) "unknown profile counters $(Tuple(unknown)); the counters are $(_PROFILE_COUNTERS)"
        full = map(_PROFILE_COUNTERS) do name
            c = haskey(counters, name) ? Vector{Int}(counters[name]) : zeros(Int, nprofile)
            @argcheck length(c) == nprofile "counter $name has $(length(c)) entries for $nprofile profiles"
            c
        end
        flags = isnothing(flags) ? zeros(UInt64, nprofile) : Vector{UInt64}(flags)
        @argcheck length(flags) == nprofile "flags has $(length(flags)) entries for $nprofile profiles"
        if !isnothing(center_sample)
            @argcheck 0 <= center_sample < nsample "center_sample $center_sample is not a sample of the $nsample-sample readout (0-based)"
        end
        isnothing(sample_time_us) || @argcheck sample_time_us > 0 "sample_time_us must be positive, got $sample_time_us"
        if !isnothing(trajectory)
            @argcheck size(trajectory, 1) in (2, 3) && size(trajectory)[2:3] == (nsample, nprofile) "trajectory of size $(size(trajectory)) does not match the samples: it must be (2 or 3, $nsample, $nprofile)"
            @argcheck !_is_device(trajectory) "the trajectory of a profile group must be a host array"
        end
        return new{typeof(samples), typeof(trajectory)}(
            kind, samples, NamedTuple{_PROFILE_COUNTERS}(full), flags,
            isnothing(center_sample) ? nothing : Int(center_sample),
            isnothing(sample_time_us) ? nothing : Float64(sample_time_us), trajectory,
        )
    end
end

# The same group with other samples (the coil-transformed ones).
_with_samples(g::ProfileGroup, samples) = ProfileGroup(
    g.kind, samples; g.counters, g.flags, g.center_sample, g.sample_time_us, g.trajectory
)

_ncoils(g::ProfileGroup) = size(g.samples, 2)

function Base.show(io::IO, g::ProfileGroup)
    return print(io, "ProfileGroup(:", g.kind, ", ", join(size(g.samples), "×"), ")")
end

"""
    extra_profiles(acq::AcquisitionInfo)
    extra_profiles(acq::AcquisitionInfo, kind::Symbol)

The [`ProfileGroup`](@ref)s an acquisition carries next to its k-space, all of them or those of
one `kind` (an empty vector when there are none).
"""
extra_profiles(acq::AcquisitionInfo) = acq.extra_profiles
extra_profiles(acq::AcquisitionInfo, kind::Symbol) = filter(g -> g.kind === kind, acq.extra_profiles)

# The groups given to a constructor, as a `Vector{ProfileGroup}`.
_to_extra_profiles(::Nothing) = ProfileGroup[]
_to_extra_profiles(v::Vector{ProfileGroup}) = v
_to_extra_profiles(g::ProfileGroup) = ProfileGroup[g]
function _to_extra_profiles(v)
    @argcheck all(g -> g isa ProfileGroup, v) "extra_profiles must be ProfileGroups"
    return ProfileGroup[g for g in v]
end

# Every group must hold as many coils as the k-space, and live in the same memory.
function _check_extra_profiles(groups, ksp, ncoil)
    for (i, g) in pairs(groups)
        isnothing(ncoil) || _ncoils(g) == ncoil || throw(
            ArgumentError("extra profile group $i ($(g.kind)) has $(_ncoils(g)) coils, the k-space $ncoil")
        )
        _check_same_storage(ksp, g.samples, "extra profile group $i ($(g.kind))")
    end
    return nothing
end

# The coil count of k-space whose coil axis would be dimension `position`: the `:coil` axis of
# named data (none means one coil), else that dimension when `has_axis`, else one.
function _kspace_coil_count(ksp, position::Int, has_axis::Bool)
    isnothing(ksp) && return nothing
    ksp isa PartitionedArray && return nothing
    if ksp isa NamedDimsArray
        return :coil in dimnames(ksp) ? size(ksp, :coil) : 1
    end
    return has_axis ? size(ksp, position) : 1
end

_extra_profiles_meta(groups) = isempty(groups) ? String[] :
    ["extra_profiles=[" * join(("$(g.kind): $(join(size(g.samples), "×"))" for g in groups), ", ") * "]"]
