"""
    NonCartesianAcquisitionInfo(
            kspace_data;
            trajectory,
            dcf=nothing,
            sensitivity_maps=nothing,
            image_size,
            header=nothing,
            frame_dims=nothing,
            extra_profiles=ProfileGroup[],
    )

Container for non-Cartesian MRI acquisition settings. The trajectory coordinates place the
k-space center, so the Cartesian `shifted_kspace_dims` keyword is rejected here. The image is
centered in the field of view (its origin at voxel `N ÷ 2 + 1`), as for Cartesian data, except along
the spatial axes listed in `shifted_image_dims` (`:x`, `:y`, `:z` or `1:3`), which are stored in
FFT order with the origin at voxel 1.

`header` is the metadata: a [`Header`](@ref), stored as given, or keywords for one as a
`NamedTuple` or another dictionary. An empty header is created when none is given.

`extra_profiles` holds the [`ProfileGroup`](@ref)s carried next to the k-space (noise and
calibration scans, say), each with the coil count of the k-space; see [`extra_profiles`](@ref).

The trajectory stores coordinate axes in its first dimension. Its remaining
dimensions must match the non-coil k-space sample layout.

# Per-frame trajectories

A trajectory may also carry trailing *frame* axes, one trajectory per frame: a golden-angle
radial series whose spokes rotate from frame to frame is `(:coord, :sample, :spoke, :time)` for
k-space `(:sample, :spoke, :coil, :time)`. A trajectory axis after the sample axes is a frame axis
when it matches the trailing k-space axes — by name for a `NamedDimsArray`, by size otherwise —
and each frame is then encoded with its own NFFT (see [`get_fourier_operator`](@ref)). A
trajectory without frame axes is shared by every batch element, as before.

When both readings fit, the trajectory is read as shared, over more sample axes. That happens for
plain arrays whose trailing size also matches the axis right after the samples (a coil count equal
to the frame count), and for single-coil k-space without a coil axis, whose names then equal the
trajectory's (`(:sample, :spoke, :time)` for `(:coord, :sample, :spoke, :time)`). `frame_dims`
states the number of trailing frame axes instead (`frame_dims = 1` there). The count is stored
with the acquisition: copies, preprocessing and the per-task acquisitions of task splitting keep
it rather than reading the layout again.

# Frames with different numbers of samples

When the frames of a dynamic series hold different numbers of samples (5 spokes in one frame, 7 in
the next), `kspace_data`, `trajectory` and `dcf` are each a [`PartitionedArray`](@ref) with one
part per frame, ragged along the same sample axis: k-space parts `(:sample, :spoke, :coil)` with
dimnames `(:sample, :spoke, :coil, :time)`, trajectory parts `(:coord, :sample, :spoke)` with
dimnames `(:coord, :sample, :spoke, :time)`, dcf parts `(:sample, :spoke)`. The partition axis is
the one frame axis (`frame_dims` is 1); each frame is encoded with its own NFFT, and the encoding
operator's codomain is an `ArrayPartition`, one block per frame. Density compensation, sensitivity
estimation, simulation and reconstruction work on this layout; prewhitening, coil compression,
gradient delay estimation and the default Chambolle-Pock preconditioning of a joint solve throw.

`dcf` is forwarded to `NFFTOp` unchanged and follows its contract: `nothing` (the default)
applies **no** density compensation, so the encoding operator's adjoint is the true adjoint; an
array matching the trajectory sample dimensions (and its frame dimensions, for a per-frame
trajectory) makes that adjoint a density-compensated approximate inverse — the gridding
reconstruction — instead. Compute one with [`density_compensation`](@ref), which returns a copy of
the acquisition carrying it.
"""
struct NonCartesianAcquisitionInfo{K, T, D, S, I, SD, ID} <: AcquisitionInfo
    kspace_data::K
    trajectory::T
    dcf::D
    sensitivity_maps::S
    image_size::I
    shifted_kspace_dims::SD
    shifted_image_dims::ID
    is3D::Bool
    header::Header
    frame_dims::Union{Nothing, Int}
    extra_profiles::Vector{ProfileGroup}

    function NonCartesianAcquisitionInfo(ksp, traj, dcf, smaps, img_size, sK, sI, hdr = nothing, frame_dims = nothing, extra = nothing)
        @argcheck !isnothing(traj) "trajectory must be provided"
        _check_one_based("kspace_data", ksp)
        _check_one_based("trajectory", traj)
        _check_one_based("dcf", dcf)
        _check_one_based("sensitivity_maps", smaps)
        nd = ndims(traj)
        @argcheck nd > 1 "trajectory must have at least 2 dimensions"
        coord_dim = size(traj, 1)
        @argcheck coord_dim == 2 || coord_dim == 3 "the first dimension of trajectory must be 2 or 3"
        is3D = coord_dim == 3

        if _has_dimnames(traj)
            first_name = dimnames(traj)[1]
            @argcheck first_name == :dim || first_name == :coord "trajectory first dimension must be :dim or :coord"
        end

        @argcheck !isnothing(img_size) "image_size must be provided"
        img_size = _to_image_size(img_size)
        @argcheck sK == () "shifted_kspace_dims applies to Cartesian acquisitions only; the trajectory coordinates place the k-space center of a non-Cartesian acquisition"
        sI isa Union{Integer, Symbol} && (sI = (sI,))
        _resolve_image_axes(sI, is3D)
        @argcheck length(img_size) == (is3D ? 3 : 2) "image_size length must match trajectory dimensionality"

        if traj isa PartitionedArray || ksp isa PartitionedArray
            frame_dims = _check_partitioned_layout(ksp, traj, dcf, smaps, frame_dims)
        elseif !isnothing(ksp)
            if ksp isa NamedDimsArray
                @argcheck traj isa NamedDimsArray "trajectory must be a NamedDimsArray when k-space data is a NamedDimsArray"
            end
            frame_dims = isnothing(frame_dims) ? _trajectory_frame_dims_count(traj, ksp) : _check_frame_dims(frame_dims, traj, ksp)
            fourier_dims = ndims(traj) - 1 - frame_dims
            # Compared axis by axis: `fourier_dims` is only known at run time, and `==` on tuples of
            # unknown length infers as `Union{Missing, Bool}`, a runtime dispatch.
            @argcheck ndims(ksp) >= fourier_dims && all(i -> size(ksp, i) == size(traj, i + 1), 1:fourier_dims) "k-space data dimensions must match trajectory sample dimensions"
            if ksp isa NamedDimsArray
                @argcheck all(i -> dimnames(ksp, i) === dimnames(traj, i + 1), 1:fourier_dims) "k-space data dimension names must match trajectory sample dimension names"
                @argcheck :coil ∉ dimnames(traj) "a trajectory frame axis cannot be the :coil axis"
                if !isnothing(smaps)
                    @argcheck :coil ∈ dimnames(ksp) "k-space must have :coil dimension when sensitivity maps are provided"
                end
            end
        end

        if !isnothing(dcf) && !(traj isa PartitionedArray)
            @argcheck size(dcf) == size(traj)[2:end] "dcf shape must match trajectory sample dimensions"
            @argcheck eltype(dcf) <: Real "dcf must be real-valued"
            @argcheck eltype(dcf) == eltype(traj) "dcf element type must match trajectory element type"
            if traj isa NamedDimsArray && dcf isa NamedDimsArray
                @argcheck dimnames(dcf) == dimnames(traj)[2:end] "dcf dimension names must match trajectory sample dimension names"
            end
        end

        if !isnothing(ksp)
            @argcheck eltype(ksp) == Complex{eltype(traj)} "k-space element type must match complex(eltype(trajectory))"
        end

        if !isnothing(smaps) && !isnothing(ksp)
            @argcheck eltype(ksp) == eltype(smaps) "k-space and sensitivity maps eltype mismatch"
            if is3D
                @argcheck ndims(smaps) == 4 "sensitivity maps must be 4D for 3D acquisition"
                @argcheck size(smaps)[1:3] == img_size "sensitivity maps spatial size must match image_size"
            elseif ndims(smaps) == 4
                @argcheck size(smaps)[1:2] == img_size "sensitivity maps spatial size must match image_size"
            else
                @argcheck ndims(smaps) == 3 "sensitivity maps must be 3D for 2D acquisition"
                @argcheck size(smaps)[1:2] == img_size "sensitivity maps spatial size must match image_size"
            end
        end

        _check_same_storage(ksp, smaps, "sensitivity maps")
        _check_same_storage(ksp, dcf, "dcf")
        extra = _to_extra_profiles(extra)
        if !isempty(extra) && !isnothing(ksp)
            position = ndims(traj) - something(frame_dims, 0)
            # Behind a dynamic call: the groups' array types are not known to inference, and the
            # constructor itself stays statically dispatched.
            Base.invokelatest(_check_extra_profiles, extra, ksp, _kspace_coil_count(ksp, position, ndims(ksp) >= position + something(frame_dims, 0)))
        end
        hdr = _to_header(hdr)
        _complete_geometry!(hdr, img_size)
        isnothing(frame_dims) || (frame_dims = Int(frame_dims))
        return new{typeof(ksp), typeof(traj), typeof(dcf), typeof(smaps), typeof(img_size), typeof(sK), typeof(sI)}(
            ksp, traj, dcf, smaps, img_size, sK, sI, is3D, hdr, frame_dims, extra
        )
    end
end

NonCartesianAcquisitionInfo(
    kspace_data;
    trajectory = nothing,
    dcf = nothing,
    sensitivity_maps = nothing,
    image_size = nothing,
    shifted_kspace_dims::Union{Tuple, Integer, Symbol} = (),
    shifted_image_dims::Union{Tuple, Integer, Symbol} = (),
    header = nothing,
    frame_dims::Union{Nothing, Integer} = nothing,
    extra_profiles = nothing,
) = NonCartesianAcquisitionInfo(kspace_data, trajectory, dcf, sensitivity_maps, image_size, shifted_kspace_dims, shifted_image_dims, header, frame_dims, extra_profiles)

NonCartesianAcquisitionInfo(;
    kspace_data = nothing,
    trajectory = nothing,
    dcf = nothing,
    sensitivity_maps = nothing,
    image_size = nothing,
    shifted_kspace_dims::Union{Tuple, Integer, Symbol} = (),
    shifted_image_dims::Union{Tuple, Integer, Symbol} = (),
    header = nothing,
    frame_dims::Union{Nothing, Integer} = nothing,
    extra_profiles = nothing,
) = NonCartesianAcquisitionInfo(kspace_data, trajectory, dcf, sensitivity_maps, image_size, shifted_kspace_dims, shifted_image_dims, header, frame_dims, extra_profiles)

"""
    _trajectory_frame_dims_count(trajectory, kspace) -> Int

How many trailing trajectory axes are *frame* axes, one trajectory per frame (see
[`NonCartesianAcquisitionInfo`](@ref)): `0` for a trajectory shared by every batch element, which
is also the answer when there is no k-space to compare against. Axes are compared by name when both
arrays are `NamedDimsArray`s and by size otherwise.
"""
function _trajectory_frame_dims_count(traj, ksp)
    isnothing(ksp) && return 0
    if traj isa NamedDimsArray && ksp isa NamedDimsArray
        return _frame_dims_count(dimnames(traj)[2:end], dimnames(ksp))
    end
    return _frame_dims_count(size(traj)[2:end], size(ksp))
end

# `s` describes the trajectory's non-coordinate axes and `k` the k-space's, as names or sizes. The
# shared reading — every trajectory axis is a sample axis — wins whenever it fits, so a trajectory
# that meant that before per-frame trajectories existed still means it. Otherwise the trajectory is
# `(samples..., frames...)` with the samples leading the k-space and the frames ending it; `0` when
# neither fits, leaving the constructor's shape check to report the mismatch.
function _frame_dims_count(s::Tuple, k::Tuple)
    n = length(s)
    (length(k) >= n && k[1:n] == s) && return 0
    for f in 1:(n - 1)
        nsample = n - f
        length(k) - f >= nsample || continue
        (k[1:nsample] == s[1:nsample] && k[(end - f + 1):end] == s[(nsample + 1):end]) && return f
    end
    return 0
end


# A frame-axis count given to the constructor: the trajectory's last `frame_dims` axes must be the
# k-space's last axes, by name for `NamedDimsArray`s and by size otherwise, and at least one
# trajectory axis must remain for the samples.
function _check_frame_dims(frame_dims::Integer, traj, ksp)
    n = ndims(traj) - 1
    @argcheck 0 <= frame_dims < n "frame_dims must be between 0 and $(n - 1) for a trajectory with $n non-coordinate axes, got $frame_dims"
    @argcheck ndims(ksp) >= frame_dims "frame_dims ($frame_dims) exceeds the number of k-space axes ($(ndims(ksp)))"
    if traj isa NamedDimsArray && ksp isa NamedDimsArray
        t, k = dimnames(traj)[(end - frame_dims + 1):end], dimnames(ksp)[(end - frame_dims + 1):end]
        @argcheck t == k "the last $frame_dims trajectory axes $t must be the last k-space axes, got $k"
    else
        t, k = size(traj)[(end - frame_dims + 1):end], size(ksp)[(end - frame_dims + 1):end]
        @argcheck t == k "the last $frame_dims trajectory axes (size $t) must match the last k-space axes (size $k)"
    end
    return Int(frame_dims)
end

# A partitioned acquisition holds k-space, trajectory and dcf one frame at a time, the frames
# differing in their number of samples along one sample axis (see [`PartitionedArray`](@ref)). The
# partition axis is the one frame axis: each part of the trajectory is that frame's own, shared by
# the coils and any other axis of the k-space part. Returns the frame-axis count, `1`.
function _check_partitioned_layout(ksp, traj, dcf, smaps, frame_dims)
    @argcheck traj isa PartitionedArray "partitioned k-space needs a partitioned trajectory, one part per frame"
    @argcheck isnothing(frame_dims) || frame_dims == 1 "a partitioned trajectory has one frame axis, its partition axis; got frame_dims = $frame_dims"
    nsample = ndims(traj) - 2
    @argcheck nsample >= 1 "each part of a partitioned trajectory must have a coordinate axis and at least one sample axis"
    @argcheck ragged_dim(traj) >= 2 "a partitioned trajectory must be ragged along a sample axis, not along its coordinate axis"
    if !isnothing(dcf)
        @argcheck dcf isa PartitionedArray "the dcf of a partitioned trajectory must be partitioned too, one part per frame"
        @argcheck nparts(dcf) == nparts(traj) "dcf has $(nparts(dcf)) parts, the trajectory $(nparts(traj))"
        @argcheck all(((d, t),) -> size(d) == size(t)[2:end], zip(parts(dcf), parts(traj))) "each dcf part must match the sample dimensions of its trajectory part"
        if _has_dimnames(traj) && _has_dimnames(dcf)
            @argcheck dimnames(dcf) == dimnames(traj)[2:end] "dcf dimension names $(dimnames(dcf)) must match the trajectory's $(dimnames(traj)[2:end])"
        end
    end
    isnothing(ksp) && return 1
    @argcheck ksp isa PartitionedArray "a partitioned trajectory needs partitioned k-space, one part per frame"
    @argcheck nparts(ksp) == nparts(traj) "k-space has $(nparts(ksp)) parts, the trajectory $(nparts(traj))"
    @argcheck ndims(ksp) > nsample "k-space parts have fewer axes than the trajectory's $nsample sample axes"
    @argcheck ragged_dim(ksp) + 1 == ragged_dim(traj) "k-space (ragged along dimension $(ragged_dim(ksp))) and trajectory (ragged along dimension $(ragged_dim(traj))) must be ragged along the same sample axis"
    for (t, (k, tr)) in enumerate(zip(parts(ksp), parts(traj)))
        @argcheck all(i -> size(k, i) == size(tr, i + 1), 1:nsample) "frame $t: k-space sample dimensions $(size(k)[1:nsample]) must match trajectory sample dimensions $(size(tr)[2:end])"
    end
    if _has_dimnames(ksp)
        @argcheck _has_dimnames(traj) "the trajectory must carry dimension names when the k-space does"
        kn, tn = dimnames(ksp), dimnames(traj)
        @argcheck kn[1:nsample] == tn[2:(nsample + 1)] "k-space data dimension names must match trajectory sample dimension names"
        @argcheck kn[end] === tn[end] "the partition axis is $(kn[end]) in the k-space and $(tn[end]) in the trajectory"
        @argcheck :coil ∉ tn "a trajectory frame axis cannot be the :coil axis"
        isnothing(smaps) || @argcheck :coil ∈ kn "k-space must have :coil dimension when sensitivity maps are provided"
    end
    return 1
end

# The number of the trajectory's trailing axes that are frame axes (`0` for a shared trajectory).
_frame_dims(acq::NonCartesianAcquisitionInfo) = something(acq.frame_dims, 0)

function _get_acq_info_meta(info::NonCartesianAcquisitionInfo)
    meta = String[]
    # A partitioned array's own `show` prints the ragged axis as its per-frame counts.
    describe(a) = a isa PartitionedArray ? string(a) : "Array{$(eltype(a))}<$(join(size(a), "×"))>"
    if !isnothing(info.kspace_data)
        push!(meta, "kspace_data=" * describe(info.kspace_data))
    end
    push!(meta, "trajectory=" * describe(info.trajectory))
    if !isnothing(info.dcf)
        push!(meta, "dcf=" * describe(info.dcf))
    end
    push!(meta, "encoding=" * (info.is3D ? "3D" : "2D"))
    push!(meta, "image_size=$(join(info.image_size, "×"))")
    if !isempty(info.shifted_image_dims)
        push!(meta, "shifted_image_dims=($(join(info.shifted_image_dims, ",")))")
    end
    if !isnothing(info.sensitivity_maps)
        push!(meta, "sensitivity_maps=$(eltype(info.sensitivity_maps))<$(join(size(info.sensitivity_maps), "×"))>")
    end
    append!(meta, _extra_profiles_meta(info.extra_profiles))
    return meta
end

function Base.show(io::IO, info::NonCartesianAcquisitionInfo)
    meta = _get_acq_info_meta(info)
    return print(io, "NonCartesianAcquisitionInfo(", join(meta, ", "), ")")
end

function Base.show(io::IO, ::MIME"text/plain", info::NonCartesianAcquisitionInfo)
    meta = _get_acq_info_meta(info)
    println(io, "NonCartesianAcquisitionInfo:")
    for (i, m) in enumerate(meta)
        m = replace(m, "=" => " = ", "_" => " ")
        print(io, "  - $m")
        if i < length(meta)
            println(io)
        end
    end
    return nothing
end

function get_subsampling_operator(::NonCartesianAcquisitionInfo; threaded::Bool = true)
    throw(ArgumentError("a non-Cartesian acquisition has no subsampling operator: its trajectory is part of the Fourier operator"))
end
