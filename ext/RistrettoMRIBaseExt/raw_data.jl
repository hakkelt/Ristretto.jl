# The kind of `ProfileGroup` a profile is filed under, from its ISMRMRD flags, the first matching
# flag deciding. Calibration comes last, so a phase-correction or navigator profile inside a
# calibration block is filed by what it is. Profiles flagged ACQ_IS_SURFACECOILCORRECTIONSCAN_DATA
# are image k-space: some exporters (the GE files on mridata.org) set that flag on every imaging
# profile.
const _KIND_FLAGS = (
    (:noise, "ACQ_IS_NOISE_MEASUREMENT"),
    (:phase_correction, "ACQ_IS_PHASECORR_DATA"),
    (:navigator, "ACQ_IS_NAVIGATION_DATA"),
    (:dummy_scan, "ACQ_IS_DUMMYSCAN_DATA"),
    (:rt_feedback, "ACQ_IS_RTFEEDBACK_DATA"),
    (:hp_feedback, "ACQ_IS_HPFEEDBACK_DATA"),
    (:phase_stabilization_reference, "ACQ_IS_PHASE_STABILIZATION_REFERENCE"),
    (:phase_stabilization, "ACQ_IS_PHASE_STABILIZATION"),
    (:calibration, "ACQ_IS_PARALLEL_CALIBRATION"),
)

# The extra-profile kind of `p` (`nothing` for none) and whether it is image k-space. A
# calibration line that is also an imaging line (ACQ_IS_PARALLEL_CALIBRATION_AND_IMAGING) is both,
# so that the calibration group holds the whole fully sampled block, as the reference data of an
# ISMRMRD reconstruction does.
function _profile_kind(p)
    shared = flag_is_set(p, "ACQ_IS_PARALLEL_CALIBRATION_AND_IMAGING")
    for (kind, flag) in _KIND_FLAGS
        flag_is_set(p, flag) || (kind === :calibration && shared) || continue
        return kind, kind === :calibration && shared
    end
    return nothing, true
end

# The image profiles of `raw`, and the extra profiles paired with their kind.
function _split_profiles(raw::RawAcquisitionData)
    kinds = map(_profile_kind, raw.profiles)
    image = raw.profiles[last.(kinds)]
    @argcheck !isempty(image) "RawAcquisitionData contains no image profiles, only $(join(unique(first.(kinds)), ", ")) profiles"
    extra = [(k, p) for ((k, _), p) in zip(kinds, raw.profiles) if !isnothing(k)]
    return image, extra
end

# The non-image profiles as `ProfileGroup`s, one per kind and readout shape, in the order each first
# appears. Samples are trimmed by `discard_pre`/`discard_post` as the k-space is, and the center
# sample counted in the trimmed readout; a center sample of 0 is how exporters write "not recorded",
# so it is kept as unknown. Encode steps become offsets from the encoding center, except for the
# calibration profiles of a separate calibration scan (MRD `calibrationMode = "separate"`), which
# number their lines in a grid of their own: theirs are offsets from the middle of the encode steps
# they cover. `D` is the number of trajectory coordinates of a non-Cartesian acquisition (`nothing`
# for Cartesian): a profile with as many trajectory rows keeps its trajectory.
function _profile_groups(raw::RawAcquisitionData, extra, lim1::Limit, lim2::Limit, D)
    centers = Dict{Symbol, Tuple{Int, Int}}()
    calibration = [p for (kind, p) in extra if kind === :calibration]
    if lowercase(String(get(raw.params, "calibrationMode", ""))) == "separate" && !isempty(calibration)
        middle(f) = ((lo, hi) = extrema(Int(getfield(p.head.idx, f)) for p in calibration); lo + (hi - lo + 1) ÷ 2)
        centers[:calibration] = (middle(:kspace_encode_step_1), middle(:kspace_encode_step_2))
    end
    order = Any[]
    members = Dict{Any, Vector{Any}}()
    for (kind, p) in extra
        pre, post = Int(p.head.discard_pre), Int(p.head.discard_post)
        ns = size(p.data, 1) - pre - post
        c = Int(p.head.center_sample) - pre
        c = (Int(p.head.center_sample) == 0 || !(0 <= c < ns)) ? nothing : c
        dt = Float64(p.head.sample_time_us)
        key = (kind, ns, size(p.data, 2), c, dt > 0 ? dt : nothing, !isnothing(D) && size(p.traj, 1) >= D)
        haskey(members, key) || (push!(order, key); members[key] = Any[])
        push!(members[key], p)
    end
    return ProfileGroup[
        _profile_group(key, members[key], get(centers, key[1], (Int(lim1.center), Int(lim2.center))), D)
            for key in order
    ]
end

function _profile_group((kind, ns, nc, c, dt, has_traj), ps, (center1, center2), D)
    T = eltype(first(ps).data)
    samples = Array{T}(undef, ns, nc, length(ps))
    traj = has_traj ? Array{real(T)}(undef, D, ns, length(ps)) : nothing
    for (j, p) in pairs(ps)
        rows = (Int(p.head.discard_pre) + 1):(size(p.data, 1) - Int(p.head.discard_post))
        samples[:, :, j] .= @view p.data[rows, :]
        has_traj && (traj[:, :, j] .= @view p.traj[1:D, rows])
    end
    counter(f) = [Int(getfield(p.head.idx, f)) for p in ps]
    counters = (;
        ky = counter(:kspace_encode_step_1) .- center1,
        kz = counter(:kspace_encode_step_2) .- center2,
        slice = counter(:slice), contrast = counter(:contrast), phase = counter(:phase),
        repetition = counter(:repetition), set = counter(:set), average = counter(:average),
        segment = counter(:segment),
    )
    flags = [UInt64(p.head.flags) for p in ps]
    return ProfileGroup(kind, samples; counters, flags, center_sample = c, sample_time_us = dt, trajectory = traj)
end

"""
    AcquisitionInfo(raw::MRIBase.RawAcquisitionData; sensitivity_maps = nothing)

Build an acquisition from ISMRMRD raw data (as read by `MRIFiles.RawAcquisitionData` or
`MRITestData.load_raw`). `sensitivity_maps` is attached as given; raw data carries none.

- **Kind:** `raw.params["trajectory"]` equal to `"cartesian"` (any case) gives a
  [`CartesianAcquisitionInfo`](@ref), anything else a [`NonCartesianAcquisitionInfo`](@ref) built
  from the profiles' `traj` and `data`, one `:readout` per profile in acquisition order. A
  trajectory row beyond the encoding dimensions becomes the `dcf`. A trajectory that differs
  between batches keeps those batch axes as frame axes (`(:coord, :sample, :readout, :time)`);
  frames with different numbers of profiles give [`PartitionedArray`](@ref)s, and a count that
  varies along any other batch axis throws.
- **Grid:** `image_size` from `encodedSize`. The acquisition is 3D when the encoding limits of
  `kspace_encode_step_2` span more than one step; a multi-slice 2D acquisition stays 2D with a `:z`
  batch axis. Without such limits, a non-Cartesian acquisition is 3D when the counter varies between
  the image profiles, and a Cartesian one then throws, since the limits give the k = 0 partition.
- **Subsampling:** the samples present along the readout, phase- and partition-encode axes, each as
  `:` (all of `encodedSize`), a range (one contiguous block, as for an asymmetric echo) or a
  `Bool` mask. `kspace_data` holds only the acquired samples. Phase-encode lines that differ
  between batches (other lines in every frame) give one pattern per batch, and a
  [`PartitionedArray`](@ref) when the last batch axis has frames with different numbers of lines; a
  number that varies along any other batch axis throws. A 3D acquisition that does not cover every
  combination of its phase and partition encodes has a `:kyz` axis and a ky-kz mask.
- **Axes:** `:coil` from `active_channels`; then, for each of `slice`, `contrast`, `phase`,
  `repetition`, `set` and `average` that takes more than one value, a batch axis named `:z`,
  `:contrast`, `:time`, `:repetition`, `:set` or `:average`, `:z` first. A non-Cartesian
  `repetition` counter distinct in every profile adds no axis. Multi-slab 3D (3D with more than one
  slice) is not supported: filter `raw.profiles` and build one acquisition per slab.
- **Header** ([`Header`](@ref Ristretto.Header)): `fov` and `spacing` from `encodedFOV`; `TE`,
  `TR`, `TI`, `flip_angle`; `field_strength` from `H1resonanceFrequency_Hz`; `orientation`,
  `offset` and the slice spacing from the profiles' `position` and direction vectors (LPS); and
  `:sample_time_us`, the readout dwell time, when the file gives one.

Profiles that are not image k-space become [`extra_profiles`](@ref Ristretto.extra_profiles), one
[`ProfileGroup`](@ref Ristretto.ProfileGroup) per kind and readout shape: `:noise`,
`:calibration`, `:phase_correction`, `:navigator`, `:dummy_scan`, `:rt_feedback`,
`:hp_feedback`, `:phase_stabilization` and `:phase_stabilization_reference`, from the ISMRMRD flags
of the same meaning. Their samples are trimmed by `discard_pre`/`discard_post` and their encode
steps stored as offsets from the encoding center (for a separate calibration scan, from the middle
of the lines it covers). Profiles flagged `ACQ_IS_PARALLEL_CALIBRATION_AND_IMAGING` stay in the
k-space and are also copied into the `:calibration` group. A profile flagged both calibration and
another kind is filed under the other kind only. [`prewhiten`](@ref Ristretto.prewhiten) reads the
noise groups and [`estimate_sensitivities`](@ref Ristretto.estimate_sensitivities) the calibration
groups (`calibration = :extra_profiles`).

Two Cartesian image profiles on the same k-space line (the same encode steps and counters) throw an
`ArgumentError` naming both.

Every sample is placed so that the DC sits at index `N ÷ 2 + 1` of each Fourier axis of length `N`,
reading the k = 0 line from `encoding_limits.center` and the k = 0 readout sample from
`head.center_sample` rather than assuming the middle, so the result needs no `fftshift`. The image
is centered in the field of view; the slice or slab `position` is recorded in the header but not
applied, so move off-center anatomy with [`shift_fov`](@ref Ristretto.shift_fov).
"""
function Ristretto.AcquisitionInfo(raw::RawAcquisitionData; sensitivity_maps = nothing)
    trajectory_name = lowercase(String(get(raw.params, "trajectory", "cartesian")))
    if trajectory_name == "cartesian"
        return _cartesian_acquisition_info(raw; sensitivity_maps)
    end
    return _noncartesian_acquisition_info(raw; sensitivity_maps)
end

# The metadata header of an MRD acquisition: the encoded field of view, the sequence parameters,
# and the geometry from the profiles' `position` (the center of the slice or slab) and direction
# cosines, in the patient coordinate system LPS. `img_size` is the reconstruction grid, whose
# center voxel (`n ÷ 2 + 1`, the FFT-shifted origin) is where `position` lies.
function _raw_header(raw::RawAcquisitionData, profiles, img_size)
    h = Header()
    _scan_parameters!(h, raw.params, img_size)
    head = first(profiles).head
    head.sample_time_us > 0 && (h[:sample_time_us] = Float64(head.sample_time_us))
    R = Float64[collect(head.read_dir) collect(head.phase_dir) collect(head.slice_dir)]
    all(c -> norm(c) > 0.5, eachcol(R)) && _slice_geometry!(h, R, profiles, img_size)
    return h
end

# The field of view, sequence parameters and field strength recorded in the MRD parameters.
function _scan_parameters!(h::Header, params, img_size)
    nd = length(img_size)
    fov = get(params, "encodedFOV", nothing)
    if !isnothing(fov) && all(>(0), fov)
        h.fov = fov[1:nd]
        _complete_geometry!(h, img_size)
        nd == 2 && length(fov) >= 3 && (h.slice_thickness = fov[3])
    end
    for (key, name) in (("TE", :TE), ("TR", :TR), ("TI", :TI), ("flipAngle_deg", :flip_angle))
        v = get(params, key, nothing)
        isnothing(v) && continue
        v isa AbstractVector && length(v) == 1 && (v = only(v))
        (v isa Real || (v isa AbstractVector && !isempty(v))) && (h[name] = v)
    end
    f = get(params, "H1resonanceFrequency_Hz", nothing)
    isnothing(f) || f <= 0 || (h.field_strength = f / _GAMMA_HZ_PER_T)
    return h
end

# The orientation `R` (direction cosines as columns), the slice spacing of a multi-slice 2D
# acquisition, and the offset of the first slice when the spacing is known.
function _slice_geometry!(h::Header, R, profiles, img_size)
    nd = length(img_size)
    h.orientation = R
    # The first slice of a multi-slice acquisition (lowest slice index, the first along `:z`).
    first_position = Dict{Int, Vector{Float64}}()
    for p in profiles
        get!(() -> collect(Float64.(p.head.position)), first_position, Int(p.head.idx.slice))
    end
    centers = [first_position[s] for s in sort!(collect(keys(first_position)))]
    sp = h.spacing
    nd == 2 && length(centers) > 1 && (sp = _slice_spacing!(h, R, centers, sp))
    if !isnothing(sp)
        M = R * Diagonal([collect(sp); zeros(3 - length(sp))])
        h.offset = _offset_from_center(centers[1], M, nd == 3 ? img_size : (img_size..., 1))
    end
    return h
end

# The distance between neighboring slice centers, recorded as `spacing[3]` of `h` when the
# in-plane spacing `sp` is known; slices stored against the slice direction reverse it in `R`,
# so that the spacing stays positive. Returns the spacing.
function _slice_spacing!(h::Header, R, centers, sp)
    steps = [dot(centers[i + 1] - centers[i], R[:, 3]) for i in 1:(length(centers) - 1)]
    if !all(st -> isapprox(st, steps[1]; rtol = 1.0e-3, atol = 1.0e-3), steps) ||
            !all(i -> norm(centers[i + 1] - centers[i] - steps[i] * R[:, 3]) < 1.0e-3, eachindex(steps))
        @warn "the slices of this acquisition are not equidistant and parallel; the header's slice spacing describes the first two"
    end
    if abs(steps[1]) > 0
        steps[1] < 0 && (R[:, 3] .*= -1)
        h.orientation = R
        isnothing(sp) || (h.spacing = sp = (sp[1], sp[2], abs(steps[1])))
    end
    return sp
end

# Sorted-unique raw ids -> 1-based compact index (preserves ascending order, so a monotonic
# offset such as the FFT-centring shift below cannot reorder them).
function _compact_index_map(ids::AbstractVector{<:Integer})
    uids = sort(unique(ids))
    return Dict(id => i for (i, id) in enumerate(uids)), uids
end

# The most specific `AcquisitionInfo` subsampling spec that reproduces a sorted set of 1-based
# positions along a length-`n` axis: `Colon()` when everything is present, a range when the
# present positions form one contiguous block, else a boolean mask.
function _positions_to_subsampling(n::Integer, positions::AbstractVector{<:Integer})
    if length(positions) == n
        return Colon()
    elseif length(positions) == last(positions) - first(positions) + 1
        return first(positions):last(positions)
    end
    mask = falses(n)
    mask[positions] .= true
    return mask
end

function _duplicate_line_error(p, m, q, n, batch_names)
    idx = q.head.idx
    counters = join(
        (
            "kspace_encode_step_1 = $(Int(idx.kspace_encode_step_1))",
            "kspace_encode_step_2 = $(Int(idx.kspace_encode_step_2))",
            ("$(_COUNTER_FIELDS[name]) = $(_counter_value(idx, name))" for name in batch_names)...,
        ), ", "
    )
    flags(r) = (f = flags_of(r); isempty(f) ? "no flags" : "flags " * join(f, ", "))
    throw(
        ArgumentError(
            "profiles $(m) and $(n) are both on the k-space line $(counters) " *
                "(profile $(m): $(flags(p)); profile $(n): $(flags(q))). Only one can be stored: " *
                "remove one of them from raw.profiles, or give them different counters."
        )
    )
end

const _COUNTER_FIELDS = Dict(
    _SLICE_AXIS => :slice, :contrast => :contrast, :time => :phase,
    :repetition => :repetition, :set => :set, :average => :average,
)
_counter_value(idx, name) = Int(getfield(idx, _COUNTER_FIELDS[name]))

# The batch axes, `:z` (slices) first. Only counters that actually vary contribute an axis.
const _BATCH_AXES = (_SLICE_AXIS, :contrast, :time, :repetition, :set, :average)

# The batch axes of `profiles`: their names, the `idx` field of each, the map from its raw
# counter to a 1-based index, and its length. With `drop_running_repetition`, a `repetition`
# counter distinct in every profile counts profiles rather than repetitions and contributes none.
function _batch_axes(profiles; drop_running_repetition::Bool = false)
    names = Symbol[]
    fields = Symbol[]
    maps = Dict{Int, Int}[]
    sizes = Int[]
    for name in _BATCH_AXES
        field = _COUNTER_FIELDS[name]
        ids = [Int(getfield(p.head.idx, field)) for p in profiles]
        nuniq = length(unique(ids))
        nuniq == 1 && continue
        drop_running_repetition && name === :repetition && nuniq == length(profiles) && continue
        map, uids = _compact_index_map(ids)
        push!(names, name)
        push!(fields, field)
        push!(maps, map)
        push!(sizes, length(uids))
    end
    return (; names, fields, maps, sizes)
end

# The position of profile `p` along the axes of `batch` (from `_batch_axes`).
_batch_index(batch, p) = ntuple(j -> batch.maps[j][Int(getfield(p.head.idx, batch.fields[j]))], length(batch.names))

# The readout layout every Cartesian image profile shares; an `ArgumentError` if one differs.
function _cartesian_readout_layout(profiles)
    p1 = first(profiles)
    nsamples = size(p1.data, 1)
    ncoil = Int(p1.head.active_channels)
    pre = Int(p1.head.discard_pre)
    post = Int(p1.head.discard_post)
    center_sample = Int(p1.head.center_sample)
    for p in profiles
        @argcheck size(p.data, 1) == nsamples "profiles have differing readout lengths; assemble manually"
        @argcheck Int(p.head.discard_pre) == pre && Int(p.head.discard_post) == post "profiles have differing discard_pre/discard_post; assemble manually"
        @argcheck Int(p.head.center_sample) == center_sample "profiles have differing center_sample; assemble manually"
        @argcheck Int(p.head.active_channels) == ncoil "profiles have differing active_channels; assemble manually"
    end
    return (; nsamples, ncoil, pre, post, center_sample)
end

# The trimmed readout samples and the subsampling spec that places them on the `nkx`-long readout
# axis, with the echo at `nkx ÷ 2 + 1`.
function _readout_placement(nkx, layout)
    (; nsamples, pre, post) = layout
    center_sample = layout.center_sample
    rows = (pre + 1):(nsamples - post)
    row_offset = nkx ÷ 2 - center_sample
    kx_lo, kx_hi = first(rows) + row_offset, last(rows) + row_offset
    if center_sample == 0 && !(1 <= kx_lo && kx_hi <= nkx)
        # `center_sample = 0` is how several exporters (mridata.org's GE files among them) spell
        # "not recorded", and it is indistinguishable from an echo genuinely at the first sample.
        # Only the reading that cannot be true is discarded: if placing the echo at sample 0 puts
        # the readout outside the encoded matrix, assume a symmetric readout instead.
        center_sample = pre + length(rows) ÷ 2
        row_offset = nkx ÷ 2 - center_sample
        kx_lo, kx_hi = first(rows) + row_offset, last(rows) + row_offset
        @warn "This ISMRMRD file records no echo position (`center_sample = 0` in every " *
            "profile) and placing the echo at the first sample would put the readout outside " *
            "the encoded matrix. Assuming a symmetric readout, echo at sample " *
            "$(center_sample). Pass k-space assembled by hand if the readout is asymmetric." maxlog = 1
    end
    @argcheck 1 <= kx_lo && kx_hi <= nkx "readout centering places samples outside the encoded matrix ($(kx_lo):$(kx_hi) vs 1:$(nkx)); assemble manually"
    return rows, _positions_to_subsampling(nkx, collect(kx_lo:kx_hi))
end

# The compact index of each encode step in `ids` and the subsampling spec of their positions on
# the `n`-long axis centered on `lim.center`; `msg` is the error when a position falls outside it.
function _encode_axis(ids, lim::Limit, n, msg)
    map, uids = _compact_index_map(ids)
    positions = sort(uids .- lim.center .+ (n ÷ 2) .+ 1)
    @argcheck first(positions) >= 1 && last(positions) <= n msg
    return map, _positions_to_subsampling(n, positions)
end

# The number of the profile on every k-space line, `(ky, kz, batch...)` with one kz for 2D
# (`kz_map` is `nothing`), 0 where no profile was acquired. Two profiles on one line are an error:
# only one of them would fit in the k-space.
function _line_owners(profiles, ky_map, kz_map, batch)
    owner = zeros(Int, length(ky_map), isnothing(kz_map) ? 1 : length(kz_map), batch.sizes...)
    for (n, p) in pairs(profiles)
        ky_idx = ky_map[Int(p.head.idx.kspace_encode_step_1)]
        kz_idx = isnothing(kz_map) ? 1 : kz_map[Int(p.head.idx.kspace_encode_step_2)]
        line = (ky_idx, kz_idx, _batch_index(batch, p)...)
        previous = owner[line...]
        previous == 0 || _duplicate_line_error(profiles[previous], previous, p, n, batch.names)
        owner[line...] = n
    end
    return owner
end

# K-space holding the profiles `owner` (of any shape, without zeros) numbers, one line each:
# `(kx, first axes of owner..., coil, remaining axes of owner...)`, `nline` axes before the coils.
function _gather_lines(profiles, rows, ncoil, owner, nline)
    T = eltype(first(profiles).data)
    lines, batches = CartesianIndices(size(owner)[1:nline]), CartesianIndices(size(owner)[(nline + 1):end])
    ksp = Array{T}(undef, length(rows), size(lines)..., ncoil, size(batches)...)
    for b in batches, l in lines
        @views ksp[:, l, :, b] .= profiles[owner[l, b]].data[rows, :]
    end
    return ksp
end

# K-space and subsampling when every batch has the same lines, each combination of the ky and kz the
# specs `subs` select.
function _regular_cartesian_data(profiles, rows, ncoil, owner, subs, image_size, batch)
    lines = length(image_size) == 3 ? owner : dropdims(owner; dims = 2)
    ksp = _gather_lines(profiles, rows, ncoil, lines, length(image_size) - 1)
    names = ((:kx, :ky, :kz)[1:length(image_size)]..., :coil, batch.names...)
    return NamedDimsArray{names}(ksp), all(s -> s isa Colon, subs) ? nothing : subs
end

# K-space and subsampling when some batch lacks lines another one has, or when a 3D acquisition
# skips some of the ky-kz combinations (an elliptical or random pattern). Lines that were not
# acquired are left out rather than stored as zeros, which would count as measurements. The lines
# form one axis (`:ky`, or `:kyz` in 3D), and the subsampling is one pattern per batch, or a
# single one when all batches have the same lines. K-space is dense when every batch has equally
# many lines, and a `PartitionedArray` along the last batch axis otherwise.
function _irregular_cartesian_data(profiles, rows, ncoil, owner, subs, image_size, batch)
    grid = image_size[2:end]
    batches = CartesianIndices(Tuple(batch.sizes))
    lines = reshape(owner, :, size(batches)...)
    patterns = map(batches) do b
        mask = falses(grid)
        mask[subs[2:end]...] = owner[:, :, b] .> 0
        (first(subs), mask)
    end
    subsampling = allequal(patterns) ? first(patterns) : patterns
    names = (:kx, length(grid) == 2 ? :kyz : :ky, :coil, batch.names...)

    counts = dropdims(sum(>(0), lines; dims = 1); dims = 1)
    gather(bs) = _gather_lines(profiles, rows, ncoil, stack(b -> filter(>(0), lines[:, b]), bs), 1)
    allequal(counts) && return NamedDimsArray{names}(gather(batches)), subsampling

    _check_ragged_batches(counts, batch.names)
    parts = map(gather, eachslice(batches; dims = ndims(batches)))
    return PartitionedArray(parts; ragged_dim = 2, dimnames = names), subsampling
end

# The number of profiles per batch, `counts`, may vary along the last batch axis only, the one a
# `PartitionedArray` is partitioned along.
function _check_ragged_batches(counts, batch_names)
    for j in 1:(ndims(counts) - 1)
        varies = any(i -> selectdim(counts, j, i) != selectdim(counts, j, 1), 2:size(counts, j))
        varies && throw(
            ArgumentError(
                "the batches over $(batch_names) hold differing numbers of profiles along $(repr(batch_names[j])) (between $(minimum(counts)) and $(maximum(counts))); only the last batch axis, $(repr(batch_names[end])), may hold a different number per frame. Assemble manually"
            )
        )
    end
    return nothing
end

# Whether `kspace_encode_step_2` takes more than one value among the image profiles.
_partitions_vary(profiles) = !allequal(p.head.idx.kspace_encode_step_2 for p in profiles)

function _cartesian_acquisition_info(raw::RawAcquisitionData; sensitivity_maps = nothing)
    profiles, extra = _split_profiles(raw)

    enc = Int.(raw.params["encodedSize"])
    nkx, nky, nkz_full = enc[1], enc[2], enc[3]
    lim1 = raw.params["enc_lim_kspace_encoding_step_1"]::Limit
    lim2 = get(raw.params, "enc_lim_kspace_encoding_step_2", Limit(0, 0, 0))::Limit
    is3D = lim2.maximum > lim2.minimum
    is3D || !_partitions_vary(profiles) || throw(
        ArgumentError(
            "kspace_encode_step_2 varies between the image profiles, but the encoding limits in the header do not span more than one step. " *
                "Set raw.params[\"enc_lim_kspace_encoding_step_2\"] to Limit(minimum, maximum, center), with the step of the k = 0 partition as the center."
        )
    )
    nkz = is3D ? nkz_full : 1

    layout = _cartesian_readout_layout(profiles)
    rows, kx_sub = _readout_placement(nkx, layout)
    ky_map, ky_sub = _encode_axis(
        [Int(p.head.idx.kspace_encode_step_1) for p in profiles], lim1, nky,
        "phase-encode centering places samples outside the encoded matrix; check enc_lim_kspace_encoding_step_1",
    )
    kz_map, kz_sub = if is3D
        _encode_axis(
            [Int(p.head.idx.kspace_encode_step_2) for p in profiles], lim2, nkz,
            "kz centering places samples outside the encoded matrix; check enc_lim_kspace_encoding_step_2",
        )
    else
        (nothing, nothing)
    end
    batch = _batch_axes(profiles)
    @argcheck !is3D || !(:z in batch.names) "3D k-space with more than one slice (multi-slab 3D) is not supported; filter raw.profiles and construct CartesianAcquisitionInfo slab-by-slab"

    image_size = is3D ? (nkx, nky, nkz) : (nkx, nky)
    subs = is3D ? (kx_sub, ky_sub, kz_sub) : (kx_sub, ky_sub)
    owner = _line_owners(profiles, ky_map, kz_map, batch)
    assemble = all(>(0), owner) ? _regular_cartesian_data : _irregular_cartesian_data
    kspace_data, subsampling = assemble(profiles, rows, layout.ncoil, owner, subs, image_size, batch)

    return CartesianAcquisitionInfo(
        kspace_data;
        is3D,
        image_size,
        header = _raw_header(raw, profiles, image_size),
        sensitivity_maps,
        subsampling,
        extra_profiles = _profile_groups(raw, extra, lim1, lim2, nothing),
    )
end

# Non-Cartesian data is assembled from the profiles directly rather than through
# `MRIBase.trajectory`/`MRIBase.rawdata`. Those two disagree for real files: `trajectory` lays
# profiles out by `(kspace_encode_step_1, kspace_encode_step_2, slice, repetition)` and then keeps
# only the first slice and repetition, while `rawdata` selects profiles by `repetition = 1`. An
# exporter that numbers every profile with its own repetition index — USC Speech's spiral files do
# — therefore gets a trajectory that is all but one interleaf of zeros, and a k-space of a single
# profile, which do not even have matching sizes.
#
# The layout produced here is `(:sample, :readout, :coil, batch...)` for k-space, with the
# trajectory `(:coord, :sample, :readout)` and, when the file carries one, a density compensation
# array `(:sample, :readout)`. `:readout` indexes the profiles of one batch in acquisition order —
# the spiral interleaves, radial spokes, EPI shots. When the trajectory (or the density
# compensation) differs between batches, as in a golden-angle cine, the batch axes from the first
# one along which it changes to the last are kept on it as frame axes:
# `(:coord, :sample, :readout, :time)` for a per-frame trajectory. When the batches hold different
# numbers of profiles, the data are held one frame at a time instead (see
# `_ragged_noncartesian_data`).
#
# A dynamic series whose frames are *not* separated by one of the ISMRMRD counters (again USC
# Speech, which increments `repetition` per profile rather than per frame) arrives as one long
# readout axis: split it into frames yourself if you want one image per frame.
function _noncartesian_acquisition_info(raw::RawAcquisitionData; sensitivity_maps = nothing)
    profiles, extra = _split_profiles(raw)

    enc = Int.(raw.params["encodedSize"])
    lim1 = get(raw.params, "enc_lim_kspace_encoding_step_1", Limit(0, 0, 0))::Limit
    lim2 = get(raw.params, "enc_lim_kspace_encoding_step_2", Limit(0, 0, 0))::Limit
    # Some exporters leave the limits out. The trajectory holds the k-space positions, so the counter
    # alone is enough here.
    is3D = lim2.maximum > lim2.minimum || _partitions_vary(profiles)
    @argcheck lim2.maximum > lim2.minimum || !is3D || enc[3] > 1 "kspace_encode_step_2 varies between the image profiles, but encodedSize has a single partition; correct raw.params[\"encodedSize\"] or the counters"
    D = is3D ? 3 : 2
    image_size = is3D ? (enc[1], enc[2], enc[3]) : (enc[1], enc[2])

    readout = _noncartesian_readout_layout(profiles, D)
    # Only counters that vary become batch dimensions, and `repetition` only when it is not a
    # per-profile running index: an exporter that numbers every profile with its own repetition
    # counts profiles, not repetitions, and turning that into a batch dimension would give one
    # readout per "frame". Any other counter that is distinct in every profile is a real
    # dimension (a single-shot multi-slice acquisition has one profile per slice).
    batch = _batch_axes(profiles; drop_running_repetition = true)
    counts = zeros(Int, batch.sizes...)
    for p in profiles
        counts[_batch_index(batch, p)...] += 1
    end
    kspace_data, trajectory, dcf = if all(==(first(counts)), counts)
        _regular_noncartesian_data(profiles, counts, batch, readout)
    else
        _ragged_noncartesian_data(profiles, counts, batch, readout)
    end

    return NonCartesianAcquisitionInfo(
        kspace_data;
        trajectory,
        dcf,
        sensitivity_maps,
        image_size,
        header = _raw_header(raw, profiles, image_size),
        extra_profiles = _profile_groups(raw, extra, lim1, lim2, D),
    )
end

# The trimmed readout rows and coil count every non-Cartesian image profile shares (an
# `ArgumentError` if one differs), with `D` and the trajectory row of the density compensation.
function _noncartesian_readout_layout(profiles, D)
    p1 = first(profiles)
    pre = Int(p1.head.discard_pre)
    post = Int(p1.head.discard_post)
    nsamples = size(p1.data, 1)
    ncoil = Int(p1.head.active_channels)
    traj_dims = size(p1.traj, 1)
    @argcheck traj_dims >= D "profiles carry $(traj_dims) trajectory rows, fewer than the $(D) encoding dimensions"
    for p in profiles
        @argcheck size(p.data, 1) == nsamples "profiles have differing readout lengths; assemble manually"
        @argcheck Int(p.head.discard_pre) == pre && Int(p.head.discard_post) == post "profiles have differing discard_pre/discard_post; assemble manually"
        @argcheck Int(p.head.active_channels) == ncoil "profiles have differing active_channels; assemble manually"
        @argcheck size(p.traj, 1) == traj_dims "profiles have differing trajectory dimensions; assemble manually"
    end
    rows = (pre + 1):(nsamples - post)

    # A trajectory row beyond the encoding dimensions is the vendor's density compensation
    # weighting (this is what USC Speech's third row is: 0 at the center of k-space, 1 at the
    # edge), not a kz coordinate — a 2D acquisition has no kz to store.
    dcf_row = traj_dims > D ? D + 1 : nothing
    return (; rows, ncoil, D, dcf_row)
end

# Batches holding the same number of profiles: k-space, trajectory and density compensation are
# dense arrays, `nreadout` profiles per batch.
function _regular_noncartesian_data(profiles, counts, batch, readout)
    (; rows, ncoil, D, dcf_row) = readout
    batch_names, batch_sizes = batch.names, batch.sizes
    nreadout = first(counts)
    T = eltype(first(profiles).data)
    R = real(T)
    nsamp = length(rows)
    ksp = zeros(T, nsamp, nreadout, ncoil, batch_sizes...)
    traj = zeros(R, D, nsamp, nreadout, batch_sizes...)
    dcf = dcf_row === nothing ? nothing : zeros(R, nsamp, nreadout, batch_sizes...)

    fill!(counts, 0)
    for p in profiles
        batch_idx = _batch_index(batch, p)
        i = counts[batch_idx...] += 1
        @views ksp[:, i, :, batch_idx...] .= p.data[rows, :]
        @views traj[:, :, i, batch_idx...] .= p.traj[1:D, rows]
        dcf === nothing || (@views dcf[:, i, batch_idx...] .= p.traj[dcf_row, rows])
    end

    # Frame axes: the batch axes from the first one along which the trajectory or the density
    # compensation changes to the last. The other batch axes share the first batch's values.
    nb = length(batch_names)
    varies(A, lead, j) = any(i -> selectdim(A, lead + j, i) != selectdim(A, lead + j, 1), 2:size(A, lead + j))
    first_frame = findfirst(j -> varies(traj, 3, j) || (dcf !== nothing && varies(dcf, 2, j)), 1:nb)
    nframe = isnothing(first_frame) ? 0 : nb - first_frame + 1
    frame_names = batch_names[(nb - nframe + 1):nb]
    shared(A, lead) = A[ntuple(_ -> Colon(), lead)..., ntuple(_ -> 1, nb - nframe)..., ntuple(_ -> Colon(), nframe)...]

    ksp_names = (:sample, :readout, :coil, batch_names...)
    kspace_data = NamedDimsArray{ksp_names}(ksp)
    trajectory = NamedDimsArray{(:coord, :sample, :readout, frame_names...)}(shared(traj, 3))
    dcf_named = dcf === nothing ? nothing : NamedDimsArray{(:sample, :readout, frame_names...)}(shared(dcf, 2))
    return kspace_data, trajectory, dcf_named
end

# Batches holding different numbers of profiles: k-space, trajectory and density compensation are
# `PartitionedArray`s ragged along `:readout`, partitioned along the last batch axis, one part per
# frame. The profile count may vary along that axis only, and a frame's trajectory must be the same
# in every batch of the axes before it, since each part holds one trajectory per frame.
function _ragged_noncartesian_data(profiles, counts, batch, readout)
    (; rows, ncoil, D, dcf_row) = readout
    batch_names = batch.names
    nb = length(batch_names)
    _check_ragged_batches(counts, batch_names)
    frame_counts = vec(counts[ntuple(_ -> 1, nb - 1)..., :])
    middle = size(counts)[1:(nb - 1)]

    T = eltype(first(profiles).data)
    R = real(T)
    nsamp = length(rows)
    ksp = [zeros(T, nsamp, n, ncoil, middle...) for n in frame_counts]
    traj = [zeros(R, D, nsamp, n, middle...) for n in frame_counts]
    dcf = dcf_row === nothing ? nothing : [zeros(R, nsamp, n, middle...) for n in frame_counts]

    fill!(counts, 0)
    for p in profiles
        batch_idx = _batch_index(batch, p)
        t, outer = batch_idx[end], batch_idx[1:(end - 1)]
        i = counts[batch_idx...] += 1
        @views ksp[t][:, i, :, outer...] .= p.data[rows, :]
        @views traj[t][:, :, i, outer...] .= p.traj[1:D, rows]
        dcf === nothing || (@views dcf[t][:, i, outer...] .= p.traj[dcf_row, rows])
    end

    # The part of each frame: its values in the first batch of the axes before the partition axis,
    # which every other batch must repeat.
    function frame_part(A, lead)
        first_batch = A[ntuple(_ -> Colon(), lead)..., ntuple(_ -> 1, nb - 1)...]
        flat = reshape(A, size(A)[1:lead]..., :)
        all(k -> selectdim(flat, lead + 1, k) == first_batch, axes(flat, lead + 1)) || throw(
            ArgumentError(
                "the batches over $(batch_names) hold differing numbers of profiles, and the trajectory or density compensation of a frame changes along $(batch_names[1:(end - 1)]); assemble manually"
            )
        )
        return first_batch
    end
    frame = batch_names[end]
    kspace_data = PartitionedArray(ksp; ragged_dim = 2, dimnames = (:sample, :readout, :coil, batch_names...))
    trajectory = PartitionedArray(map(A -> frame_part(A, 3), traj); ragged_dim = 3, dimnames = (:coord, :sample, :readout, frame))
    dcf_parts = dcf === nothing ? nothing :
        PartitionedArray(map(A -> frame_part(A, 2), dcf); ragged_dim = 2, dimnames = (:sample, :readout, frame))
    return kspace_data, trajectory, dcf_parts
end
