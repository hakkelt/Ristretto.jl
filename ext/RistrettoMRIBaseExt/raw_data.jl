# Noise profiles are skipped: they calibrate the receiver (see the prewhitening helpers) and are
# not k-space. Any other profile ISMRMRD marks as something other than image k-space is an error
# rather than silently dropped or written into the k-space array; the caller removes it by its
# flag. Parallel-imaging calibration profiles are k-space and pass, and so do profiles flagged
# ACQ_IS_SURFACECOILCORRECTIONSCAN_DATA: some exporters (the GE files on mridata.org) set that
# flag on every imaging profile.
const _NON_IMAGE_FLAGS = (
    "ACQ_IS_NAVIGATION_DATA", "ACQ_IS_PHASECORR_DATA", "ACQ_IS_HPFEEDBACK_DATA",
    "ACQ_IS_DUMMYSCAN_DATA", "ACQ_IS_RTFEEDBACK_DATA", "ACQ_IS_PHASE_STABILIZATION_REFERENCE",
    "ACQ_IS_PHASE_STABILIZATION",
)

function _image_profiles(raw::RawAcquisitionData)
    profiles = filter(p -> !flag_is_set(p, "ACQ_IS_NOISE_MEASUREMENT"), raw.profiles)
    @argcheck !isempty(profiles) "RawAcquisitionData contains no image profiles (all are noise measurements)"
    found = [(f, count(p -> flag_is_set(p, f), profiles)) for f in _NON_IMAGE_FLAGS]
    filter!(fc -> fc[2] > 0, found)
    if !isempty(found)
        names = join(("$(c) $(f)" for (f, c) in found), ", ")
        flags = join(("\"$(f)\"" for (f, _) in found), ", ")
        throw(
            ArgumentError(
                "RawAcquisitionData holds profiles flagged as non-image data ($(names)), which " *
                    "are not k-space samples of the image. Remove them first, e.g. with " *
                    "MRIBase.remove_raw_by_flags(raw, [$(flags)])."
            )
        )
    end
    return profiles
end

"""
    AcquisitionInfo(raw::MRIBase.RawAcquisitionData; sensitivity_maps=nothing)

Build an `AcquisitionInfo` directly from an ISMRMRD `RawAcquisitionData` (as returned by
`MRIFiles.RawAcquisitionData`/`MRITestData.load_raw`), without hand-assembling k-space arrays
from `raw.profiles`.

Derived automatically:
- **Encoding matrix / image size** from `raw.params["encodedSize"]`.
- **Header** ([`Header`](@ref Ristretto.Header)): `fov` and `spacing` from `encodedFOV`, `TE`,
  `TR`, `TI` and `flip_angle` from the sequence parameters, `field_strength` from
  `H1resonanceFrequency_Hz`, and `orientation`, `offset` and the slice spacing (`spacing[3]`) from the profiles'
  `position`, `read_dir`, `phase_dir` and `slice_dir` (LPS, as MRD stores them).
- **Cartesian vs. non-Cartesian dispatch**, from `raw.params["trajectory"]`: `"cartesian"``
  (case-insensitive) builds a [`CartesianAcquisitionInfo`](@ref); anything else builds a
  [`NonCartesianAcquisitionInfo`](@ref) from the profiles' `traj` and `data`, one `:readout`
  per profile of a batch in acquisition order. A trajectory row beyond the encoding dimensions
  becomes the density compensation (`dcf`). When the trajectory differs between batches (a
  golden-angle cine, say), it keeps those batch axes as frame axes,
  `(:coord, :sample, :readout, :time)`, instead of one trajectory for all.
- **`is3D`**, from whether `kspace_encode_step_2` actually varies (`enc_lim_kspace_encoding_step_2`)
  — a multi-slice 2D acquisition has `encodedSize[3] > 1` but a *singleton* `kspace_encode_step_2`,
  so it stays 2D with slices as a `:z` batch dimension (see below), not a 3D encoding.
- **Coil dimension** (`:coil`), from `head.active_channels`.
- **The subsampling pattern actually present in the profiles** (not merely "fully sampled"): the
  readout, phase-encode and (if 3D) partition-encode axes are each reduced to the tightest
  `AcquisitionInfo` subsampling spec that reproduces them — `Colon()` when everything in
  `encodedSize` is present, an `OrdinalRange` when the present samples form one contiguous block
  (e.g. an asymmetric-echo/partial-Fourier readout), or a `BitArray` mask otherwise (e.g. an
  accelerated ky pattern). `kspace_data` itself stores only the samples that were actually
  acquired — it is not zero-padded to `encodedSize`.
- **Slices/contrasts/repetitions/etc. as batch dimensions**: any of `slice`, `contrast`,
  `phase`, `repetition`, `set`, `average` that takes more than one distinct value across the
  profiles becomes a batch dimension, named respectively `:z`, `:contrast`, `:time`,
  `:repetition`, `:set`, `:average` (`:z` first, matching the convention in
  `docs/src/high-level/nameddims.md`: "Multi-slice data should include `:z` as the first batch
  dimension"). A counter that never varies contributes no dimension. For non-Cartesian data, a
  `repetition` counter that is distinct in every profile counts profiles, not repetitions, and
  contributes none either. `is3D` acquisitions with
  more than one slice (multi-slab 3D) are not supported (`:z` cannot coexist with 3D k-space) —
  filter `raw.profiles` yourself and construct a `CartesianAcquisitionInfo` slab-by-slab instead.

Noise profiles (`ACQ_IS_NOISE_MEASUREMENT`) are skipped. Profiles flagged as other non-image data
(navigator, phase-correction, dummy-scan, feedback or phase-stabilization) are an `ArgumentError`
listing the flags: remove them first, e.g. with
`MRIBase.remove_raw_by_flags(raw, ["ACQ_IS_PHASECORR_DATA"])`. Two Cartesian profiles on the same
k-space line (the same encode steps and counters) are an `ArgumentError` naming both profiles and their flags, since only one could be stored. Calibration
profiles written on the imaging grid (`ACQ_IS_PARALLEL_CALIBRATION`) are the usual cause: remove
them first, e.g. with `MRIBase.remove_raw_by_flags(raw, ["ACQ_IS_PARALLEL_CALIBRATION"])`.

Not derivable, so it must be passed explicitly if needed:
- `sensitivity_maps`: `RawAcquisitionData` carries no coil sensitivity information.

## FFT-shift convention

`AcquisitionInfo` expects k-space with the DC component at the geometric centre of each Fourier
axis — index `N ÷ 2 + 1` for an axis of length `N` — which is what `fftshift` produces and what
[`get_fourier_operator`](@ref)'s internal `ifftshift`/`fftshift` pair assumes (see "FFT Shift
Conventions" in `docs/src/high-level/acquisition_info.md`). A profile's `kspace_encode_step_1`
(and, if 3D, `kspace_encode_step_2`) is an index into the *encoded* matrix starting at 0, with the
true k=0 line at `encoding_limits.center` — not necessarily `encodedSize ÷ 2` (partial-Fourier /
asymmetric acquisitions in particular need not centre their limits). Likewise a profile's readout
samples are indexed from 0 with the true k=0 sample at `head.center_sample`, again not necessarily
the middle of the acquired samples (asymmetric echo). This constructor places every sample at
`raw_index - center + N ÷ 2` (1-based: `+1`) along its axis before handing anything to
`CartesianAcquisitionInfo`, so the result is already centred: no `fftshift` call is needed in user
code afterwards. Ignoring these offsets — placing sample/line `i` at raw position `i + 1` — is
exactly the bug this constructor exists to avoid: it silently shifts the reconstructed image by
`center - N ÷ 2` samples along the affected axis.

The image domain follows Ristretto's default convention, which is also the scanner's: the object
is centered in the FOV, so `reconstruct` returns it centered in the frame, and no image-domain
`fftshift` is needed either.
"""
function Ristretto.AcquisitionInfo(raw::RawAcquisitionData; sensitivity_maps = nothing)
    trajectory_name = lowercase(String(get(raw.params, "trajectory", "cartesian")))
    if trajectory_name == "cartesian"
        return _cartesian_acquisition_info(raw; sensitivity_maps)
    end
    return _noncartesian_acquisition_info(raw; sensitivity_maps)
end

# The metadata header of an MRD acquisition: the encoded field of view, the sequence parameters,
# and the geometry from the profiles' `position` (the centre of the slice or slab) and direction
# cosines, in the patient coordinate system LPS. `img_size` is the reconstruction grid, whose
# centre voxel (`n ÷ 2 + 1`, the FFT-shifted origin) is where `position` lies.
function _raw_header(raw::RawAcquisitionData, profiles, img_size)
    params = raw.params
    nd = length(img_size)
    h = Header()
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

    head = first(profiles).head
    R = Float64[collect(head.read_dir) collect(head.phase_dir) collect(head.slice_dir)]
    if all(c -> norm(c) > 0.5, eachcol(R))
        h.orientation = R
        # The first slice of a multi-slice acquisition (lowest slice index, the first along `:z`)
        # and the distance between neighbouring slices; slices stored against the slice direction
        # reverse it, so that the spacing stays positive.
        first_position = Dict{Int, Vector{Float64}}()
        for p in profiles
            get!(() -> collect(Float64.(p.head.position)), first_position, Int(p.head.idx.slice))
        end
        centres = [first_position[s] for s in sort!(collect(keys(first_position)))]
        sp = h.spacing
        if nd == 2 && length(centres) > 1
            steps = [dot(centres[i + 1] - centres[i], R[:, 3]) for i in 1:(length(centres) - 1)]
            if !all(st -> isapprox(st, steps[1]; rtol = 1.0e-3, atol = 1.0e-3), steps) ||
                    !all(i -> norm(centres[i + 1] - centres[i] - steps[i] * R[:, 3]) < 1.0e-3, eachindex(steps))
                @warn "the slices of this acquisition are not equidistant and parallel; the header's slice spacing describes the first two"
            end
            if abs(steps[1]) > 0
                steps[1] < 0 && (R[:, 3] .*= -1)
                h.orientation = R
                isnothing(sp) || (h.spacing = sp = (sp[1], sp[2], abs(steps[1])))
            end
        end
        if !isnothing(sp)
            M = R * Diagonal([collect(sp); zeros(3 - length(sp))])
            h.offset = _offset_from_centre(centres[1], M, nd == 3 ? img_size : (img_size..., 1))
        end
    end
    return h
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
                "(profile $(m): $(flags(p)); profile $(n): $(flags(q))). Only one can be stored. " *
                "Calibration profiles (ACQ_IS_PARALLEL_CALIBRATION) written on the imaging grid are " *
                "the usual cause: remove them from raw.profiles, e.g. with " *
                "MRIBase.remove_raw_by_flags(raw, [\"ACQ_IS_PARALLEL_CALIBRATION\"]), and build " *
                "the calibration data separately."
        )
    )
end

const _COUNTER_FIELDS = Dict(
    _SLICE_AXIS => :slice, :contrast => :contrast, :time => :phase,
    :repetition => :repetition, :set => :set, :average => :average,
)
_counter_value(idx, name) = Int(getfield(idx, _COUNTER_FIELDS[name]))

function _cartesian_acquisition_info(raw::RawAcquisitionData; sensitivity_maps = nothing)
    profiles = _image_profiles(raw)

    enc = Int.(raw.params["encodedSize"])
    nkx, nky, nkz_full = enc[1], enc[2], enc[3]
    lim1 = raw.params["enc_lim_kspace_encoding_step_1"]::Limit
    lim2 = get(raw.params, "enc_lim_kspace_encoding_step_2", Limit(0, 0, 0))::Limit
    is3D = lim2.maximum > lim2.minimum
    nkz = is3D ? nkz_full : 1

    p1 = first(profiles)
    nsamples = size(p1.data, 1)
    ncoil = Int(p1.head.active_channels)
    pre = Int(p1.head.discard_pre)
    post = Int(p1.head.discard_post)
    center_sample = Int(p1.head.center_sample)
    T = eltype(p1.data)
    for p in profiles
        @argcheck size(p.data, 1) == nsamples "profiles have differing readout lengths; assemble manually"
        @argcheck Int(p.head.discard_pre) == pre && Int(p.head.discard_post) == post "profiles have differing discard_pre/discard_post; assemble manually"
        @argcheck Int(p.head.center_sample) == center_sample "profiles have differing center_sample; assemble manually"
        @argcheck Int(p.head.active_channels) == ncoil "profiles have differing active_channels; assemble manually"
    end

    rows = (pre + 1):(nsamples - post)
    row_offset = nkx ÷ 2 - center_sample
    kx_lo, kx_hi = first(rows) + row_offset, last(rows) + row_offset
    if center_sample == 0 && !(1 <= kx_lo && kx_hi <= nkx)
        # `center_sample = 0` is how several exporters (mridata.org's GE files among them) spell
        # "not recorded", and it is indistinguishable from an echo genuinely at the first sample.
        # Only the reading that cannot be true is discarded: if placing the echo at sample 0 puts
        # the readout outside the encoded matrix, assume a symmetric readout instead.
        center_sample = length(rows) ÷ 2
        row_offset = nkx ÷ 2 - center_sample
        kx_lo, kx_hi = first(rows) + row_offset, last(rows) + row_offset
        @warn "This ISMRMRD file records no echo position (`center_sample = 0` in every " *
            "profile) and placing the echo at the first sample would put the readout outside " *
            "the encoded matrix. Assuming a symmetric readout, echo at sample " *
            "$(center_sample). Pass k-space assembled by hand if the readout is asymmetric." maxlog = 1
    end
    @argcheck 1 <= kx_lo && kx_hi <= nkx "readout centering places samples outside the encoded matrix ($(kx_lo):$(kx_hi) vs 1:$(nkx)); assemble manually"
    kx_sub = _positions_to_subsampling(nkx, collect(kx_lo:kx_hi))

    step1_ids = [Int(p.head.idx.kspace_encode_step_1) for p in profiles]
    ky_map, ky_uids = _compact_index_map(step1_ids)
    ky_positions = sort(ky_uids .- lim1.center .+ (nky ÷ 2) .+ 1)
    @argcheck first(ky_positions) >= 1 && last(ky_positions) <= nky "phase-encode centering places samples outside the encoded matrix; check enc_lim_kspace_encoding_step_1"
    ky_sub = _positions_to_subsampling(nky, ky_positions)

    kz_map = nothing
    kz_uids = nothing
    kz_sub = nothing
    if is3D
        step2_ids = [Int(p.head.idx.kspace_encode_step_2) for p in profiles]
        kz_map, kz_uids = _compact_index_map(step2_ids)
        kz_positions = sort(kz_uids .- lim2.center .+ (nkz ÷ 2) .+ 1)
        @argcheck first(kz_positions) >= 1 && last(kz_positions) <= nkz "kz centering places samples outside the encoded matrix; check enc_lim_kspace_encoding_step_2"
        kz_sub = _positions_to_subsampling(nkz, kz_positions)
    end

    # Batch dimensions, named per docs/src/high-level/nameddims.md ("Multi-slice data should
    # include :z as the first batch dimension"). Only counters that actually vary contribute a
    # dimension.
    batch_candidates = (
        (_SLICE_AXIS, p -> Int(p.head.idx.slice)),
        (:contrast, p -> Int(p.head.idx.contrast)),
        (:time, p -> Int(p.head.idx.phase)),
        (:repetition, p -> Int(p.head.idx.repetition)),
        (:set, p -> Int(p.head.idx.set)),
        (:average, p -> Int(p.head.idx.average)),
    )
    batch_names = Symbol[]
    batch_maps = Dict{Int, Int}[]
    batch_getters = Function[]
    batch_sizes = Int[]
    for (name, getter) in batch_candidates
        ids = [getter(p) for p in profiles]
        if length(unique(ids)) > 1
            @argcheck !is3D || name !== :z "3D k-space with more than one slice (multi-slab 3D) is not supported; filter raw.profiles and construct CartesianAcquisitionInfo slab-by-slab"
            map, uids = _compact_index_map(ids)
            push!(batch_names, name)
            push!(batch_maps, map)
            push!(batch_getters, getter)
            push!(batch_sizes, length(uids))
        end
    end

    kx_count = length(rows)
    ky_count = length(ky_uids)
    kz_count = is3D ? length(kz_uids) : 1
    fourier_size = is3D ? (kx_count, ky_count, kz_count) : (kx_count, ky_count)
    ksp = zeros(T, fourier_size..., ncoil, batch_sizes...)

    # The profile that filled each k-space line. Two profiles on one line would leave only the
    # last one in the array, so that is an error rather than a silent overwrite.
    owner = zeros(Int, ky_count, kz_count, batch_sizes...)
    for (n, p) in enumerate(profiles)
        ky_idx = ky_map[Int(p.head.idx.kspace_encode_step_1)]
        kz_idx = is3D ? kz_map[Int(p.head.idx.kspace_encode_step_2)] : 1
        batch_idx = ntuple(j -> batch_maps[j][batch_getters[j](p)], length(batch_names))
        previous = owner[ky_idx, kz_idx, batch_idx...]
        previous == 0 || _duplicate_line_error(profiles[previous], previous, p, n, batch_names)
        owner[ky_idx, kz_idx, batch_idx...] = n
        data = @view p.data[rows, :]
        if is3D
            @views ksp[:, ky_idx, kz_idx, :, batch_idx...] .= data
        else
            @views ksp[:, ky_idx, :, batch_idx...] .= data
        end
    end

    fourier_names = is3D ? (:kx, :ky, :kz) : (:kx, :ky)
    dimnames_full = (fourier_names..., :coil, batch_names...)
    kspace_data = NamedDimsArray{dimnames_full}(ksp)

    subsampling = is3D ? (kx_sub, ky_sub, kz_sub) : (kx_sub, ky_sub)
    if all(s -> s isa Colon, subsampling)
        subsampling = nothing
    end

    image_size = is3D ? (nkx, nky, nkz) : (nkx, nky)
    return CartesianAcquisitionInfo(
        kspace_data;
        is3D,
        image_size,
        header = _raw_header(raw, profiles, image_size),
        sensitivity_maps,
        subsampling,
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
# the spiral interleaves, radial spokes, EPI shots. Every batch must hold the same number of
# profiles. When the trajectory (or the density compensation) differs between batches, as in a
# golden-angle cine, the batch axes from the first one along which it changes to the last are kept
# on it as frame axes: `(:coord, :sample, :readout, :time)` for a per-frame trajectory.
#
# A dynamic series whose frames are *not* separated by one of the ISMRMRD counters (again USC
# Speech, which increments `repetition` per profile rather than per frame) arrives as one long
# readout axis: split it into frames yourself if you want one image per frame.
function _noncartesian_acquisition_info(raw::RawAcquisitionData; sensitivity_maps = nothing)
    profiles = _image_profiles(raw)

    enc = Int.(raw.params["encodedSize"])
    lim2 = get(raw.params, "enc_lim_kspace_encoding_step_2", Limit(0, 0, 0))::Limit
    is3D = lim2.maximum > lim2.minimum
    D = is3D ? 3 : 2
    image_size = is3D ? (enc[1], enc[2], enc[3]) : (enc[1], enc[2])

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
    # weighting (this is what USC Speech's third row is: 0 at the centre of k-space, 1 at the
    # edge), not a kz coordinate — a 2D acquisition has no kz to store.
    dcf_row = traj_dims > D ? D + 1 : nothing

    # Only counters that vary become batch dimensions, and `repetition` only when it is not a
    # per-profile running index: an exporter that numbers every profile with its own repetition
    # counts profiles, not repetitions, and turning that into a batch dimension would give one
    # readout per "frame". Any other counter that is distinct in every profile is a real
    # dimension (a single-shot multi-slice acquisition has one profile per slice).
    batch_candidates = (
        (_SLICE_AXIS, p -> Int(p.head.idx.slice)),
        (:contrast, p -> Int(p.head.idx.contrast)),
        (:time, p -> Int(p.head.idx.phase)),
        (:repetition, p -> Int(p.head.idx.repetition)),
        (:set, p -> Int(p.head.idx.set)),
        (:average, p -> Int(p.head.idx.average)),
    )
    batch_names = Symbol[]
    batch_maps = Dict{Int, Int}[]
    batch_getters = Function[]
    batch_sizes = Int[]
    for (name, getter) in batch_candidates
        ids = [getter(p) for p in profiles]
        nuniq = length(unique(ids))
        nuniq == 1 && continue
        name === :repetition && nuniq == length(profiles) && continue
        map, uids = _compact_index_map(ids)
        push!(batch_names, name)
        push!(batch_maps, map)
        push!(batch_getters, getter)
        push!(batch_sizes, length(uids))
    end

    batch_index(p) = ntuple(j -> batch_maps[j][batch_getters[j](p)], length(batch_names))
    counts = zeros(Int, batch_sizes...)
    for p in profiles
        counts[batch_index(p)...] += 1
    end
    nreadout = first(counts)
    @argcheck all(==(nreadout), counts) "the batches over $(batch_names) hold differing numbers of profiles (between $(minimum(counts)) and $(maximum(counts))); assemble manually"

    T = eltype(p1.data)
    R = real(T)
    nsamp = length(rows)
    ksp = zeros(T, nsamp, nreadout, ncoil, batch_sizes...)
    traj = zeros(R, D, nsamp, nreadout, batch_sizes...)
    dcf = dcf_row === nothing ? nothing : zeros(R, nsamp, nreadout, batch_sizes...)

    fill!(counts, 0)
    for p in profiles
        batch_idx = batch_index(p)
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

    return NonCartesianAcquisitionInfo(
        kspace_data;
        trajectory,
        dcf = dcf_named,
        sensitivity_maps,
        image_size,
        header = _raw_header(raw, profiles, image_size),
    )
end
