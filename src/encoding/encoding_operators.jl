"""
    get_encoding_operator(info::AcquisitionInfo; threaded = true)
    get_encoding_operator(info::NonCartesianAcquisitionInfo; threaded = true, reltol = DEFAULT_NFFT_RELTOL)
    get_encoding_operator(ksp; is3D, sensitivity_maps = nothing, image_size = nothing, subsampling = nothing, threaded = true)
    get_encoding_operator(ksp::NamedDimsArray; sensitivity_maps = nothing, image_size = nothing, subsampling = nothing, threaded = true)

Build the encoding operator `𝒜` of an acquisition: the Fourier operator (subsampled when the
acquisition has a subsampling pattern) composed with the sensitivity map operator, `𝒜 = ℱ 𝒮`, or
`ℱ` alone when there are no sensitivity maps.

The k-space methods build a Cartesian acquisition from their arguments; `is3D` is required for a
plain array and inferred from `:kz` for a `NamedDimsArray`. Named k-space gives a named operator
(a `NamedDimsOp`).

# Keywords
- `threaded = true`: thread the construction and application of the operator.
- `reltol = DEFAULT_NFFT_RELTOL`: non-Cartesian only, the relative accuracy of the NFFT (see
  [`get_fourier_operator`](@ref)).

Throws an `ArgumentError` when `info` holds no k-space data.
"""
function get_encoding_operator(info::CartesianAcquisitionInfo; threaded::Bool = true)
    @argcheck !isnothing(info.kspace_data) "The provided CartesianAcquisitionInfo does not contain k-space data, which is required to build the encoding operator."
    fused = _coil_fused_encoding_operator(info; threaded)
    isnothing(fused) || return fused
    has_subs = !isnothing(info.subsampling)
    ℱ = has_subs ? get_subsampled_fourier_operator(info; threaded) : get_fourier_operator(info; threaded)
    return _compose_with_sensitivity(ℱ, info; threaded)
end

"""
    COIL_FUSED_MAX_VOXELS

Largest image, in voxels per frame, for which the Cartesian encoding operator is built coil-fused
(see `_coil_fused_encoding_operator`). The fused form parallelizes over coils only and relies on one
coil's working set fitting in a worker's cache; above this size the generic chain, whose batched FFT
uses every thread, is as fast or faster.
"""
const COIL_FUSED_MAX_VOXELS = 2^18

"""
    _coil_fused_encoding_operator(info::CartesianAcquisitionInfo; threaded)

The Cartesian multicoil encoding operator `𝒫 ℱ 𝒮` written as one batch over coils of the per-coil
operator `𝒫 ℱ diag(smaps[…, c])`, applied to the image broadcast over the coil axis; or `nothing`,
in which case the caller builds the generic chain. Both forms give bit-identical results; the fused
form opens one parallel region per apply instead of one per stage and keeps each coil's working set
in one worker's cache, at the cost of one FFT plan per coil.

Returns `nothing` unless the acquisition is on the host, has more than one coil and sensitivity maps
whose last axis is `:coil` and that every frame shares, has at most `COIL_FUSED_MAX_VOXELS` voxels per
frame, and `threaded` is set with `Threads.nthreads() > 1`: serially the fused form is no faster.
Axes after the coil axis in k-space (frames) are batched over by
`_frame_batched_coil_fused_operator`.

The batch uses `ThreadingStrategy.FIXED_OPERATOR`: each per-coil operator is built fresh and used by
exactly one batch item, so it needs neither the lock nor the per-thread copies of the other
strategies.
"""
function _coil_fused_encoding_operator(
        info::CartesianAcquisitionInfo; threaded::Bool
    )
    smaps = info.sensitivity_maps
    (threaded && !isnothing(smaps) && Threads.nthreads() > 1) || return nothing
    ksp = info.kspace_data
    _is_device(ksp) && return nothing
    image_size = info.image_size
    prod(image_size) <= COIL_FUSED_MAX_VOXELS || return nothing
    nd = length(image_size)
    ndims(smaps) == nd + 1 || return nothing
    _has_dimnames(smaps) && dimnames(smaps)[end] !== :coil && return nothing
    size(smaps, nd + 1) > 1 || return nothing
    _is_cartesian_storage(ksp) || return nothing
    nsample = _get_sample_dims_count(info)
    _has_dimnames(ksp) && dimnames(ksp)[nsample + 1] !== :coil && return nothing
    ndims(ksp) == nsample + 1 && return _coil_fused_frame_operator(info; threaded)
    return _frame_batched_coil_fused_operator(info, nsample; threaded)
end

"""
    _frame_batched_coil_fused_operator(info, nsample; threaded)

The coil-fused operator of an acquisition with axes after the coil axis (frames of a cine), one
per-frame coil-fused operator per trailing index, batched over them; or `nothing` when the frames do
not all have the same number of samples. Each frame's operator runs its coils serially, and the batch
over frames is the one parallel region. Building it costs one operator per frame and coil and one
FFT plan per frame.
"""
function _frame_batched_coil_fused_operator(
        info::CartesianAcquisitionInfo, nsample::Int; threaded::Bool
    )
    ksp = info.kspace_data
    frame_dims = Tuple((nsample + 2):ndims(ksp))
    frames = CartesianIndices(size(ksp)[collect(frame_dims)])
    coil_maps = _coil_maps(info)
    per_frame = map(zip(frames, _ksp_eachslice(ksp, frame_dims))) do (idx, ksp_frame)
        subsampling = slice_subsampling(info.subsampling, ksp, frame_dims, idx)
        frame_info = CartesianAcquisitionInfo(info; kspace_data = ksp_frame, subsampling)
        op = _coil_fused_frame_operator(frame_info; threaded = false, coil_maps)
        return unname(op)
    end
    codomain = size(first(per_frame), 1)
    all(op -> isequal(size(op, 1), codomain), per_frame) || return nothing
    nd = length(info.image_size)
    codomain_rank = length(size(first(per_frame), 1))
    nframe_dims = length(frame_dims)
    mask = (ntuple(_ -> :_, nd)..., ntuple(_ -> :s, nframe_dims)...) =>
        (ntuple(_ -> :_, codomain_rank)..., ntuple(_ -> :s, nframe_dims)...)
    op = BatchOp(
        reshape(per_frame, size(frames)), mask;
        threaded, threading_strategy = ThreadingStrategy.FIXED_OPERATOR,
    )
    _has_dimnames(ksp) || return op
    return NamedDimsOp{get_image_dims(info), dimnames(ksp)}(op)
end

"""
    _coil_fused_frame_operator(info; threaded, coil_maps = _coil_maps(info))

The coil-fused operator of an acquisition whose k-space ends with the coil axis, its batch over
coils threaded when `threaded` is. `coil_maps` holds one contiguous map per coil, which several
frames' operators may share, as they only read it.
"""
function _coil_fused_frame_operator(
        info::CartesianAcquisitionInfo; threaded::Bool,
        coil_maps = _coil_maps(info),
    )
    ksp = info.kspace_data
    image_size = info.image_size
    nd = length(image_size)
    ncoils = length(coil_maps)
    ksp_one_coil = ksp[ntuple(_ -> Colon(), ndims(ksp) - 1)..., 1]
    # A fresh Fourier operator per coil, never one shared object: each carries its own FFT plan
    # and scratch buffers, which is what makes the batch loop race-free without locking.
    single_coil_fourier() = unname(
        if isnothing(info.subsampling)
            ksp_one_coil isa NamedDimsArray ?
                get_fourier_operator(ksp_one_coil; threaded = false) :
                get_fourier_operator(ksp_one_coil; is3D = info.is3D, threaded = false)
        else
            get_subsampled_fourier_operator(
                ksp_one_coil, image_size, info.subsampling;
                threaded = false,
            )
        end
    )
    # A serial batch applies one coil at a time, so there its coils can share one.
    fourier = threaded ? single_coil_fourier : Returns(single_coil_fourier())
    per_coil = [fourier() * DiagOp(coil_maps[c]; threaded = false) for c in 1:ncoils]
    codomain_rank = length(size(first(per_coil), 1))
    mask = (ntuple(_ -> :_, nd)..., :s) => (ntuple(_ -> :_, codomain_rank)..., :s)
    𝒞 = BatchOp(
        per_coil, mask;
        threaded, threading_strategy = ThreadingStrategy.FIXED_OPERATOR,
    )
    ℬ = BroadCast(
        Eye(zeros(domain_type(first(per_coil)), image_size...)),
        (image_size..., ncoils); threaded,
    )
    op = 𝒞 * ℬ
    _has_dimnames(ksp) || return op
    return NamedDimsOp{get_image_dims(info), dimnames(ksp)}(op)
end

function _coil_maps(info::CartesianAcquisitionInfo)
    smaps = info.sensitivity_maps
    plain_smaps = unname(smaps)
    nd = length(info.image_size)
    return [copy(selectdim(plain_smaps, nd + 1, c)) for c in axes(plain_smaps, nd + 1)]
end

# `PartitionedArray` and friends do not have one array behind them, so `ksp[…, 1]` is not a
# single-coil k-space of the same kind and the fused form does not apply.
_is_cartesian_storage(::AbstractArray) = true
_is_cartesian_storage(::Any) = false

function get_encoding_operator(
        info::NonCartesianAcquisitionInfo;
        threaded::Bool = true,
        reltol::Real = DEFAULT_NFFT_RELTOL,
    )
    @argcheck !isnothing(info.kspace_data) "The provided NonCartesianAcquisitionInfo does not contain k-space data, which is required to build the encoding operator."
    ℱ = get_fourier_operator(info; threaded, reltol)
    return _compose_with_sensitivity(ℱ, info; threaded)
end

function _compose_with_sensitivity(ℱ, info::AcquisitionInfo; threaded::Bool)
    isnothing(info.sensitivity_maps) && return ℱ
    return ℱ * get_sensitivity_map_operator(info; threaded)
end

function _sensitivity_map_operator(info::AcquisitionInfo; threaded::Bool)
    smaps = info.sensitivity_maps
    # A named acquisition builds a named Fourier operator, and a plain sensitivity operator cannot
    # be composed with it. Plain maps are given the standard names instead — the layout the
    # positional branch below assumes anyway. (A Cartesian acquisition rejects this combination
    # when it is constructed; a non-Cartesian one, e.g. one `simulate_acquisition` gave named
    # k-space, accepts it.)
    if !(smaps isa NamedDimsArray) && _has_dimnames(info.kspace_data)
        smaps = NamedDimsArray{_standard_smaps_dimnames(ndims(smaps), info.is3D)}(smaps)
    end
    return if smaps isa NamedDimsArray && _has_dimnames(info.kspace_data)
        # Named maps only give named batch dimensions when the acquisition itself is named:
        # with unnamed k-space `get_image_dims` answers with integer positions, and building a
        # `NamedTuple` from those is a `TypeError`, not a useful error message. Fall through to
        # the positional branch instead, which is what the rest of the model uses in that case.
        image_size = get_image_size(info)
        image_dims = get_image_dims(info)
        # `smaps` has one more dimension than it consumes from the image domain (the :coil axis
        # isn't an image dimension), so the batch dims start right after `ndims(smaps) - 1` image
        # dims, not after `ndims(smaps)`.
        consumed = ndims(smaps) - 1
        batch_dims_size = image_size[(consumed + 1):end]
        batch_dim_names = image_dims[(consumed + 1):end]
        batch_dims = NamedTuple{batch_dim_names}(batch_dims_size)
        get_sensitivity_map_operator(smaps; batch_dims, threaded)
    else
        plain_smaps = unname(smaps)
        batch_dims = Tuple(get_image_size(info))[ndims(plain_smaps):end]
        get_sensitivity_map_operator(plain_smaps; is3D = info.is3D, batch_dims, threaded)
    end
end

# The dimension names sensitivity maps carry by convention: `(:x, :y, :z, :coil)` in 3D,
# `(:x, :y, :coil)` for one 2D slice and `(:x, :y, :coil, :z)` for a 2D multislice stack.
function _standard_smaps_dimnames(nd::Int, is3D::Bool)
    is3D && return (:x, :y, :z, :coil)
    nd == 3 && return (:x, :y, :coil)
    nd == 4 && return (:x, :y, :coil, :z)
    throw(ArgumentError("sensitivity maps of a 2D acquisition have 3 or 4 dimensions, got $nd"))
end

function get_encoding_operator(
        ksp;
        is3D::Bool,
        sensitivity_maps = nothing,
        image_size = nothing,
        subsampling = nothing,
        threaded::Bool = true,
    )
    info = CartesianAcquisitionInfo(ksp; is3D, sensitivity_maps, image_size, subsampling)
    return get_encoding_operator(info; threaded)
end

function get_encoding_operator(
        ksp::NamedDimsArray;
        sensitivity_maps = nothing,
        image_size::Union{NTuple{2, Integer}, NTuple{3, Integer}, Nothing} = nothing,
        subsampling = nothing,
        threaded::Bool = true,
    )
    image_size = isnothing(image_size) ? nothing : map(Int, image_size)
    info = CartesianAcquisitionInfo(ksp; sensitivity_maps, image_size, subsampling)
    return get_encoding_operator(info; threaded)
end
