"""
    CoilCompression

Supertype of the coil compression methods accepted by [`compress_coils`](@ref) and
[`coil_compression_matrix`](@ref): [`SVDCompression`](@ref), [`GeometricCompression`](@ref). A new
method subtypes it and implements `coil_compression_matrix(method, data, n_virtual, coil_dim)`.
"""
abstract type CoilCompression end

"""
    _resolve_coil_dim(data, coil_dim; fallback) -> Int

Resolve the coil axis of `data`: an explicit `coil_dim` (a `Symbol` name or integer index), else
the `:coil` dimension of a `NamedDimsArray`, else `fallback` (by default the trailing-dims
convention: 4 if `ndims ≥ 4`, otherwise 3). Throws if the result is not a dimension of `data`.
"""
function _resolve_coil_dim(data::AbstractArray, coil_dim; fallback::Int = ndims(data) >= 4 ? 4 : 3)
    if !isnothing(coil_dim)
        c_idx = coil_dim isa Symbol ? findfirst(==(coil_dim), dimnames(data)) : coil_dim
        @argcheck !isnothing(c_idx) && 1 <= c_idx <= ndims(data) "Invalid coil dimension: coil_dim = $(repr(coil_dim)) is not a dimension of the $(ndims(data))-dimensional data$(data isa NamedDimsArray ? " $(dimnames(data))" : "")"
        return Int(c_idx)
    elseif data isa NamedDimsArray && :coil ∈ dimnames(data)
        return findfirst(==(:coil), dimnames(data))
    end
    @argcheck 1 <= fallback <= ndims(data) "Invalid coil dimension: the coil axis defaults to dimension $fallback, which the $(ndims(data))-dimensional data does not have; pass `coil_dim`"
    return fallback
end

"""
    _kspace_coil_dim(acq::AcquisitionInfo), _maps_coil_dim(acq::AcquisitionInfo)

The coil axis of an acquisition's k-space and of its sensitivity maps, as `_resolve_coil_dim`
accepts it: `:coil` for named data, else the position the acquisition's layout gives it. In
k-space the coil axis follows the sample axes, which a Cartesian subsampling mask can join (a 3D
k-space subsampled over ky-kz has its coils on dimension 3); in the maps it follows the spatial
image axes.
"""
function _kspace_coil_dim(acq::AcquisitionInfo)
    ksp = acq.kspace_data
    @argcheck !isnothing(ksp) "this acquisition carries no k-space data"
    position = _get_sample_dims_count(acq) + 1
    trailing = acq isa NonCartesianAcquisitionInfo ? _frame_dims(acq) : 0
    return _layout_coil_dim(ksp, position, ndims(ksp) >= position + trailing, "k-space")
end

function _maps_coil_dim(acq::AcquisitionInfo)
    maps = acq.sensitivity_maps
    position = length(acq.image_size) + 1
    return _layout_coil_dim(maps, position, ndims(maps) >= position, "sensitivity maps")
end

function _layout_coil_dim(data, position::Int, has_axis::Bool, what::AbstractString)
    if _has_dimnames(data)
        @argcheck :coil ∈ dimnames(data) "the acquisition's $what $(dimnames(data)) have no :coil dimension"
        return :coil
    end
    @argcheck has_axis "the acquisition's $what (size $(_ksp_plan_size(data))) have no coil axis: it would be dimension $position"
    return position
end

"""
    _front_perm(c_idx, n), _front_inv_perm(c_idx, n)

Permutation (and its inverse) that moves dimension `c_idx` of an `n`-dimensional array to the
front, leaving the relative order of the remaining dimensions unchanged.
"""
_front_perm(c_idx::Int, n::Int) = ntuple(i -> i == 1 ? c_idx : (i <= c_idx ? i - 1 : i), n)
_front_inv_perm(c_idx::Int, n::Int) = ntuple(i -> i == c_idx ? 1 : (i < c_idx ? i + 1 : i), n)

"""
    _trailing_perm(c_idx, n), _trailing_inv_perm(c_idx, n)

Permutation (and its inverse) that moves dimension `c_idx` of an `n`-dimensional array to the
trailing position, leaving the relative order of the remaining dimensions unchanged.
"""
_trailing_perm(c_idx::Int, n::Int) = ntuple(i -> i == n ? c_idx : (i >= c_idx ? i + 1 : i), n)
_trailing_inv_perm(c_idx::Int, n::Int) = ntuple(i -> i == c_idx ? n : (i >= c_idx ? i - 1 : i), n)

_rewrap_like(ref::AbstractArray, data::AbstractArray) =
    ref isa NamedDimsArray ? NamedDimsArray{dimnames(ref)}(data) : data

"""
    _apply_slicewise_compression(hybrid, C, c_idx) -> Array

Apply a per-readout-slice compression matrix `C` of size `(n_virtual, Nc, Nx)` to `hybrid`
(readout on dim 1, coils on `c_idx`), returning the compressed hybrid-space array.
"""
function _apply_slicewise_compression(hybrid::AbstractArray, C::AbstractArray, c_idx::Int)
    Nc = size(hybrid, c_idx)
    n_virtual = size(C, 1)
    Nx = size(hybrid, 1)

    slice_ndims = ndims(hybrid) - 1
    slice_c_idx = c_idx - 1
    perm_slice = _front_perm(slice_c_idx, slice_ndims)
    inv_perm_slice = _front_inv_perm(slice_c_idx, slice_ndims)

    out_size = ntuple(i -> i == c_idx ? n_virtual : size(hybrid, i), ndims(hybrid))
    out = zeros(eltype(hybrid), out_size)

    for ix in 1:Nx
        slice_data = selectdim(hybrid, 1, ix)
        flat_slice = reshape(permutedims(slice_data, perm_slice), Nc, :)
        comp_flat = C[:, :, ix] * flat_slice

        slice_sz = size(slice_data)
        perm_sz = ntuple(i -> i == 1 ? n_virtual : slice_sz[perm_slice[i]], slice_ndims)
        selectdim(out, 1, ix) .= permutedims(reshape(comp_flat, perm_sz), inv_perm_slice)
    end
    return out
end

"""
    SVDCompression <: CoilCompression

Principal component / SVD coil compression (Buehrer et al. 2007, Huang et al. 2008).
Transforms multi-coil arrays to a reduced number of virtual channels spanning the principal signal subspace.
"""
struct SVDCompression <: CoilCompression end

"""
    GeometricCompression <: CoilCompression

Geometric coil compression (Zhang et al. 2013): computes SVD compression along the readout axis
and aligns virtual coil bases across `x` via Procrustes rotation so the compressed channels vary smoothly.
"""
struct GeometricCompression <: CoilCompression end

# The `n` dominant left singular vectors of `flat` (coils × samples), as columns: the leading
# eigenvectors of the coil Gram matrix `flat flatᴴ`, which is formed where `flat` lives (one
# product, so a device array is never copied) and decomposed on the host in double precision.
# Each vector's phase is fixed, its largest entry real and positive, so that host and device
# storage give the same compression matrix.
function _dominant_coil_vectors(flat::AbstractMatrix, n::Int)
    T = eltype(flat)
    G = Array{T <: Complex ? ComplexF64 : Float64}(_to_host(flat * flat'))
    V = eigen(Hermitian(G)).vectors[:, end:-1:(end - n + 1)]
    for j in axes(V, 2)
        k = argmax(abs.(view(V, :, j)))
        V[:, j] .*= conj(V[k, j]) / abs(V[k, j])
    end
    return convert(Matrix{T}, V)
end

"""
    coil_compression_matrix(acq::AcquisitionInfo, n_virtual; method = SVDCompression())
    coil_compression_matrix(data, n_virtual; method = SVDCompression(), coil_dim = nothing)

Compute the matrix that compresses the coils of multi-coil k-space data to `n_virtual` channels,
without applying it. [`compress_coils`](@ref) applies it, to these data or to others acquired with
the same coil array (a calibration scan and the scan it calibrates, say).

The matrix has size `(n_virtual, n_coils)` for `SVDCompression`, and `(n_virtual, n_coils, n_readout)`,
one per readout position, for `GeometricCompression`.

For an acquisition the coil axis is the `:coil` dimension of named k-space, else the one that
follows the sample axes. For an array, `coil_dim` names or indexes it; by default it is the `:coil`
dimension of named data, else dimension 4 of data with four or more dimensions and dimension 3
otherwise. `n_virtual` must lie between 1 and the coil count.

`GeometricCompression` needs Cartesian k-space whose first axis is a fully sampled readout; a
non-Cartesian acquisition, or named data with a `:sample` axis, throws. When an acquisition stores
only a range of the encoded readout (an asymmetric echo), the matrices cover every encoded readout
position, fitted with zeros outside the stored range.

For a [`PartitionedArray`](@ref), as `data` or as the acquisition's k-space, the matrix is computed
from all frames together.
"""
function coil_compression_matrix(
        acq::AcquisitionInfo, n_virtual::Integer;
        method::CoilCompression = SVDCompression(),
    )
    _reject_noncartesian_gcc(acq, method)
    ksp = acq.kspace_data
    if method isa GeometricCompression
        # One matrix per position of the encoded readout, fitted with the unacquired positions zero.
        ksp = _on_encoded_readout(ksp, _readout_positions(acq), acq.image_size[1])
    end
    return coil_compression_matrix(ksp, n_virtual; method, coil_dim = _kspace_coil_dim(acq))
end

_reject_noncartesian_gcc(acq::AcquisitionInfo, method) =
    acq isa NonCartesianAcquisitionInfo && method isa GeometricCompression &&
    throw(ArgumentError("GeometricCompression compresses along a fully sampled Cartesian readout, which a non-Cartesian acquisition does not have; use SVDCompression"))

function coil_compression_matrix(
        data::AbstractArray, n_virtual::Integer;
        method::CoilCompression = SVDCompression(), coil_dim = nothing,
    )
    _check_one_based("data", data)
    c_idx = _resolve_coil_dim(data, coil_dim)
    Nc = size(data, c_idx)
    @argcheck 1 <= n_virtual <= Nc "n_virtual ($n_virtual) must be between 1 and coil count ($Nc)"
    return coil_compression_matrix(method, data, Int(n_virtual), c_idx)
end

function coil_compression_matrix(::SVDCompression, data::AbstractArray, n_virtual::Integer, c_idx::Integer)
    Nc = size(data, c_idx)
    flat_data = reshape(permutedims(unname(data), _front_perm(c_idx, ndims(data))), Nc, :)
    return Matrix(_dominant_coil_vectors(flat_data, n_virtual)') # (n_virtual, Nc)
end

function coil_compression_matrix(method::GeometricCompression, data::AbstractArray, n_virtual::Integer, c_idx::Integer)
    data isa NamedDimsArray && :sample ∈ dimnames(data) &&
        throw(ArgumentError("GeometricCompression compresses along a fully sampled Cartesian readout; data with a :sample axis $(dimnames(data)) are non-Cartesian, use SVDCompression"))
    # The per-readout spectra are formed on the host.
    raw = _adapt_any(Array, unname(data))
    Nc = size(raw, c_idx)
    Nx = size(raw, 1)
    hybrid = ifft(ifftshift(raw, 1), 1)

    C = zeros(eltype(raw), n_virtual, Nc, Nx)
    V_prev = nothing
    perm_slice = _front_perm(c_idx - 1, ndims(raw) - 1)

    for ix in 1:Nx
        flat_slice = reshape(permutedims(selectdim(hybrid, 1, ix), perm_slice), Nc, :)

        F = svd(flat_slice)
        V_cur = Matrix(F.U[:, 1:n_virtual])

        if !isnothing(V_prev)
            P = svd(V_prev' * V_cur)
            R = P.U * P.Vt
            V_cur = V_cur * R'
        end
        V_prev = V_cur
        C[:, :, ix] = Matrix(V_cur')
    end
    return C
end

"""
    coil_compression_matrix(method::CoilCompression, data::AbstractArray, n_virtual::Integer, coil_dim::Integer)

Compute the compression matrix of `method` for `data`, whose coil axis is dimension `coil_dim`:
the method a new [`CoilCompression`](@ref) subtype implements. `data` may be a `NamedDimsArray`
and may live on a device; `1 ≤ n_virtual ≤ size(data, coil_dim)` has been checked.

Return an `(n_virtual, n_coils)` matrix that [`compress_coils`](@ref) applies to every sample, or
an `(n_virtual, n_coils, n_readout)` array of one matrix per position along the first axis
(applied in the hybrid x-k space along it, as [`GeometricCompression`](@ref) does).
"""
coil_compression_matrix(method::CoilCompression, data, n_virtual, coil_dim) =
    throw(ArgumentError("$(typeof(method)) does not implement coil_compression_matrix(method, data, n_virtual, coil_dim)"))

"""
    compress_coils(acq::AcquisitionInfo, n_virtual::Integer; method = SVDCompression())
    compress_coils(data, n_virtual::Integer; method = SVDCompression(), coil_dim = nothing)
    compress_coils(acq::AcquisitionInfo, C::AbstractArray)
    compress_coils(data, C::AbstractArray; coil_dim = nothing, image_space = nothing)

Compress multi-coil data to `n_virtual` virtual channels and return the compressed acquisition (or
array). An acquisition's sensitivity maps and [`extra_profiles`](@ref) are compressed with the same
matrix; `data` may be an array or a [`PartitionedArray`](@ref), whose frames share one matrix.

With a channel count `n_virtual` the matrix is computed from the k-space by `method`
([`SVDCompression`](@ref) or [`GeometricCompression`](@ref)). With a matrix `C` from
[`coil_compression_matrix`](@ref) that matrix is applied: `(n_virtual, n_coils)` for the whole data
set, `(n_virtual, n_coils, n_readout)` for one per readout position. The coil axis is found as in
`coil_compression_matrix`; in sensitivity maps it is the axis after the spatial ones.

A per-readout matrix acts along the readout in hybrid space: k-space is inverse-transformed along
it first, image-space data (sensitivity maps, taken to be centered along the readout) is not.
`image_space` says which `data` is; by default it is `true` for names containing `:x` and `false`
for `:kx`, and other names or an unnamed array throw. Per-readout compression is Cartesian only. It
applies to an extra profile group only when the group samples the k-space readout (same sample
count, and same center sample and dwell time where both record them); any other group throws, and
must be removed first or compressed with `SVDCompression`.

# Examples
```julia
using Random
Random.seed!(0)
ksp = NamedDimsArray{(:kx, :ky, :coil)}(rand(ComplexF32, 32, 32, 8))
acq = AcquisitionInfo(ksp)
compressed = compress_coils(acq, 4)                        # compute and apply

C = coil_compression_matrix(acq, 4; method = GeometricCompression())   # compute once ...
compressed = compress_coils(acq, C)                        # ... apply, here or to another scan
```
"""
function compress_coils(
        acq::AcquisitionInfo, n_virtual::Integer;
        method::CoilCompression = SVDCompression(),
    )
    return compress_coils(acq, coil_compression_matrix(acq, n_virtual; method))
end

# The matrix is computed from k-space, so the data it is applied to here is k-space.
function compress_coils(
        data::Union{AbstractArray, PartitionedArray}, n_virtual::Integer;
        method::CoilCompression = SVDCompression(), coil_dim = nothing,
    )
    C = coil_compression_matrix(data, n_virtual; method, coil_dim)
    return compress_coils(data, C; coil_dim, image_space = false)
end

function compress_coils(acq::AcquisitionInfo, C::AbstractArray)
    per_readout = ndims(C) == 3
    per_readout && _reject_noncartesian_gcc(acq, GeometricCompression())
    compressed_ksp = if per_readout
        _compress_stored_readout(acq.kspace_data, C, _readout_positions(acq); coil_dim = _kspace_coil_dim(acq))
    else
        compress_coils(acq.kspace_data, C; coil_dim = _kspace_coil_dim(acq))
    end
    compressed_sens = if isnothing(acq.sensitivity_maps)
        nothing
    else
        compress_coils(acq.sensitivity_maps, C; coil_dim = _maps_coil_dim(acq), image_space = true)
    end
    extra = ProfileGroup[_compress_group(acq, g, C) for g in acq.extra_profiles]
    return AcquisitionInfo(acq; kspace_data = compressed_ksp, sensitivity_maps = compressed_sens, extra_profiles = extra)
end

_compress_group(acq, g::ProfileGroup, C::AbstractMatrix) = _with_samples(g, compress_coils(g.samples, C; coil_dim = 2))

# A per-readout matrix belongs to a position along the k-space readout, so it applies to a group
# only when the group samples that same readout: as many samples, the k-space center at the same
# sample, and the same dwell time. The center and the dwell time are compared where both sides
# record them.
function _compress_group(acq, g::ProfileGroup, C::AbstractArray)
    positions = _readout_positions(acq)
    nx = length(positions)
    center = _readout_center(acq)
    dwell = get(header(acq), :sample_time_us, nothing)
    matches = size(g.samples, 1) == nx &&
        (isnothing(center) || isnothing(g.center_sample) || g.center_sample == center) &&
        (isnothing(dwell) || isnothing(g.sample_time_us) || isapprox(g.sample_time_us, dwell; rtol = 1.0e-6))
    if !matches
        describe(n, c, d) = "$n samples" * (isnothing(c) ? "" : ", center sample $c") * (isnothing(d) ? "" : ", dwell time $d µs")
        throw(
            ArgumentError(
                "GeometricCompression has one compression matrix per readout position, and the extra profiles " *
                    "of kind :$(g.kind) ($(describe(size(g.samples, 1), g.center_sample, g.sample_time_us))) do not " *
                    "sample the readout of the k-space ($(describe(nx, center, dwell))). Compress with " *
                    "SVDCompression(), or remove the group first: " *
                    "AcquisitionInfo(acq; extra_profiles = filter(g -> g.kind !== :$(g.kind), extra_profiles(acq)))."
            )
        )
    end
    return _with_samples(g, _compress_stored_readout(g.samples, C, positions; coil_dim = 2))
end

# The positions of the stored k-space readout in the encoded one, to which the matrices of a
# per-readout compression belong: all of them, or the range the subsampling of the first axis gives.
function _readout_positions(acq::CartesianAcquisitionInfo)
    nkx = acq.image_size[1]
    spec = _readout_spec(acq.subsampling)
    spec isa Colon && return 1:nkx
    spec isa AbstractUnitRange && return UnitRange{Int}(spec)
    what = isnothing(spec) ? "differs between the frames" : "is a $(summary(spec))"
    throw(ArgumentError("GeometricCompression needs the k-space readout stored whole or as one contiguous range of the encoded readout, but the subsampling of the first k-space axis $what; use SVDCompression"))
end

# `data` with its readout (first axis), stored at `positions` of an `nkx`-sample encoded readout,
# placed there with zeros around it.
function _on_encoded_readout(data::AbstractArray, positions, nkx)
    positions == 1:nkx && return data
    raw = _adapt_any(Array, unname(data))
    full = zeros(eltype(raw), (Int(nkx), Base.tail(size(raw))...))
    selectdim(full, 1, positions) .= raw
    return data isa NamedDimsArray ? NamedDimsArray{dimnames(data)}(full) : full
end
function _on_encoded_readout(data::PartitionedArray, positions, nkx)
    positions == 1:nkx && return data
    return PartitionedArray(map(p -> _on_encoded_readout(p, positions, nkx), parts(data)), ragged_dim(data), data.dimnames)
end

# Per-readout compression of k-space whose readout is stored at `positions` of the encoded readout
# the matrices `C` belong to: compressed on the encoded readout, zero where nothing was acquired,
# and cut back to the stored positions.
function _compress_stored_readout(data, C, positions; coil_dim)
    nkx = size(C, 3)
    positions == 1:nkx && return compress_coils(data, C; coil_dim, image_space = false)
    data isa PartitionedArray && return PartitionedArray(
        map(p -> _compress_stored_readout(p, C, positions; coil_dim), parts(data)), ragged_dim(data), data.dimnames
    )
    comp = compress_coils(_on_encoded_readout(data, positions, nkx), C; coil_dim, image_space = false)
    cut = copy(selectdim(unname(comp), 1, positions))
    return _to_storage_of(data, data isa NamedDimsArray ? NamedDimsArray{dimnames(data)}(cut) : cut)
end

# The 0-based sample of the k-space readout at the k-space center, when the subsampling says where
# the stored readout lies in the encoded one.
function _readout_center(acq::CartesianAcquisitionInfo)
    nkx = acq.image_size[1]
    spec = _readout_spec(acq.subsampling)
    spec isa Colon && return nkx ÷ 2
    spec isa AbstractUnitRange && return nkx ÷ 2 + 1 - first(spec)
    return nothing
end

# The subsampling of the first k-space axis, the readout: from the one spec, or from the specs of
# every frame when they agree; `nothing` when they differ.
_readout_spec(::Nothing) = Colon()
function _readout_spec(subsampling)
    spec = first(_normalize_subsampling(subsampling))
    spec isa Tuple || return spec
    specs = unique(first(_normalize_subsampling(s)) for s in subsampling)
    return length(specs) == 1 ? only(specs) : nothing
end
_readout_center(acq) = nothing

function compress_coils(data::AbstractArray, C::AbstractMatrix; coil_dim = nothing, image_space = nothing)
    _check_one_based("data", data)
    _check_one_based("the compression matrix", C)
    c_idx = _resolve_coil_dim(data, coil_dim)

    Nc = size(data, c_idx)
    n_virtual = size(C, 1)
    @argcheck size(C, 2) == Nc "Compression matrix columns ($(size(C, 2))) must match coil count ($Nc)"

    perm = _front_perm(c_idx, ndims(data))
    inv_perm = _front_inv_perm(c_idx, ndims(data))

    perm_data = permutedims(unname(data), perm)
    flat_data = reshape(perm_data, Nc, :)
    comp_flat = _to_storage_of(data, C) * flat_data

    out_perm_size = ntuple(i -> i == 1 ? n_virtual : size(perm_data, i), ndims(data))
    comp_perm = reshape(comp_flat, out_perm_size)
    comp_data = permutedims(comp_perm, inv_perm)

    return _rewrap_like(data, comp_data)
end

function compress_coils(data::AbstractArray, C::AbstractArray; coil_dim = nothing, image_space = nothing)
    _check_one_based("data", data)
    _check_one_based("the compression matrix", C)
    @argcheck ndims(C) == 3 "the compression matrix must have 2 dimensions (n_virtual, n_coils) or 3 (n_virtual, n_coils, n_readout), got $(ndims(C))"
    # Device data is compressed slice-wise on the host and moved back.
    if _is_device(data)
        return _to_storage_of(data, compress_coils(_adapt_any(Array, data), _to_host(C); coil_dim, image_space))
    end
    c_idx = _resolve_coil_dim(data, coil_dim)

    Nc = size(data, c_idx)
    Nx = size(data, 1)
    @argcheck size(C, 2) == Nc "Compression matrix columns ($(size(C, 2))) must match coil count ($Nc)"
    @argcheck size(C, 3) == Nx "Compression matrix readout dimension ($(size(C, 3))) must match data readout dimension ($Nx)"

    raw = unname(data)
    is_image_space = _is_image_space(data, image_space)

    hybrid = is_image_space ? raw : ifft(ifftshift(raw, 1), 1)
    # Entry `i` of the matrices belongs to readout position `i` of the hybrid space, which is in FFT
    # order; image-space data is centered along x, so it takes them `fftshift`ed.
    comp_hybrid = _apply_slicewise_compression(hybrid, is_image_space ? fftshift(C, 3) : C, c_idx)
    comp_data = is_image_space ? comp_hybrid : fftshift(fft(comp_hybrid, 1), 1)

    return _rewrap_like(data, comp_data)
end

# Whether `data` is in image space (sensitivity maps) or k-space. Per-readout matrices act along the
# readout in the hybrid (x, ky, kz) space, so k-space is first transformed along its first axis and
# image-space data is not. Named data says which it is through `:x` or `:kx`; plain arrays must be
# told.
function _is_image_space(data, image_space)
    image_space isa Bool && return image_space
    if data isa NamedDimsArray
        names = dimnames(data)
        :x ∈ names && return true
        :kx ∈ names && return false
        :sample ∈ names && throw(ArgumentError("a per-readout compression matrix acts along a fully sampled Cartesian readout (:kx); data with a :sample axis $names are non-Cartesian, compress them with a single (n_virtual, n_coils) matrix"))
        throw(ArgumentError("a per-readout compression matrix acts on k-space and on image-space data differently, and the dimension names $names contain neither :x nor :kx; pass `image_space = true` (sensitivity maps) or `image_space = false` (k-space)"))
    end
    throw(ArgumentError("a per-readout compression matrix acts on k-space and on image-space data differently, and an unnamed array does not say which it is; pass `image_space = true` (sensitivity maps) or `image_space = false` (k-space)"))
end

# Frames holding different numbers of samples (a `PartitionedArray`) are compressed with one matrix,
# computed from the frames concatenated along their ragged axis and applied to each frame.
function coil_compression_matrix(
        data::PartitionedArray, n_virtual::Integer;
        method::CoilCompression = SVDCompression(), coil_dim = nothing,
    )
    method isa GeometricCompression && ragged_dim(data) == 1 && throw(
        ArgumentError("GeometricCompression compresses along a fully sampled readout, the first k-space axis, which differs in length between the frames of this partitioned k-space; use SVDCompression")
    )
    return coil_compression_matrix(_concatenate_parts(data), n_virtual; method, coil_dim)
end

compress_coils(data::PartitionedArray, C::AbstractArray; coil_dim = nothing, image_space = nothing) =
    PartitionedArray(map(part -> compress_coils(part, C; coil_dim, image_space), parts(data)), ragged_dim(data), data.dimnames)
