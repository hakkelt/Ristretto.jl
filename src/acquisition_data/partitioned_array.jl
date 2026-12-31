"""
    PartitionedArray(parts; ragged_dim, dimnames = nothing)

Per-frame arrays whose frames hold different numbers of samples, kept as one array per frame:
k-space data, and for a non-Cartesian acquisition also its trajectory and density compensation.
`parts[t]` is frame `t`. Every part must have the same element type, the same number of
dimensions and the same size along every dimension except `ragged_dim`. The partition itself is
one more dimension after those of the parts (the frame axis, `:time` in the usual layout), so
`dimnames`, when given, names the part dimensions plus the partition dimension; parts that are not
`NamedDimsArray`s are wrapped with the part names.

It is not an `AbstractArray`: `size(p)` and `size(p, ragged_dim)` throw, while `size(p, d)` along
any other dimension, `eltype`, `ndims` and `length` (the total sample count) work. Read the parts
with `parts`, `nparts` and `ragged_dim`, and test for the layout with [`is_partitioned`](@ref).
[`reconstruct`](@ref) of a partitioned acquisition returns an ordinary dense image.

See [`CartesianAcquisitionInfo`](@ref) and [`NonCartesianAcquisitionInfo`](@ref) for the
layouts they accept.

# Examples

```julia
# Two frames of 2D k-space: 5 and 7 of 32 phase-encode lines, 4 coils
lines1 = falses(32); lines1[1:2:10] .= true
lines2 = falses(32); lines2[1:2:14] .= true
ksp = PartitionedArray([rand(ComplexF32, 32, 5, 4), rand(ComplexF32, 32, 7, 4)]; ragged_dim = 2)
acq = AcquisitionInfo(ksp; subsampling = [(:, lines1), (:, lines2)], image_size = (32, 32))
```
"""
struct PartitionedArray{T, N, A <: AbstractArray{T}, D}
    parts::Vector{A}
    ragged_dim::Int
    dimnames::D

    function PartitionedArray(parts::Vector{A}, ragged_dim::Integer, names::D) where {T, A <: AbstractArray{T}, D}
        @argcheck !isempty(parts) "PartitionedArray needs at least one part"
        M = ndims(first(parts))
        @argcheck all(p -> ndims(p) == M, parts) "every part must have the same number of dimensions"
        foreach(p -> _check_one_based("every part", p), parts)
        @argcheck 1 <= ragged_dim <= M "ragged_dim ($ragged_dim) out of range for $(M)-dimensional parts"
        ref = size(first(parts))
        for p in parts
            for d in 1:M
                d == ragged_dim && continue
                @argcheck size(p, d) == ref[d] "parts may differ only along the ragged dimension ($ragged_dim); got sizes $(size(p)) and $ref"
            end
        end
        if !isnothing(names)
            @argcheck length(names) == M + 1 "dimnames must name the $(M) part dimensions plus the partition dimension"
        end
        return new{T, M + 1, A, D}(parts, ragged_dim, names)
    end
end

function PartitionedArray(parts::AbstractVector; ragged_dim::Integer, dimnames = nothing)
    parts = collect(parts)
    if !isnothing(dimnames)
        # Each part carries the part-dimension names, so a task-splitting slice of a partitioned
        # acquisition is an ordinary `NamedDimsArray` and every downstream path sees exactly what
        # it would have seen from a dense acquisition.
        part_names = Tuple(dimnames[1:(end - 1)])
        parts = map(part -> part isa NamedDimsArray ? part : NamedDimsArray{part_names}(part), parts)
        for part in parts
            @argcheck NamedDims.dimnames(part) == part_names "part dimnames $(NamedDims.dimnames(part)) do not match the leading dimnames $(part_names)"
        end
    end
    return PartitionedArray(parts, ragged_dim, dimnames)
end
PartitionedArray(parts::Tuple; kwargs...) = PartitionedArray(collect(parts); kwargs...)
# The forward model's output is an `ArrayPartition`; this is how a simulated measurement becomes
# the `kspace_data` of an acquisition again.
PartitionedArray(parts::ArrayPartition; kwargs...) = PartitionedArray(collect(parts.x); kwargs...)

"""
    is_partitioned(x) -> Bool

Whether `x` is k-space held one frame at a time ([`PartitionedArray`](@ref)) rather than as a
single dense array.
"""
is_partitioned(::PartitionedArray) = true
is_partitioned(::Any) = false

"""
    parts(p::PartitionedArray) -> Vector

The per-frame arrays of `p`, in frame order. The vector is `p`'s own, not a copy.
"""
parts(p::PartitionedArray) = p.parts

"""
    nparts(p::PartitionedArray) -> Int

The number of parts (frames) of `p`, which is also `size(p, ndims(p))`.
"""
nparts(p::PartitionedArray) = length(p.parts)

"""
    ragged_dim(p::PartitionedArray) -> Int

The dimension of the parts along which their sizes differ.
"""
ragged_dim(p::PartitionedArray) = p.ragged_dim

Base.eltype(::PartitionedArray{T}) where {T} = T
Base.ndims(::PartitionedArray{T, N}) where {T, N} = N
Base.length(p::PartitionedArray) = sum(length, p.parts)
Base.similar(p::PartitionedArray) = PartitionedArray(map(similar, p.parts), p.ragged_dim, p.dimnames)

NamedDims.dimnames(p::PartitionedArray) =
    isnothing(p.dimnames) ?
    throw(ArgumentError("this PartitionedArray carries no dimension names")) : p.dimnames
NamedDims.dimnames(p::PartitionedArray, d::Integer) = dimnames(p)[d]

# Whether k-space carries dimension names, in either layout: a `PartitionedArray` can be named
# too, and skipping its name checks would let a mislabelled acquisition through.
_has_dimnames(ksp) = ksp isa NamedDimsArray
_has_dimnames(p::PartitionedArray) = !isnothing(p.dimnames)

# `size(ksp)[start:end]`, but asking one dimension at a time so it also works on a partitioned
# k-space. The trailing dimensions of an acquisition — coil, slice, frame — are never the ragged
# one, which is why this is well defined for both layouts.
_ksp_trailing_size(ksp, start::Int) =
    ntuple(i -> size(ksp, start + i - 1), max(ndims(ksp) - start + 1, 0))

# The k-space layout as task splitting records it: sizes where there are sizes, a `Colon` where the
# axis is ragged. Task splitting only ever indexes the batch dimensions, which are never ragged.
_ksp_plan_size(ksp) = size(ksp)
_ksp_plan_size(p::PartitionedArray) = _partition_shape(p)

# The task-splitting slices of a k-space, in the order `CartesianIndices` over the batch dimensions
# visits them (first dimension fastest). Split over the partition dimension, a partitioned k-space gives
# ordinary dense arrays; split over other batch dimensions only, every slice is partitioned again.
_ksp_eachslice(ksp, dims::Tuple) = eachslice(ksp; dims)
function _ksp_eachslice(p::PartitionedArray, dims::Tuple)
    N = ndims(p)
    if N ∉ dims
        names = isnothing(p.dimnames) ? nothing : Tuple(n for (d, n) in pairs(p.dimnames) if d ∉ dims)
        slices = map(part -> collect(eachslice(part; dims)), parts(p))
        # Copied, one slice at a time: the operators on an `ArrayPartition` do not take views.
        return (PartitionedArray([copy(s[I]) for s in slices], ragged_dim(p), names) for I in eachindex(first(slices)))
    end
    inner = filter(!=(N), dims)
    isempty(inner) && return parts(p)
    return [slice for part in parts(p) for slice in eachslice(part; dims = inner)]
end

# `size` along any dimension but the ragged one is well defined and is what the encoding and
# task-splitting code actually asks for (coil count, frame count, the non-ragged sample axes).
# Along the ragged dimension there is no single answer, so asking is a bug in the caller.
function Base.size(p::PartitionedArray{T, N}, d::Integer) where {T, N}
    d == N && return length(p.parts)
    d > N && return 1
    d == p.ragged_dim && throw(
        ArgumentError(
            "dimension $d of this k-space is ragged (per-frame sample counts $(map(q -> size(q, p.ragged_dim), p.parts))), so it has no single size"
        )
    )
    return size(first(p.parts), d)
end

Base.size(p::PartitionedArray) = throw(
    ArgumentError(
        "PartitionedArray has no dense size: dimension $(p.ragged_dim) is ragged. Ask for `size(ksp, d)` of a non-ragged dimension, or use `parts(ksp)`."
    )
)

# The sizes that *are* shared, with the ragged axis left out — the honest summary of the layout.
function _partition_shape(p::PartitionedArray{T, N}) where {T, N}
    return ntuple(d -> d == p.ragged_dim ? (:) : size(p, d), N)
end

"""
    to_array_partition(p::PartitionedArray) -> ArrayPartition

The solver-facing storage: the same data as a `RecursiveArrayTools.ArrayPartition`, which is what
the `VCAT` of per-frame `GetIndex` operators produces and consumes.
"""
to_array_partition(p::PartitionedArray) = ArrayPartition(map(unname, p.parts)...)

# The measurement in the form the operators and the solver take it: an ordinary array when k-space
# is dense, the `ArrayPartition` the `VCAT` of per-frame `GetIndex`es produces when it is not.
_measurement(ksp) = ksp
_measurement(p::PartitionedArray) = to_array_partition(p)

"""
    _reject_partitioned(ksp, what)

Throw a clear error when `what` is handed k-space held one frame at a time.

Most preprocessing and analysis paths index `kspace_data` as a rectangle. A silent wrong answer is
the failure mode to avoid, so anything that has not been made partition-aware says so outright
instead of producing a plausible-looking image from the wrong samples.
"""
function _reject_partitioned(ksp, what::AbstractString)
    ksp isa PartitionedArray && throw(
        ArgumentError(
            "$what is not supported for partitioned k-space (frames selecting different numbers of samples). Reconstruct the frames whose sample counts agree as one dense acquisition, or apply $what per frame via `parts(kspace_data)`."
        )
    )
    return nothing
end

# The parts as one dense array, concatenated along the ragged dimension, with the part names.
_concatenate_parts(p::PartitionedArray) =
    _rewrap_like(first(parts(p)), cat(map(unname, parts(p))...; dims = ragged_dim(p)))

# `ksp ./ scale`, in either layout.
_scale_kspace(ksp, scale) = ksp ./ scale
_scale_kspace(p::PartitionedArray, scale) =
    PartitionedArray(map(part -> part ./ scale, p.parts), p.ragged_dim, p.dimnames)

function Base.show(io::IO, p::PartitionedArray{T, N}) where {T, N}
    counts = join(map(q -> size(q, p.ragged_dim), p.parts), ",")
    shape = map(s -> s === (:) ? "{$counts}" : string(s), _partition_shape(p))
    labels = isnothing(p.dimnames) ? shape : ["$n: $s" for (n, s) in zip(p.dimnames, shape)]
    return print(io, "PartitionedArray{$T}<", join(labels, ", "), ">")
end

NamedDims.unname(p::PartitionedArray) =
    isnothing(p.dimnames) ? p : PartitionedArray(map(unname, p.parts), p.ragged_dim, nothing)
