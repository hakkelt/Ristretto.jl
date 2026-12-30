# Threaded 2-D and 3-D filter-bank DWT.
#
# The same algorithm as Wavelets.jl's `_dwt!` for an `OrthoFilter` (`Transforms/transforms_filter.jl`),
# and built from its per-line kernels, so the result is identical to `dwt!`/`idwt!` bit for bit.
# Each level transforms every line along one dimension, then along the next; the lines of one
# such stage are disjoint, so a stage is split across threads, each with its own scratch
# vectors, and the stages run one after another.
#
# The closures handed to `_foreach_line_block` capture the level's sizes, so these are assigned once
# per level: a captured variable that is reassigned is boxed, and every use of it is then dynamic.

const _TF = Wavelets.Transforms

# Fewest elements a thread is given in one stage. A transform has two (2-D) or three (3-D) stages
# per level, and a level of a 2-D (3-D) transform has a quarter (an eighth) of the elements of the
# level above it, so without a minimum the coarse levels cost more to start than to compute.
# Swept over 2^11 to 2^14 with Wavelets.jl's SIMD filter kernels, ComplexF32, db2, at 2 to 16
# threads (EPYC 7763), over transforms at or above `threading_threshold(WaveletOp)`: 2^12 is the
# fastest or close to it at 256², and the choice makes little difference for larger transforms.
const _MIN_BLOCK_ELEMENTS = 2^12

# Split lines `1:nlines`, each covering `linelen` elements, into at most one contiguous block per
# thread, of at least `_MIN_BLOCK_ELEMENTS` elements, and call `f(first_line, count, si, tmp)` on
# each. A stage of one block, as on the coarse levels, runs on the calling task.
function _foreach_line_block(f::F, nlines::Int, linelen::Int, ::Type{T}, filtlen::Int, buflen::Int) where {F, T}
    nblocks = clamp(div(nlines * linelen, _MIN_BLOCK_ELEMENTS), 1, min(Threads.nthreads(), nlines))
    if nblocks == 1
        _line_block(f, 1, nlines, T, filtlen, buflen)
        return nothing
    end
    @budgeted_threads for b in 1:nblocks
        _line_block(f, div((b - 1) * nlines, nblocks) + 1, div(b * nlines, nblocks), T, filtlen, buflen)
    end
    return nothing
end

# Lines `lo:hi` with scratch of their own. The kernels reach `tmp` through `unsafe_vectorslice`, a
# pointer wrap that does not keep it alive, so the scratch is rooted for the duration of the call.
function _line_block(f::F, lo::Int, hi::Int, ::Type{T}, filtlen::Int, buflen::Int) where {F, T}
    si = Vector{T}(undef, filtlen - 1)
    tmp = Vector{T}(undef, buflen)
    GC.@preserve si tmp f(lo, hi - lo + 1, si, tmp)
    return nothing
end

function _check_dwt_args(y, x, L)
    size(x) == size(y) || throw(DimensionMismatch("in and out array size must match"))
    0 <= L || throw(ArgumentError("L must be positive"))
    _TF.sufficientpoweroftwo(y, L) || throw(ArgumentError("size must have a sufficient power of 2 factor"))
    y === x && throw(ArgumentError("in array is out array"))
    return nothing
end

function _threaded_dwt!(
        y::StridedArray{<:Number, 2}, x::StridedArray{<:Number, 2}, filter::Wavelets.WT.OrthoFilter, L::Integer,
        fw::Bool,
    )
    _check_dwt_args(y, x, L)
    L == 0 && return copyto!(y, x)
    T = promote_type(eltype(x), eltype(y))
    scfilter, dcfilter = Wavelets.WT.makereverseqmfpair(filter, fw, T)
    m, n = size(x)
    flen = length(filter)
    buflen = max(n << 1, m)
    fw || copyto!(y, x)
    input = x
    for l in (fw ? (1:L) : (L:-1:1))
        msub, nsub = m >> (l - 1), n >> (l - 1)
        rows! = (src) -> _foreach_line_block(msub, nsub, T, flen, buflen) do lo, cnt, si, tmp
            _TF.dwt_transform_strided!(
                y, src, cnt, nsub, m, i -> _TF.row_idx(i + lo - 1, m),
                _TF.unsafe_vectorslice(tmp, 1, nsub), _TF.unsafe_vectorslice(tmp, nsub + 1, nsub),
                filter, fw, dcfilter, scfilter, si,
            )
        end
        cols! = (src) -> _foreach_line_block(nsub, msub, T, flen, buflen) do lo, cnt, si, tmp
            _TF.dwt_transform_cols!(
                y, src, msub, cnt, i -> _TF.col_idx(i + lo - 1, m),
                _TF.unsafe_vectorslice(tmp, 1, msub), filter, fw, dcfilter, scfilter, si,
            )
        end
        if fw
            rows!(input)
            input = y
            cols!(y)
        else
            cols!(input)
            input = y
            rows!(y)
        end
    end
    return y
end

function _threaded_dwt!(
        y::StridedArray{<:Number, 3}, x::StridedArray{<:Number, 3}, filter::Wavelets.WT.OrthoFilter, L::Integer,
        fw::Bool,
    )
    _check_dwt_args(y, x, L)
    L == 0 && return copyto!(y, x)
    T = promote_type(eltype(x), eltype(y))
    scfilter, dcfilter = Wavelets.WT.makereverseqmfpair(filter, fw, T)
    m, n, d = size(x)
    flen = length(filter)
    buflen = max(m, n << 1, d << 1)
    fw || copyto!(y, x)
    input = x
    for l in (fw ? (1:L) : (L:-1:1))
        msub, nsub, dsub = m >> (l - 1), n >> (l - 1), d >> (l - 1)
        planes! = (src) -> _foreach_line_block(nsub, msub * dsub, T, flen, buflen) do lo, cnt, si, tmp
            for j in lo:(lo + cnt - 1)
                _TF.dwt_transform_strided!(
                    y, src, msub, dsub, m * n, i -> _TF.plane_idx(i, j, m),
                    _TF.unsafe_vectorslice(tmp, 1, dsub), _TF.unsafe_vectorslice(tmp, dsub + 1, dsub),
                    filter, fw, dcfilter, scfilter, si,
                )
            end
        end
        rows! = () -> _foreach_line_block(dsub, msub * nsub, T, flen, buflen) do lo, cnt, si, tmp
            for j in lo:(lo + cnt - 1)
                _TF.dwt_transform_strided!(
                    y, y, msub, nsub, m, i -> _TF.row_idx(i, j, m, n),
                    _TF.unsafe_vectorslice(tmp, 1, nsub), _TF.unsafe_vectorslice(tmp, nsub + 1, nsub),
                    filter, fw, dcfilter, scfilter, si,
                )
            end
        end
        cols! = (src) -> _foreach_line_block(dsub, msub * nsub, T, flen, buflen) do lo, cnt, si, tmp
            for j in lo:(lo + cnt - 1)
                _TF.dwt_transform_cols!(
                    y, src, msub, nsub, i -> _TF.col_idx(i, j, m, n),
                    _TF.unsafe_vectorslice(tmp, 1, msub), filter, fw, dcfilter, scfilter, si,
                )
            end
        end
        if fw
            planes!(input)
            input = y
            rows!()
            cols!(y)
        else
            cols!(input)
            input = y
            rows!()
            planes!(y)
        end
    end
    return y
end
