export Conv

abstract type AbstractConv{T, N, H <: AbstractArray} <: LinearOperator end

"""
	Conv([domain_type=Float64::Type,] dim_in::Tuple, h::AbstractVector; num_threads, threaded)
	Conv(x::AbstractVector, h::AbstractVector; num_threads, threaded)

Creates a `LinearOperator` which, when multiplied with an array `x::AbstractVector`, returns the convolution between `x` and `h`. Uses `conv` and hence FFT algorithm.

- `domain_type`: the element type of the operator's domain. Defaults to `Float64`, or, when
  `x` is given instead of `dim_in`, to `eltype(x)`. Must match `eltype(h)`.
- `dim_in::Tuple`: the size of the input array `x` the operator acts on.
- `x::AbstractVector`: an input array whose `size` and `eltype` are used in place of
  `dim_in`/`domain_type`.
- `h::AbstractVector`: the filter kernel to convolve with.
- `num_threads`: the number of threads to plan the FFTs with. Defaults to the number of Julia
  threads available. `num_threads` wins if both it and `threaded` are given.
- `threaded`: the package-wide spelling of the same choice: `true` (default) uses the
  available Julia threads subject to the size policy, `false` forces one. The thread count
  is fixed when the plans are built and reported back by `is_threaded`.

```jldoctest
julia> using DSPOperators

julia> Conv((10,),randn(5))
★  ℝ^10 -> ℝ^14

```
"""
struct Conv{T, N, H <: AbstractArray{T}, Hc, P1 <: AbstractFFTs.Plan, P2 <: AbstractFFTs.Plan} <: AbstractConv{T, N, H}
    dim_in::NTuple{N, Int}
    h::H
    buf::H
    buf_c1::Hc
    buf_c2::Hc
    R::P1
    I::P2
    # The thread count the plans were built with -- see `DFT.num_threads` in
    # FFTWOperators for why this is recorded rather than switchable.
    num_threads::Int
end

# Constructors

isTypeReal(::Type{T}) where {T} = T <: Real

###standard constructor
function Conv(
        domain_type::Type, dim_in::NTuple{N, Int}, h::H;
        num_threads = nothing, threaded::Bool = true,
    ) where {N, H <: AbstractArray}
    eltype(h) != domain_type && error("eltype(h) is $(eltype(h)), should be $(domain_type)")

    buf = similar(h, domain_type, dim_in .+ size(h) .- 1)
    nthr = _dsp_fftw_num_threads(num_threads, threaded, length(buf), buf)
    if isTypeReal(domain_type)
        buf_size = ntuple(d -> d == 1 ? size(buf, d) >> 1 + 1 : size(buf, d), Val(N))
        buf_c1 = similar(h, Complex{domain_type}, buf_size)
        R = plan_rfft(buf; threads = nthr)
        I = plan_irfft(buf_c1, size(buf, 1); threads = nthr)
    else
        buf_c1 = similar(buf)
        R = plan_fft(buf; threads = nthr)
        I = plan_ifft(buf_c1; threads = nthr)
    end
    buf_c2 = similar(buf_c1)
    return Conv{domain_type, N, H, typeof(buf_c1), typeof(R), typeof(I)}(
        dim_in, h, buf, buf_c1, buf_c2, R, I, nthr
    )
end

Conv(dim_in::NTuple{N, Int}, h::H; kwargs...) where {H <: AbstractVector, N} = Conv(eltype(h), dim_in, h; kwargs...)
Conv(x::H, h::H; kwargs...) where {H} = Conv(eltype(x), size(x), h; kwargs...)
Conv(dim_in::NTuple{N, Int}, h::H; kwargs...) where {H <: AbstractArray, N} = Conv(eltype(h), dim_in, h; kwargs...)
Conv(x::H, h::H; kwargs...) where {H <: AbstractArray} = Conv(eltype(x), size(x), h; kwargs...)

# Mappings
function mul!(
        y::AbstractArray{T, N}, A::Conv{T, N, H, Hc, P1, P2}, b::AbstractArray{T, N}
    ) where {T, N, H, Hc, P1, P2}
    check(y, A, b)
    fill!(A.buf, zero(T))
    view(A.buf, axes(A.h)...) .= A.h
    mul!(A.buf_c1, A.R, A.buf)
    fill!(A.buf, zero(T))
    view(A.buf, axes(b)...) .= b
    mul!(A.buf_c2, A.R, A.buf)
    map!(*, A.buf_c2, A.buf_c2, A.buf_c1)
    return mul!(y, A.I, A.buf_c2)
end

function mul!(
        y::AbstractArray{T, N}, L::AdjointOperator{Conv{T, N, H, Hc, P1, P2}}, b::AbstractArray{T, N}
    ) where {T, N, H, Hc, P1, P2}
    check(y, L, b)
    fill!(L.A.buf, zero(T))
    view(L.A.buf, axes(L.A.h)...) .= L.A.h
    mul!(L.A.buf_c1, L.A.R, L.A.buf)
    fill!(L.A.buf, zero(T))
    view(L.A.buf, axes(b)...) .= b
    mul!(L.A.buf_c2, L.A.R, L.A.buf)
    map!((c2, c1) -> c2 * conj(c1), L.A.buf_c2, L.A.buf_c2, L.A.buf_c1)
    mul!(L.A.buf, L.A.I, L.A.buf_c2)
    y .= view(L.A.buf, axes(y)...)
    return y
end

# Properties

domain_type(::AbstractConv{T}) where {T} = T
codomain_type(::AbstractConv{T}) where {T} = T
domain_array_type(::AbstractConv{T, N, H}) where {T, N, H} = H
codomain_array_type(::AbstractConv{T, N, H}) where {T, N, H} = H
is_thread_safe(::Conv) = false
is_threaded(op::Conv) = op.num_threads > 1
supports_threading(::Conv) = true

function _copy_operator_impl(
        op::Conv{T, N, H, Hc, P1, P2}; storage_type = nothing, threaded = nothing
    ) where {T, N, H, Hc, P1, P2}
    new_threaded = threaded === nothing ? is_threaded(op) : threaded
    # A copy always gets plans of its own: a plan carries its work buffers, and a copy exists to
    # run beside the original. Keeping the thread count keeps an explicit `num_threads` too.
    num_threads = new_threaded == is_threaded(op) ? op.num_threads : nothing
    # `h` is the operator's actual filter data, not a scratch buffer, so a storage-type
    # change must carry its values over with `copyto!` rather than allocate uninitialized.
    new_h = storage_type === nothing ? op.h : copyto!(similar(storage_type{T}, size(op.h)), op.h)
    return Conv(T, op.dim_in, new_h; threaded = new_threaded, num_threads)
end

#TODO find out a way to verify this,
is_full_row_rank(L::Conv) = true
is_full_column_rank(L::Conv) = true
is_full_row_rank(::AbstractConv) = true
is_full_column_rank(::AbstractConv) = true

size(L::Conv) = (L.dim_in[1] + length(L.h) - 1,), L.dim_in
size(L::AbstractConv) = (L.dim_in[1] + length(L.h) - 1,), L.dim_in

fun_name(A::Conv) = "★"
fun_name(::AbstractConv) = "★"
