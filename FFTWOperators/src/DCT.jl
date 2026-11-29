export DCT, IDCT

abstract type CosineTransform{N, C, T1, T2} <: LinearOperator end

"""
	DCT([domain_type=Float64::Type,] dim_in::Tuple)
	DCT(dim_in...)
	DCT(x::AbstractArray)

Creates a `LinearOperator` which, when multiplied with an array `x::AbstractArray{N}`, returns the `N`-dimensional Inverse Discrete Cosine Transform of `x`.

```jldoctest
julia> using FFTWOperators

julia> DCT(Complex{Float64},(10,10))
ℱc  ℂ^(10, 10) -> ℂ^(10, 10)

julia> DCT(10,10)
ℱc  ℝ^(10, 10) -> ℝ^(10, 10)

julia> A = DCT(ones(3))
ℱc  ℝ^3 -> ℝ^3

julia> A*ones(3)
3-element Vector{Float64}:
 1.7320508075688772
 0.0
 0.0
	
```
"""
struct DCT{N, C, T1 <: AbstractFFTs.Plan, T2 <: AbstractFFTs.Plan, B} <: CosineTransform{N, C, T1, T2}
    dim_in::NTuple{N, Int}
    A::T1
    At::T2
    buf::B
    # Plan-time thread count of both plans.
    num_threads::Int
end

"""
	IDCT([domain_type=Float64::Type,] dim_in::Tuple)
	IDCT(dim_in...)
	IDCT(x::AbstractArray)

Creates a `LinearOperator` which, when multiplied with an array `x::AbstractArray{N}`, returns the `N`-dimensional inverse Discrete Cosine Transform of `x`.

```jldoctest
julia> using FFTWOperators

julia> IDCT(Complex{Float64},(10,10))
ℱc⁻¹  ℂ^(10, 10) -> ℂ^(10, 10)

julia> IDCT(10,10)
ℱc⁻¹  ℝ^(10, 10) -> ℝ^(10, 10)

julia> A = IDCT(ones(3))
ℱc⁻¹  ℝ^3 -> ℝ^3

julia> A*[1.;0.;0.]
3-element Vector{Float64}:
 0.5773502691896258
 0.5773502691896258
 0.5773502691896258

```
"""
struct IDCT{N, C, T1 <: AbstractFFTs.Plan, T2 <: AbstractFFTs.Plan, B} <: CosineTransform{N, C, T1, T2}
    dim_in::NTuple{N, Int}
    A::T1
    At::T2
    buf::B
    # Plan-time thread count of both plans.
    num_threads::Int
end

# Constructors
#standard constructor
function DCT(T::Type, dim_in::NTuple{N, Int}; kwargs...) where {N}
    return DCT(zeros(T, dim_in); kwargs...)
end
DCT(dim_in::NTuple{N, Int}; kwargs...) where {N} = DCT(zeros(dim_in); kwargs...)
DCT(dim_in::Vararg{Int64}; kwargs...) = DCT(dim_in; kwargs...)
DCT(T::Type, dim_in::Vararg{Int64}; kwargs...) = DCT(T, dim_in; kwargs...)

function DCT(x::AbstractArray{C, N}; num_threads = nothing, threaded::Bool = true) where {N, C}
    nthr = _fftw_num_threads(:r2r, num_threads, threaded, x)
    A = FFTL.plan_r2r(x, FFTL.REDFT10; threads = nthr)
    At = FFTL.plan_r2r(x, FFTL.REDFT01; threads = nthr)
    buf = similar(x)
    return DCT{N, C, typeof(A), typeof(At), typeof(buf)}(size(x), A, At, buf, nthr)
end

#standard constructor
function IDCT(T::Type, dim_in::NTuple{N, Int}; kwargs...) where {N}
    return IDCT(zeros(T, dim_in); kwargs...)
end
IDCT(dim_in::NTuple{N, Int}; kwargs...) where {N} = IDCT(zeros(dim_in); kwargs...)
IDCT(dim_in::Vararg{Int64}; kwargs...) = IDCT(dim_in; kwargs...)
IDCT(T::Type, dim_in::Vararg{Int64}; kwargs...) = IDCT(T, dim_in; kwargs...)

function IDCT(x::AbstractArray{C, N}; num_threads = nothing, threaded::Bool = true) where {N, C}
    nthr = _fftw_num_threads(:r2r, num_threads, threaded, x)
    A = FFTL.plan_r2r(x, FFTL.REDFT01; threads = nthr)
    At = FFTL.plan_r2r(x, FFTL.REDFT10; threads = nthr)
    buf = similar(x)
    return IDCT{N, C, typeof(A), typeof(At), typeof(buf)}(size(x), A, At, buf, nthr)
end

# Mappings
#
# The plans are the unnormalized REDFT10 (DCT-II) and REDFT01 (DCT-III). The orthonormal DCT-II is
# REDFT10 divided by sqrt(2n) along each transformed dimension, with the first element of each
# dimension divided by sqrt(2) once more; its inverse multiplies the first element by sqrt(2),
# divides by sqrt(2n), and applies REDFT01. Both scalings are broadcasts, so they run on any
# storage, device arrays included.

function _dct_scale(y::AbstractArray)
    R = real(eltype(y))
    return inv(sqrt(prod(R(2) .* R.(size(y)))))
end

# REDFT10 output -> orthonormal DCT-II, in place.
function _dct_normalize_output!(y::AbstractArray)
    R = real(eltype(y))
    y .*= _dct_scale(y)
    for d in 1:ndims(y)
        selectdim(y, d, 1) ./= sqrt(R(2))
    end
    return y
end

# Orthonormal DCT-II coefficients -> REDFT01 input, into `buf`.
function _idct_prepare_input!(buf::AbstractArray, b::AbstractArray)
    R = real(eltype(buf))
    buf .= b .* _dct_scale(buf)
    for d in 1:ndims(buf)
        selectdim(buf, d, 1) .*= sqrt(R(2))
    end
    return buf
end

function mul!(y::AbstractArray, A::DCT, b::AbstractArray)
    check(y, A, b)
    mul!(y, A.A, b)
    return _dct_normalize_output!(y)
end

function mul!(y::AbstractArray, A::AdjointOperator{<:DCT}, b::AbstractArray)
    check(y, A, b)
    mul!(y, A.A.At, _idct_prepare_input!(A.A.buf, b))
    return y
end

function mul!(y::AbstractArray, A::IDCT, b::AbstractArray)
    check(y, A, b)
    mul!(y, A.A, _idct_prepare_input!(A.buf, b))
    return y
end

function mul!(y::AbstractArray, A::AdjointOperator{<:IDCT}, b::AbstractArray)
    check(y, A, b)
    mul!(y, A.A.At, b)
    return _dct_normalize_output!(y)
end

# Properties

size(L::CosineTransform) = (L.dim_in, L.dim_in)

fun_name(A::DCT) = "ℱc"
fun_name(A::IDCT) = "ℱc⁻¹"

domain_type(::CosineTransform{N, C}) where {N, C} = C
codomain_type(::CosineTransform{N, C}) where {N, C} = C
domain_array_type(::DCT{N, C, T1, T2, B}) where {N, C, T1, T2, B} = Base.typename(B).wrapper{C}
domain_array_type(::IDCT{N, C, T1, T2, B}) where {N, C, T1, T2, B} = Base.typename(B).wrapper{C}
codomain_array_type(::DCT{N, C, T1, T2, B}) where {N, C, T1, T2, B} = Base.typename(B).wrapper{C}
codomain_array_type(::IDCT{N, C, T1, T2, B}) where {N, C, T1, T2, B} = Base.typename(B).wrapper{C}
is_thread_safe(::CosineTransform) = false

is_AcA_diagonal(L::CosineTransform) = true
is_AAc_diagonal(L::CosineTransform) = true
is_orthogonal(L::CosineTransform) = true
is_invertible(L::CosineTransform) = true
is_full_row_rank(L::CosineTransform) = true
is_full_column_rank(L::CosineTransform) = true

diag_AcA(L::CosineTransform) = one(real(domain_type(L)))
diag_AAc(L::CosineTransform) = one(real(domain_type(L)))

has_optimized_normalop(L::CosineTransform) = true
get_normal_op(L::CosineTransform) = Eye(allocate_in_domain(L))

has_fast_opnorm(::CosineTransform) = true
LinearAlgebra.opnorm(L::CosineTransform) = one(real(domain_type(L)))

# ─── Threading ────────────────────────────────────────────────────────────────
#
# The thread count is baked into the plans, so `threaded` is a construction-time choice that
# `is_threaded` reads back rather than a switchable loop.
is_threaded(op::CosineTransform) = op.num_threads > 1
supports_threading(::CosineTransform) = true

function _copy_operator_impl(
        op::DCT{N, C}; storage_type = nothing, threaded = nothing
    ) where {N, C}
    return _copy_cosine_transform(DCT, op, C, storage_type, threaded)
end

function _copy_operator_impl(
        op::IDCT{N, C}; storage_type = nothing, threaded = nothing
    ) where {N, C}
    return _copy_cosine_transform(IDCT, op, C, storage_type, threaded)
end

function _copy_cosine_transform(ctor, op, ::Type{C}, storage_type, threaded) where {C}
    new_threaded = threaded === nothing ? is_threaded(op) : threaded
    # `buf` is per-call scratch and the plans carry work buffers, so a copy replans and owns
    # all of them. No persistent data to carry over (a cosine transform holds only plans and
    # scratch), so the prototype can be uninitialized.
    num_threads = new_threaded == is_threaded(op) ? op.num_threads : nothing
    new_storage = storage_type === nothing ? _array_wrapper_type(typeof(op.buf)) : storage_type
    return ctor(similar(new_storage{C}, op.dim_in); threaded = new_threaded, num_threads)
end
