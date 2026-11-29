# L1 norm (times a constant, or weighted)

export NormL1

"""
    NormL1(λ=1; threaded=true)

With a nonnegative scalar parameter λ, return the ``L_1`` norm
```math
f(x) = λ\\cdot∑_i|x_i|.
```
With a nonnegative array parameter λ, return the weighted ``L_1`` norm
```math
f(x) = ∑_i λ_i|x_i|.
```

`threaded = false` forbids this operator from using more than one thread; see
[`is_threaded`](@ref).
"""
struct NormL1{T, B, Th}
    lambda::T
    buf::B
    function NormL1{T, B, Th}(lambda::T, buf::B) where {T, B, Th}
        if !(eltype(lambda) <: Real)
            error("λ must be real")
        end
        if any(lambda .< 0)
            error("λ must be nonnegative")
        else
            new(lambda, buf)
        end
    end
end

is_proximable(f::Type{<:NormL1}) = true
is_separable(f::Type{<:NormL1}) = true
is_convex(f::Type{<:NormL1}) = true
is_positively_homogeneous(f::Type{<:NormL1}) = true

@threadable NormL1{<:Any, <:Any, Th} Arithmetic

NormL1(lambda::R=1; buf=nothing, threaded::Bool=true) where R =
    NormL1{R, typeof(buf), threaded}(lambda, buf)
NormL1{R}(lambda::R) where R = NormL1{R, Nothing, true}(lambda, nothing)

# only the weighted variant needs scratch space, for the ∑_i λ_i|y_i| it returns, and on a
# device a copy of the weights there
preallocate(f::NormL1{<:AbstractArray, <:Any, Th}, x::AbstractArray) where Th = NormL1(
    f.lambda;
    buf = (
        sig = input_signature(x), lam_abs_y = similar(x, real(eltype(x))),
        lambda = weights_like(f.lambda, x),
    ),
    threaded = Th,
)

# The weights in the storage and shape of `x`. On the host they are `lambda` itself. A device
# kernel can neither capture a host array nor index a captured device array, so there the weights
# enter the broadcast as an argument, which needs them on the device: a copy if they are not.
function weights_like(lambda::AbstractArray, x::AbstractArray)
    is_cpu_storage(typeof(x)) && return lambda
    w = is_cpu_storage(typeof(lambda)) ? copyto!(similar(x, eltype(lambda), size(lambda)), lambda) : lambda
    return size(w) == size(x) ? w : reshape(w, size(x))
end

# Of a preallocated operator, the copy made once; otherwise one made on the spot.
@inline weights(f::NormL1{<:AbstractArray, Nothing}, x) = weights_like(f.lambda, x)
@inline weights(f::NormL1{<:AbstractArray}, x) = get_buffers(f, x).lambda

(f::NormL1)(x) = f.lambda * norm(x, 1)

(f::NormL1{<:AbstractArray})(x) = norm(weights_like(f.lambda, x) .* x, 1)

# ∑_i λ_i |y_i|, computed through the buffer so that the summation order (and
# therefore the result, bit for bit) is the same as `sum(lambda .* abs.(y))`
@inline function weighted_l1(f::NormL1{<:AbstractArray}, x, y)
    t = get_buffers(f, x).lam_abs_y
    t .= f.lambda .* abs.(y)
    return sum(t)
end

# The weighted prox on a device: one broadcast with the weights as an argument, in place of the
# indexed kernel, whose closure would capture them. `gamma` is a number or a device array.
function weighted_prox_device!(y, f::NormL1{<:AbstractArray}, x, gamma)
    buf = get_buffers(f, x)
    lambda = buf.lambda
    y .= soft_threshold.(x, gamma .* lambda)
    buf.lam_abs_y .= lambda .* abs.(y)
    return sum(buf.lam_abs_y)
end

# soft-thresholding, the one kernel this whole file is made of
@inline soft_threshold(xi::Real, gl) = xi + (xi <= -gl ? gl : (xi >= gl ? -gl : -xi))
@inline function soft_threshold(xi::Complex, gl)
    a = magnitude(xi)
    return a <= gl ? zero(xi) : xi * (1 - gl / a)
end

# `abs` of a complex number, as `sqrt(abs2(z))`: `abs` goes through `hypot`, which guards against
# overflow at several times the cost, and dominated the complex kernels. Where `abs2` overflows or
# underflows to zero, `abs` is taken after all.
@inline function magnitude(z::Complex)
    a2 = abs2(z)
    return (isfinite(a2) && (a2 > 0 || iszero(z))) ? sqrt(a2) : abs(z)
end

function prox!(y, f::NormL1{<:AbstractArray}, x::AbstractArray{<:Real}, gamma)
    @assert length(y) == length(x) == length(f.lambda)
    is_cpu_storage(typeof(x)) || return weighted_prox_device!(y, f, x, gamma)
    map_prox_idx!(f, y, (i, xi) -> soft_threshold(xi, gamma * f.lambda[i]), x)
    return weighted_l1(f, x, y)
end

function prox!(y, f::NormL1{<:AbstractArray}, x::AbstractArray{<:Complex}, gamma)
    @assert length(y) == length(x) == length(f.lambda)
    is_cpu_storage(typeof(x)) || return weighted_prox_device!(y, f, x, gamma)
    map_prox_idx!(f, y, (i, xi) -> soft_threshold(xi, gamma * f.lambda[i]), x)
    return weighted_l1(f, x, y)
end

function prox!(y, f::NormL1, x::AbstractArray{<:Real}, gamma)
    @assert length(y) == length(x)
    gl = gamma * f.lambda
    n1y = map_reduce_prox!(f, y, xi -> soft_threshold(xi, gl), yi -> yi > 0 ? yi : -yi, x)
    return f.lambda * n1y
end

function prox!(y, f::NormL1, x::AbstractArray{<:Complex}, gamma)
    @assert length(y) == length(x)
    gl = gamma * f.lambda
    n1y = map_reduce_prox!(f, y, xi -> soft_threshold(xi, gl), magnitude, x)
    return f.lambda * n1y
end

function prox!(y, f::NormL1{<:AbstractArray}, x::AbstractArray{<:Real}, gamma::AbstractArray)
    @assert length(y) == length(x) == length(f.lambda) == length(gamma)
    is_cpu_storage(typeof(x)) || return weighted_prox_device!(y, f, x, gamma)
    map_prox_idx!(f, y, (i, xi) -> soft_threshold(xi, gamma[i] * f.lambda[i]), x)
    return weighted_l1(f, x, y)
end

function prox!(y, f::NormL1{<:AbstractArray}, x::AbstractArray{<:Complex}, gamma::AbstractArray)
    @assert length(y) == length(x) == length(f.lambda) == length(gamma)
    is_cpu_storage(typeof(x)) || return weighted_prox_device!(y, f, x, gamma)
    map_prox_idx!(f, y, (i, xi) -> soft_threshold(xi, gamma[i] * f.lambda[i]), x)
    return weighted_l1(f, x, y)
end

function prox!(y, f::NormL1, x::AbstractArray{<:Real}, gamma::AbstractArray)
    @assert length(y) == length(x) == length(gamma)
    n1y = map_reduce_prox_idx!(
        f, y, (i, xi) -> soft_threshold(xi, gamma[i] * f.lambda), (i, yi) -> yi > 0 ? yi : -yi, x
    )
    return f.lambda * n1y
end

function prox!(y, f::NormL1, x::AbstractArray{<:Complex}, gamma::AbstractArray)
    @assert length(y) == length(x) == length(gamma)
    n1y = map_reduce_prox_idx!(
        f, y, (i, xi) -> soft_threshold(xi, gamma[i] * f.lambda), (i, yi) -> magnitude(yi), x
    )
    return f.lambda * n1y
end

function gradient!(y, f::NormL1, x)
    y .= f.lambda .* sign.(x)
    return f(x)
end

function gradient!(y, f::NormL1{<:AbstractArray}, x)
    y .= weights(f, x) .* sign.(x)
    return f(x)
end

function prox_naive(f::NormL1, x, gamma)
    y = sign.(x).*max.(0, abs.(x) .- gamma .* f.lambda)
    return y, norm(f.lambda .* y,1)
end
