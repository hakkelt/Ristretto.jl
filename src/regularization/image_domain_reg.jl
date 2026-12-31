"""
    L2Image(λ)
    Tikhonov(λ)

Create the ℓ₂ image-domain (Tikhonov) regularization `λ²‖x‖₂²`, or `‖Γ .* x‖₂²` when `λ` is an array
`Γ`. `Tikhonov` is an alias of the same type.

# Arguments
- `λ`: a non-negative scalar, or an array of the size of the image. An array `λ` covers the whole
  image, so the reconstruction is not split into tasks over batch dimensions.

# Notes
- `λ` enters squared. This is BART's `-R Q` penalty.
- For non-Cartesian data, a `λ` far below `10⁻³‖𝒜‖`, the accuracy of the NFFT, hardly stabilizes the
  solution: it changes with the iteration count, which then does the regularizing (`maxit`).
"""
struct L2Image{T} <: Regularization
    λ::T
    function L2Image(λ)
        _check_λ(λ, "L2Image")
        return new{typeof(λ)}(λ)
    end
end

"Alias for [`L2Image`](@ref)."
const Tikhonov = L2Image

get_operator(::L2Image, x::AbstractArray; threaded::Bool = true) = identity_operator(x)

get_affected_dims(reg::L2Image, image_dims) = _elementwise_affected_dims(reg, image_dims)

# λ²‖x‖² is homogeneous of degree 2 in x, same as the data-consistency term, so no correction is
# needed (see scale_regularization docstring): falls back to the generic no-op method.

function materialize(reg::L2Image, x::Variable{T}; threaded::Bool) where {T}
    _check_λ_size(reg, size(~x), "the image")
    R = real(T)
    λ = _storage_like(x, R.(reg.λ))
    op = get_operator(reg, ~x; threaded)
    repr = if reg.λ isa AbstractArray
        "‖Γ .* $(get_name(x))‖₂²"
    else
        @sprintf "‖%g ⋅ %s‖₂²" λ get_name(x)
    end
    return StructuredOptimization.Term(1, SqrNormL2(2 .* λ .^ 2; threaded), op * x, repr)
end

"""
    L1Image(λ)

Create the ℓ₁ image-domain regularization `λ‖x‖₁`, or `‖Γ .* x‖₁` when `λ` is an array `Γ`.

# Arguments
- `λ`: a non-negative scalar, or an array of the size of the image. An array `λ` covers the whole
  image, so the reconstruction is not split into tasks over batch dimensions.
"""
struct L1Image{T} <: Regularization
    λ::T
    function L1Image(λ)
        _check_λ(λ, "L1Image")
        return new{typeof(λ)}(λ)
    end
end

get_operator(::L1Image, x::AbstractArray; threaded::Bool = true) = identity_operator(x)

get_affected_dims(reg::L1Image, image_dims) = _elementwise_affected_dims(reg, image_dims)

# L1 norm is homogeneous of degree 1, so λ scales linearly (see scale_regularization docstring).
scale_regularization(reg::L1Image, factor::Real) = L1Image(reg.λ .* factor)

function materialize(reg::L1Image, x::Variable{T}; threaded::Bool) where {T}
    _check_λ_size(reg, size(~x), "the image")
    R = real(T)
    λ = _storage_like(x, R.(reg.λ))
    op = get_operator(reg, ~x; threaded)
    repr = if reg.λ isa AbstractArray
        "‖Γ .* $(get_name(x))‖₁"
    else
        @sprintf "%g ⋅ ‖%s‖₁" λ get_name(x)
    end
    return StructuredOptimization.Term(1, NormL1(λ; threaded), op * x, repr)
end
