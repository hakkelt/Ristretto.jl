"""
	L2Image(λ)
	Tikhonov(λ)

Create an ℓ₂ image-domain regularization term with parameter `λ`.

The regularization term is given by `λ²‖x‖₂²`, or `‖Γ .* x‖₂²` if `λ` is an array `Γ` of the same size as `x`.

`Tikhonov` is an exported alias: Tikhonov regularization is the textbook name for this term, and it
is the name most readers will reach for first. The two names are the same type.

# Arguments
- `λ`: Regularization parameter, can be a scalar or an array of the same size as `x`. An array
  `λ` covers the whole image, so the reconstruction is then not split into tasks over batch
  dimensions.

# Notes
- This regularization term is also known as ridge regression, or (in BART's `-R Q`) the
  ℓ₂-norm image-domain penalty.
- The squared parameter `λ²` is used in the formulation to align with common conventions in
  the Tikhonov regularization literature.
"""
struct L2Image{T} <: Regularization
    λ::T
    function L2Image(λ)
        _check_λ(λ, "L2Image")
        return new{typeof(λ)}(λ)
    end
end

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

Create a L1 image regularization term with parameter `λ`. The regularization term is given by `λ‖x‖₁`,
or `‖Γ .* x‖₁` if `λ` is an array `Γ` of the same size as `x`.

# Arguments
- `λ`: Regularization parameter, can be a scalar or an array of the same size as `x`. An array
  `λ` covers the whole image, so the reconstruction is then not split into tasks over batch
  dimensions.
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
