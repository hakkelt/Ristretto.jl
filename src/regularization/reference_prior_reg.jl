"""
	ReferencePrior(λ, reference)

Create a reference-image (prior-image constrained) regularization term with parameter `λ`. The regularization
term is given by `λ‖x - x_ref‖₁`, i.e. sparsity is promoted in the *difference* to a reference image instead
of in the image itself.

# Arguments
- `λ`: Regularization parameter, can be a scalar or an array of the same size as `x`.
- `reference`: The reference image `x_ref`, an array of the same size as `x`.

# Notes
- This is the MRI analogue of the prior-image constrained compressed sensing (PICCS) idea of
  Chen, Tang & Leng, *Prior image constrained compressed sensing (PICCS)*, Med Phys 2008. It is useful when
  a high-quality image of the same anatomy is already available: a previous time frame or contrast, a fully
  sampled pre-contrast scan, or a temporal average of a dynamic series.
- The reference must be in the same units and scaling as the reconstructed image. When automatic data
  scaling is used (see [`QuantileScaling`](@ref) and friends), the reference is rescaled together with the
  regularization parameter.
- Because the reference has the size of the full image, this term blocks
  [task splitting](../high-level/task_splitting.md) over batch dimensions.
- To combine a reference prior with ordinary sparsity, add both terms
  (e.g. `(ReferencePrior(λ₁, x_ref), L1Wavelet(λ₂))`), which reproduces the convex combination used by
  PICCS-style reconstructions.
"""
struct ReferencePrior{T, A <: AbstractArray} <: Regularization
    λ::T
    reference::A
    function ReferencePrior(λ, reference::AbstractArray)
        _check_λ(λ, "ReferencePrior")
        return new{typeof(λ), typeof(reference)}(λ, reference)
    end
end

get_operator(::ReferencePrior, x::AbstractArray; threaded::Bool = true) = identity_operator(x)

# The penalty itself acts element-wise, but the reference image has the size of the *full* image, so the
# problem must not be split over batch dimensions (a slice subproblem would get a mismatched reference).
get_affected_dims(::ReferencePrior, image_dims) = Tuple(image_dims)

# λ‖x - x_ref‖₁ is homogeneous of degree 1 in (x, x_ref) jointly, so scaling the variable by `factor`
# requires scaling both λ and the reference (see scale_regularization docstring).
function scale_regularization(reg::ReferencePrior, factor::Real)
    return ReferencePrior(reg.λ .* factor, reg.reference .* factor)
end

function materialize(reg::ReferencePrior, x::Variable{T}; threaded::Bool) where {T}
    @argcheck size(reg.reference) == size(~x) "reference must have the same size as the image variable"
    _check_λ_size(reg, size(~x), "the image")
    R = real(T)
    λ = _storage_like(x, R.(reg.λ))
    reference = _storage_like(x, T.(unname(reg.reference)))
    op = get_operator(reg, ~x; threaded)
    repr = if reg.λ isa AbstractArray
        "‖Γ .* ($(get_name(x)) - xᵣₑ)‖₁"
    else
        @sprintf "%g ⋅ ‖%s - xᵣₑ‖₁" λ get_name(x)
    end
    # `Translate(f, b)` evaluates `f(x + b)`, hence the negated reference.
    return StructuredOptimization.Term(1, Translate(NormL1(λ; threaded), -reference), op * x, repr)
end
