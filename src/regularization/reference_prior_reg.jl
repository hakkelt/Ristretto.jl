"""
    ReferencePrior(λ, reference)

Create the reference-image regularization `λ‖x - x_ref‖₁`, which promotes sparsity of the difference
to a reference image `x_ref` of the same anatomy (a previous frame or contrast, a fully sampled scan,
a temporal average).

# Arguments
- `λ`: a non-negative scalar, or an array of the size of the image.
- `reference`: the reference image `x_ref`, an array of the size of the image.

# Notes
- The reference is in the units of the reconstructed image; automatic data scaling (see
  [`KSpaceNoiseScaling`](@ref)) converts it together with the data.
- The reference has the size of the full image, so this term disables
  [task splitting](../high-level/task_splitting.md) over batch dimensions.
- Add an ordinary sparsity term for the PICCS combination, e.g.
  `(ReferencePrior(λ₁, x_ref), L1Wavelet(λ₂))`.
- Chen, Tang & Leng, *Prior image constrained compressed sensing (PICCS)*, Med Phys 2008.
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

# The reference is in image units; `_to_solver_units` converts it, so only λ follows `factor`.
scale_regularization(reg::ReferencePrior, factor::Real) = ReferencePrior(reg.λ .* factor, reg.reference)

_to_solver_units(reg::ReferencePrior, scale) = ReferencePrior(reg.λ, reg.reference ./ scale)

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
