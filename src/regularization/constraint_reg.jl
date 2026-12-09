"""
    NonNegative(; complex_handling = :error)

Constrain the image to be non-negative, `x ≥ 0` element-wise. This is an exact constraint enforced by
projection; it has no `λ`.

# Arguments
- `complex_handling`: what to do with a complex-valued image. `:error` (default) throws an
  `ArgumentError`. `:real` projects onto the non-negative reals: the imaginary part is discarded and
  the real part clamped at `0`, as in RegularizedLeastSquares.jl's `PositiveRegularization`. A
  real-valued image ignores this argument.

# Notes
- Fessler, *Model-based image reconstruction for MRI*, IEEE Signal Process Mag 2010.
"""
struct NonNegative <: Regularization
    complex_handling::Symbol
    function NonNegative(; complex_handling::Symbol = :error)
        return new(_checked_complex_handling(complex_handling))
    end
end

# The two constraints take the same option, so they validate it in one place.
function _checked_complex_handling(complex_handling::Symbol)
    @argcheck complex_handling in (:error, :real) "complex_handling must be :error or :real, got :$complex_handling"
    return complex_handling
end

"""
    BoxConstraint(lower, upper; complex_handling = :error)

Constrain the image element-wise to `[lower, upper]`. Like [`NonNegative`](@ref), this is an exact
constraint enforced by projection.

# Arguments
- `lower`, `upper`: scalars or arrays of the size of the image, in the units of the reconstructed
  image, with `lower .<= upper`. Array bounds
  cover the whole image, so the reconstruction is not split into tasks over batch dimensions.
- `complex_handling`: as for [`NonNegative`](@ref): `:error` throws for a complex image, `:real`
  discards the imaginary part and clamps the real part to `[lower, upper]`.
"""
struct BoxConstraint{L, U} <: Regularization
    lower::L
    upper::U
    complex_handling::Symbol
    function BoxConstraint(lower::L, upper::U; complex_handling::Symbol = :error) where {L, U}
        @argcheck all(lower .<= upper) "lower bound must not exceed upper bound"
        return new{L, U}(lower, upper, _checked_complex_handling(complex_handling))
    end
end

const _Constraint = Union{NonNegative, BoxConstraint}

get_operator(::_Constraint, x::AbstractArray; threaded::Bool = true) = identity_operator(x)

# Constraints act element-wise, so no dimension is coupled -- unless the bounds are given as arrays, which
# have the size of the full image and therefore must not be split over batch dimensions.
get_affected_dims(::NonNegative, image_dims) = ()

function get_affected_dims(reg::BoxConstraint, image_dims)
    array_bounds = reg.lower isa AbstractArray || reg.upper isa AbstractArray
    return array_bounds ? Tuple(image_dims) : ()
end

# A constraint has no strength to adjust. Box bounds are in image units, converted by `_to_solver_units`.
scale_regularization(reg::_Constraint, ::Real) = reg

_to_solver_units(reg::BoxConstraint, scale) =
    BoxConstraint(reg.lower ./ scale, reg.upper ./ scale; complex_handling = reg.complex_handling)

function _check_complex_handling(reg::Regularization, ::Type{T}) where {T}
    T <: Real && return nothing
    reg.complex_handling === :real && return nothing
    return @argcheck false "$(nameof(typeof(reg))) is only defined for real-valued images, got eltype $T (pass complex_handling = :real to project onto the real orthant/box instead)"
end

function materialize(reg::NonNegative, x::Variable{T}; threaded::Bool) where {T}
    _check_complex_handling(reg, T)
    op = get_operator(reg, ~x; threaded)
    f = T <: Real ? IndNonnegative(; threaded) : IndRealNonnegative()
    return StructuredOptimization.Term(1, f, op * x, "$(get_name(x)) ≥ 0")
end

_check_bound_size(::Real, x, which) = nothing
function _check_bound_size(bound::AbstractArray, x, which)
    return @argcheck size(bound) == size(x) "BoxConstraint: an array $which bound must have the size of the image, $(size(x)), got $(size(bound))"
end

function materialize(reg::BoxConstraint, x::Variable{T}; threaded::Bool) where {T}
    _check_complex_handling(reg, T)
    _check_bound_size(reg.lower, ~x, "lower")
    _check_bound_size(reg.upper, ~x, "upper")
    R = real(T)
    lower = reg.lower isa AbstractArray ? _storage_like(x, R.(reg.lower)) : R(reg.lower)
    upper = reg.upper isa AbstractArray ? _storage_like(x, R.(reg.upper)) : R(reg.upper)
    op = get_operator(reg, ~x; threaded)
    repr = if reg.lower isa AbstractArray || reg.upper isa AbstractArray
        "lower ≤ $(get_name(x)) ≤ upper"
    else
        @sprintf "%g ≤ %s ≤ %g" lower get_name(x) upper
    end
    f = T <: Real ? IndBox(lower, upper; threaded) : IndRealBox(lower, upper)
    return StructuredOptimization.Term(1, f, op * x, repr)
end
