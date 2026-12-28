"""
    TemporalTotalVariation(λ; time_dim = nothing)

Create the temporal total variation `λ‖δₜx‖₁`, where `δₜ` is the forward finite difference along
`time_dim`.

# Arguments
- `λ`: a non-negative scalar, or an array of the size of `δₜx` (the image size with `time_dim`
  shortened by one). An array `λ` covers the whole image, so the reconstruction is not split into
  tasks over batch dimensions.
- `time_dim`: the temporal dimension, an `Integer` index or a `Symbol` name. By default the
  dimension named `:time` of a named image. It needs at least two frames.

# Notes
- Unlike [`L1TemporalFourier`](@ref), it does not assume periodic or smooth dynamics, and unlike
  [`LowRank`](@ref), it does not assume few temporal basis functions. It is often combined with
  `LowRank` in an L+S model (see [`Component`](@ref)).
- Feng et al., *Golden-angle radial sparse parallel MRI*, Magn Reson Med 2014.
"""
struct TemporalTotalVariation{T, D} <: Regularization
    λ::T
    time_dim::D
    function TemporalTotalVariation(λ::T; time_dim::D = nothing) where {T, D}
        _check_λ(λ, "TemporalTotalVariation")
        _check_dim_spec(time_dim, "time_dim")
        return new{T, D}(λ, time_dim)
    end
end

function get_operator(reg::TemporalTotalVariation, x::AbstractArray; threaded::Bool = true)
    dims = dims_of(x)
    time_dim = get_time_dim(reg.time_dim, dims)
    @argcheck size(x, time_dim) > 1 "TemporalTotalVariation requires at least two samples along the temporal dimension"
    δ = FiniteDiff(unname(x), time_dim; threaded)
    if x isa NamedDimsArray
        # The finite difference keeps the dimension order, only the length along `time_dim` shrinks by one.
        δ = NamedDimsOp{dimnames(x), dimnames(x)}(δ)
    end
    return δ
end

function get_affected_dims(reg::TemporalTotalVariation, image_dims)
    reg.λ isa AbstractArray && return Tuple(image_dims)
    return (image_dims[get_time_dim(reg.time_dim, image_dims)],)
end

# L1 norm is homogeneous of degree 1, so λ scales linearly (see scale_regularization docstring).
function scale_regularization(reg::TemporalTotalVariation, factor::Real)
    return TemporalTotalVariation(reg.λ .* factor; time_dim = reg.time_dim)
end

_drop_dims(reg::TemporalTotalVariation, dropped) = TemporalTotalVariation(reg.λ; time_dim = _shift_dim(reg.time_dim, dropped))

bind_dimensions(reg::TemporalTotalVariation, image_dims) = TemporalTotalVariation(reg.λ; time_dim = get_time_dim(reg.time_dim, image_dims))

function materialize(reg::TemporalTotalVariation, x::Variable{T}; threaded::Bool) where {T}
    R = real(T)
    op = get_operator(reg, ~x; threaded)
    _check_λ_size(reg, size(op, 1), "the temporal differences δₜx")
    λ = _storage_like(x, R.(reg.λ))
    repr = if reg.λ isa AbstractArray
        "‖Γ .* δₜ$(get_name(x))‖₁"
    else
        @sprintf "%g ⋅ ‖δₜ%s‖₁" λ get_name(x)
    end
    return StructuredOptimization.Term(1, NormL1(λ), op * x, repr)
end
