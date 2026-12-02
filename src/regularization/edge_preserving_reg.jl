"""
    EdgePreservingRoughness(λ; δ = 0.01, dims = nothing)

Create the edge-preserving roughness penalty `λ ∑_voxels ∑_d ψ_δ(∂_d x)` over the first-order finite
differences along the two or three spatial dimensions, where `ψ_δ` is the Huber potential

    ψ_δ(t) = t²/(2δ)      if |t| ≤ δ
    ψ_δ(t) = |t| − δ/2    otherwise.

# Arguments
- `λ`: a non-negative scalar.
- `δ`: the difference magnitude above which a difference counts as an edge, in image intensity
  units; a small percentile of the gradient magnitudes of a preliminary reconstruction is a good
  start. Must be positive.
- `dims`: the dimensions the term acts on, as for [`L1Wavelet`](@ref): by default the spatial
  dimensions the acquisition encodes.

# Notes
- Small differences are penalized quadratically and large ones linearly: as `δ → ∞` the term
  approaches the quadratic roughness `λ/(2δ)‖∇x‖²`, as `δ → 0` the anisotropic total variation
  `λ‖∇x‖₁`.
- The penalty is smooth, so gradient-based algorithms use it directly. It acts on each directional
  difference separately, unlike [`TotalVariation`](@ref), which couples the directions per voxel.
- Charbonnier et al., *Deterministic edge-preserving regularization in computed imaging*, IEEE TIP 1997.
"""
struct EdgePreservingRoughness{T, S, D} <: Regularization
    λ::T
    δ::S
    dims::D
    function EdgePreservingRoughness(λ::T; δ::S = 0.01, dims::D = nothing) where {T, S, D}
        @argcheck λ isa Real "EdgePreservingRoughness requires a scalar λ"
        @argcheck λ >= 0 "λ must be non-negative"
        @argcheck δ > 0 "δ must be positive"
        check_spatial_dims(dims, "EdgePreservingRoughness")
        return new{T, S, D}(λ, δ, dims)
    end
end

_with_dims(reg::EdgePreservingRoughness, dims) = EdgePreservingRoughness(reg.λ; δ = reg.δ, dims)

# The gradient operator is the same one total variation uses; only the potential applied to it differs.
function _epr_operator(reg::EdgePreservingRoughness, ::Val{N}, x::AbstractArray; threaded::Bool = true) where {N}
    return get_operator(TotalVariation(reg.λ; dims = N), x; threaded)
end

function get_operator(reg::EdgePreservingRoughness, x::AbstractArray; threaded::Bool = true)
    N = _spatial_ndims(reg, dims_of(x))
    return _epr_operator(reg, Val(N), x; threaded)
end

get_affected_dims(reg::EdgePreservingRoughness, image_dims) = image_dims[1:_spatial_ndims(reg, image_dims)]

# δ is an intensity threshold in image units, converted by `_to_solver_units`. Since
# `ψ_{cδ}(c t) = c ψ_δ(t)`, λ scales linearly, as for the ℓ₁-type terms.
function scale_regularization(reg::EdgePreservingRoughness, factor::Real)
    return EdgePreservingRoughness(reg.λ * factor; δ = reg.δ, dims = reg.dims)
end

_to_solver_units(reg::EdgePreservingRoughness, scale) =
    EdgePreservingRoughness(reg.λ; δ = reg.δ / scale, dims = reg.dims)

bind_dimensions(reg::EdgePreservingRoughness, image_dims) = _with_dims(reg, _spatial_ndims(reg, image_dims))
default_spatial_dims(reg::EdgePreservingRoughness, n::Int) = reg.dims === nothing ? _with_dims(reg, n) : reg

function materialize(reg::EdgePreservingRoughness, x::Variable{T}; threaded::Bool) where {T}
    ∇ = get_operator(reg, ~x; threaded)
    R = real(T)
    λ, δ = R(reg.λ), R(reg.δ)
    # SeparableHuberLoss(ρ, μ) is `μ/2 t²` below ρ and `ρμ(|t| − ρ/2)` above it, so ρ = δ and μ = λ/δ give
    # exactly `λ ψ_δ`. At λ = 0 that is the zero function, but SeparableHuberLoss rejects μ = 0, so
    # spell it out -- the constructor accepts λ = 0 and every other term in the package treats it as a
    # disabled no-op rather than an error.
    f = iszero(λ) ? ProximalOperators.Zero() : SeparableHuberLoss(δ, λ / δ)
    repr = @sprintf "%g ⋅ ∑ ψ_%g(∇%s)" λ δ get_name(x)
    return StructuredOptimization.Term(1, f, ∇ * x, repr)
end
