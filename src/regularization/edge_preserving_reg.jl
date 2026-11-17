"""
	EdgePreservingRoughness(λ; δ = 0.01, dims = nothing)

Create an edge-preserving roughness penalty for 2D or 3D images: `λ ∑_voxels ∑_d ψ_δ(∂_d x)`, where `ψ_δ` is the
Huber potential

	ψ_δ(t) = t²/(2δ)      if |t| ≤ δ
	ψ_δ(t) = |t| − δ/2    otherwise,

applied to every first-order finite difference along the two or three spatial dimensions.

# Arguments
- `λ`: Regularization parameter, must be a scalar.
- `δ`: (optional) Width of the quadratic region, i.e. the gradient magnitude above which a difference counts
  as an edge. Should be set relative to the image intensity scale — a good starting point is a small
  percentile of the gradient magnitudes of a preliminary reconstruction. Default `0.01`.
- `dims`: the dimensions the term acts on, as for [`L1Wavelet`](@ref): by default the spatial dimensions
  the acquisition encodes.

# Notes
- This is the classical edge-preserving roughness penalty of statistical image reconstruction (Fessler,
  *Statistical image reconstruction methods for transmission tomography*, Handbook of Medical Imaging 2000;
  Charbonnier et al., *Deterministic edge-preserving regularization in computed imaging*, IEEE TIP 1997). It
  interpolates between the two terms this package already offers: as `δ → ∞` it approaches
  `λ/(2δ)‖∇x‖²`, a quadratic roughness penalty in the spirit of [`L2Image`](@ref), and as `δ → 0` it
  approaches the anisotropic total variation `λ‖∇x‖₁`. Small differences are therefore penalized
  quadratically (which suppresses noise without the amplitude bias of an ℓ₁ term) while large ones are
  penalized only linearly (which preserves edges).
- Unlike [`TotalVariation`](@ref), the penalty is differentiable everywhere, so gradient-based algorithms
  can use it directly instead of taking a proximal step. That also means it does not produce the exactly
  piecewise-constant, staircased solutions of TV.
- The Huber potential is applied to each directional difference separately (an anisotropic penalty), matching
  the usual formulation of roughness penalties; [`TotalVariation`](@ref) instead couples the directions
  through a per-voxel ℓ₂ norm.
"""
struct EdgePreservingRoughness{T, S, D} <: Regularization
    λ::T
    δ::S
    dims::D
    function EdgePreservingRoughness(λ::T; δ::S = 0.01, dims::D = nothing) where {T, S, D}
        @argcheck λ isa Real "EdgePreservingRoughness requires a scalar λ"
        @argcheck λ >= 0 "λ must be non-negative"
        @argcheck δ > 0 "δ must be positive"
        _check_spatial_dims(dims, "EdgePreservingRoughness")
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

# ψ_δ is not homogeneous, because δ is an absolute intensity threshold rather than a weight. It obeys
# `ψ_{cδ}(c t) = c ψ_δ(t)`, so an image scaled by `factor` needs δ scaled by the same factor, and λ then
# scales linearly exactly as it does for the ℓ₁-type terms (see the scale_regularization docstring).
function scale_regularization(reg::EdgePreservingRoughness, factor::Real)
    return EdgePreservingRoughness(reg.λ * factor; δ = reg.δ * factor, dims = reg.dims)
end

bind_dimensions(reg::EdgePreservingRoughness, image_dims) = _with_dims(reg, _spatial_ndims(reg, image_dims))
_default_spatial_dims(reg::EdgePreservingRoughness, n::Int) = reg.dims === nothing ? _with_dims(reg, n) : reg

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
