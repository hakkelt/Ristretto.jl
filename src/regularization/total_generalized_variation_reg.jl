"""
    TotalGeneralizedVariation(λ; ratio = 2.0, dims = nothing)

Create the second-order total generalized variation (TGV²) for 2D or 3D images:

    TGV(x) = min_w  λ‖∇x − w‖₂,₁ + λ ⋅ ratio ⋅ ‖ℰw‖₂,₁

where `w` is an auxiliary vector field and `ℰw = ½(∇w + ∇wᵀ)` its symmetrized gradient. `w` becomes a
variable of the reconstruction problem and is solved for with the image (see
[`materialize_with_auxiliaries`](@ref)).

# Arguments
- `λ`: a non-negative scalar.
- `ratio`: the weight of the second-order term relative to the first (`α₀/α₁`), positive. The
  default `2.0` follows Knoll et al.; the result is not very sensitive to it.
- `dims`: the dimensions the term acts on, as for [`L1Wavelet`](@ref): by default the spatial
  dimensions the acquisition encodes. The other dimensions are regularized independently.

# Notes
- TGV preserves edges like [`TotalVariation`](@ref) and reproduces smooth ramps without
  staircasing. As `ratio → ∞` it becomes plain total variation.
- `w` costs `N × length(image)` extra values for an `N`-dimensional term.
- Use `ADMM`: the proximal-gradient algorithms cannot separate the coupling `∇x − w`. The
  default adaptive penalty recovers slowly from a starting `rho` that is orders of magnitude too
  large; if you set one, prefer a small value.
- Bredies, Kunisch & Pock, *Total generalized variation*, SIAM J Imaging Sci 2010; Knoll, Bredies,
  Pock & Stollberger, *Second order total generalized variation (TGV) for MRI*, Magn Reson Med 2011.
"""
struct TotalGeneralizedVariation{T, S, D} <: Regularization
    λ::T
    ratio::S
    dims::D
    function TotalGeneralizedVariation(λ::T; ratio::S = 2.0, dims::D = nothing) where {T, S, D}
        @argcheck λ isa Real "TotalGeneralizedVariation requires a scalar λ"
        @argcheck λ >= 0 "λ must be non-negative"
        @argcheck ratio > 0 "ratio must be positive"
        check_spatial_dims(dims, "TotalGeneralizedVariation")
        return new{T, S, D}(λ, ratio, dims)
    end
end

_with_dims(reg::TotalGeneralizedVariation, dims) = TotalGeneralizedVariation(reg.λ; ratio = reg.ratio, dims)

# The gradient over the first `N` dimensions of `x`, collapsed to the `(length(x), N)` shape of the
# auxiliary field.
function _tgv_operator(reg::TotalGeneralizedVariation, ::Val{N}, x::AbstractArray; threaded::Bool = true) where {N}
    ∇ = get_operator(TotalVariation(reg.λ; dims = N), x; threaded)
    return _collapse_direction_axes(∇, x, N)
end

"""
    get_operator(reg::TotalGeneralizedVariation, x; threaded = true)

Return the gradient operator of the first-order TGV term, collapsed to the `(length(x), N)` shape of
the auxiliary field `w`, `N` being the number of spatial dimensions of the term. The symmetrized
gradient acting on `w` is built by [`materialize_with_auxiliaries`](@ref).
"""
function get_operator(reg::TotalGeneralizedVariation, x::AbstractArray; threaded::Bool = true)
    N = _spatial_ndims(reg, dims_of(x))
    return _tgv_operator(reg, Val(N), x; threaded)
end

get_affected_dims(reg::TotalGeneralizedVariation, image_dims) = image_dims[1:_spatial_ndims(reg, image_dims)]

# Both terms are homogeneous of degree 1 in (x, w) jointly, so λ scales linearly as for the ℓ₁-type terms.
function scale_regularization(reg::TotalGeneralizedVariation, factor::Real)
    return TotalGeneralizedVariation(reg.λ * factor; ratio = reg.ratio, dims = reg.dims)
end

bind_dimensions(reg::TotalGeneralizedVariation, image_dims) = _with_dims(reg, _spatial_ndims(reg, image_dims))
default_spatial_dims(reg::TotalGeneralizedVariation, n::Int) = reg.dims === nothing ? _with_dims(reg, n) : reg

function materialize(reg::TotalGeneralizedVariation, x::Variable; threaded::Bool)
    terms, _ = materialize_with_auxiliaries(reg, x; threaded)
    return terms
end

"""
    _tgv_symmetrized_operator(T, spatial_size, batch; threaded, array_type = Array{T})

The symmetrized gradient of the auxiliary field in its flat `(voxels, N)` layout,
`N = length(spatial_size)`, with `N(N+1)/2` output components. With `batch > 1` the field is
unfolded into `(voxels_per_slice, N, batch)` and the operator applied per slice, so that no
difference runs across slice boundaries.
"""
function _tgv_symmetrized_operator(
        ::Type{T}, spatial_size::NTuple{N, Int}, batch::Int; threaded::Bool, array_type::Type = Array{T}
    ) where {T, N}
    M = prod(spatial_size)
    C = N * (N + 1) ÷ 2
    ℰ = SymmetrizedVariation(T, spatial_size; threaded = threaded && batch == 1, array_type)
    # Without batch dimensions the flat layout is already what the operator wants.
    batch == 1 && return ℰ
    unfold = Reshape(Eye(T, (M * batch, N); array_type), M, batch, N)
    to_slices = PermuteDims(T, (M, batch, N), (1, 3, 2); array_type)
    ℰ_batched = BatchOp(ℰ, (batch,), (:_, :_, :b) => (:_, :_, :b); threaded)
    from_slices = PermuteDims(T, (M, C, batch), (1, 3, 2); array_type)
    return Reshape(from_slices * ℰ_batched * to_slices * unfold, M * batch, C)
end

function materialize_with_auxiliaries(reg::TotalGeneralizedVariation, x::Variable; threaded::Bool)
    N = _spatial_ndims(reg, dims_of(~x))
    return _tgv_materialize(reg, x, Val(N); threaded)
end

function _tgv_materialize(reg::TotalGeneralizedVariation, x::Variable{T}, ::Val{N}; threaded::Bool) where {T, N}
    x_val = ~x
    ∇ = _tgv_operator(reg, Val(N), x_val; threaded)
    ∇_inner = ∇ isa NamedDimsOp ? parent(∇) : ∇
    spatial_size = ntuple(d -> size(x_val, d), Val(N))
    # The auxiliary field has one vector per voxel of the *whole* array (batch dimensions included), laid out
    # the way `Variation` lays out its output, so that `∇x - w` is a plain difference of two matrices.
    template = _storage_template(x_val)
    w = Variable(fill!(similar(template, T, length(x_val), N), zero(T)))
    batch = length(x_val) ÷ prod(spatial_size)
    ℰ = _tgv_symmetrized_operator(T, spatial_size, batch; threaded, array_type = _array_type_of(template))
    R = real(T)
    λ = R(reg.λ)
    λ₀ = R(reg.λ * reg.ratio)
    first_order = StructuredOptimization.Term(
        1, NormL21(λ, 2; threaded), ∇_inner * x - w,
        @sprintf("%g ⋅ ‖∇%s − w‖₂,₁", λ, get_name(x))
    )
    second_order = StructuredOptimization.Term(
        1, NormL21(λ₀, 2; threaded), ℰ * w,
        @sprintf("%g ⋅ ‖Ɛw‖₂,₁", λ₀)
    )
    return first_order + second_order, (w,)
end
