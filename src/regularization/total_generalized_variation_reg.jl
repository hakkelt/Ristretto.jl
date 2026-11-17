"""
	TotalGeneralizedVariation(λ; ratio = 2.0, dims = nothing)

Create a second-order total generalized variation (TGV²) regularization term for 2D or 3D images:

	TGV(x) = min_w  λ‖∇x − w‖₂,₁ + λ ⋅ ratio ⋅ ‖ℰw‖₂,₁

where `w` is an auxiliary vector field and `ℰw = ½(∇w + ∇wᵀ)` is its symmetrized gradient. The minimization
over `w` is not carried out separately: `w` becomes a variable of the reconstruction problem and is solved
for jointly with the image (see [`materialize_with_auxiliaries`](@ref)).

# Arguments
- `λ`: Regularization parameter, must be a scalar.
- `ratio`: (optional) Weight of the second-order term relative to the first, i.e. `α₀/α₁` in the usual
  notation. The value `2.0` recommended by Knoll et al. is the default and works well across a wide range of
  images; the result is not very sensitive to it.
- `dims`: the dimensions the term acts on, as for [`L1Wavelet`](@ref): by default the spatial dimensions
  the acquisition encodes.

# Notes
- TGV is the standard answer to the staircasing artifact of total variation. Where
  [`TotalVariation`](@ref) forces the image towards piecewise constant and
  [`SecondOrderTotalVariation`](@ref) forces it towards piecewise linear (blurring genuine edges), TGV
  balances the two automatically: `w` takes over the smooth part of the gradient, so `∇x − w` stays small on
  ramps, while at an edge `w` cannot follow the jump and the first-order term acts exactly as TV does. It
  preserves edges *and* reproduces smooth intensity variation. Introduced by Bredies, Kunisch & Pock,
  *Total generalized variation*, SIAM J Imaging Sci 2010, and brought to MRI by Knoll, Bredies, Pock &
  Stollberger, *Second order total generalized variation (TGV) for MRI*, Magn Reson Med 2011.
- As `ratio → ∞` the auxiliary field is driven to a constant and TGV degenerates to plain total variation, so
  TV is a limiting case rather than a different model.
- The auxiliary field adds one vector per voxel, which is the price of the improved model: its memory cost is
  `N × length(image)` for an `N`-dimensional term, since `w` has two components per voxel in 2D and three in
  3D. The symmetrized gradient has `N(N+1)/2` independent components (3 in 2D, 6 in 3D).
- Only splitting algorithms handle the coupled two-variable term set: use `ADMM`. The first-order term
  couples the two variables through `∇x − w`, which the proximal-gradient algorithms cannot separate.
  Convergence is sensitive to ADMM's penalty parameter on this term; if the adaptive default does not
  settle, pass a fixed `rho` (`ADMM(rho = 1.0)` is what the tests here use).
- Dimensions beyond the spatial ones are batch dimensions, regularized independently.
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
	get_operator(reg::TotalGeneralizedVariation, x; threaded=true)

Return the gradient operator of the first-order part of the TGV term, collapsed to the
`(length(x), N)` shape the auxiliary field `w` lives in, `N` being the spatial dimensionality of the term.
The second-order part uses AbstractOperators' `SymmetrizedVariation`, which is built in
[`materialize_with_auxiliaries`](@ref) because it acts on `w` rather than on `x`.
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
	_tgv_symmetrized_operator(T, spatial_size, batch; threaded)

Return the symmetrized-gradient operator acting on the auxiliary field in its flat `(voxels, N)` layout,
`N = length(spatial_size)`.

The field is stored flat, exactly as `Variation` stores its output, so that `∇x − w` is a plain difference of
two matrices and `NormL21` (which is two-dimensional) can be applied to both terms. `SymmetrizedVariation`
however acts on one spatial grid at a time, so with batch dimensions present the flat layout has to be
unfolded into `(voxels_per_slice, N, batch)`, the operator applied per slice, and the result folded back.
Folding the batch into a spatial extent instead would be wrong: the differences would then run across slice
boundaries. The codomain has `N(N+1)/2` components — the independent entries of the symmetric matrix `ℰw`.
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
