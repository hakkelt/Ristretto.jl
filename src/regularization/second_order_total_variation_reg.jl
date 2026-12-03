"""
    SecondOrderTotalVariation(λ; dims = nothing)

Create the second-order total variation `λ‖∇²x‖₂,₁`: the sum over voxels of the Euclidean norm of all
second finite differences along the spatial dimensions, four in 2D
(`∂ₓₓx, ∂ₓᵧx, ∂ᵧₓx, ∂ᵧᵧx`) and nine in 3D.

# Arguments
- `λ`: a non-negative scalar.
- `dims`: the dimensions the term acts on, as for [`L1Wavelet`](@ref): by default the spatial
  dimensions the acquisition encodes. The other dimensions are regularized independently.

# Notes
- It favors piecewise-linear images: ramps cost nothing, so there is no staircasing, but edges are
  blurred more than by [`TotalVariation`](@ref). It is usually combined with first-order TV, as a sum
  or an infimal convolution (see the regularization documentation), or replaced by
  [`TotalGeneralizedVariation`](@ref).
- Chambolle & Lions, *Image recovery via total variation minimization and related problems*,
  Numer Math 1997.
"""
struct SecondOrderTotalVariation{T, D} <: Regularization
    λ::T
    dims::D
    function SecondOrderTotalVariation(λ; dims = nothing)
        _check_λ(λ, "SecondOrderTotalVariation"; scalar = true)
        check_spatial_dims(dims, "SecondOrderTotalVariation")
        return new{typeof(λ), typeof(dims)}(λ, dims)
    end
end

_with_dims(reg::SecondOrderTotalVariation, dims) = SecondOrderTotalVariation(reg.λ; dims)

# All second derivatives of `x` along its first `N` dimensions, repeated over the others.
function _sotv_operator(::Val{N}, x::AbstractArray; threaded::Bool = true) where {N}
    # First derivative: (spatial..., batch...) -> (spatial..., batch..., direction)
    Δ = _tv_operator(Val(N), x; threaded)
    inner = Δ isa NamedDimsOp ? parent(Δ) : Δ
    spatial_size = ntuple(i -> size(x, i), Val(N))
    # Everything the first gradient leaves after the spatial dimensions -- the original batch dimensions and
    # the direction axis it appended -- is a batch dimension for the second gradient.
    batch_size = size(inner, 1)[(N + 1):end]
    Δ2 = Variation(
        view(unname(x), ntuple(_ -> Colon(), Val(N))..., (ones(Int, ndims(x) - N)...));
        threaded = threaded && isempty(batch_size)
    )
    if !isempty(batch_size)
        Δ2 = _batch_gradient(Δ2, x, N, batch_size; threaded)
    end
    Δ2 = reshape(Δ2, spatial_size..., size(Δ2, 1)[2:end]...)
    composed = Δ2 * inner
    if x isa NamedDimsArray
        output_dimnames = (
            dimnames(x)[1:N]..., dimnames(x)[(N + 1):end]...,
            :direction, :direction2,
        )
        composed = NamedDimsOp{dimnames(x), output_dimnames}(composed)
    end
    return composed
end

"""
    get_operator(reg::SecondOrderTotalVariation, x; threaded = true)

Return the operator computing all second finite differences of `x`: the gradient applied twice, the
second time batched over the direction axis of the first, so the codomain ends in two direction axes.
"""
function get_operator(reg::SecondOrderTotalVariation, x::AbstractArray; threaded::Bool = true)
    N = _spatial_ndims(reg, dims_of(x))
    return _sotv_operator(Val(N), x; threaded)
end

get_affected_dims(reg::SecondOrderTotalVariation, image_dims) = image_dims[1:_spatial_ndims(reg, image_dims)]

# λ‖∇²x‖_{2,1} is homogeneous of degree 1, so λ scales linearly (see scale_regularization docstring).
scale_regularization(reg::SecondOrderTotalVariation, factor::Real) =
    SecondOrderTotalVariation(reg.λ * factor; dims = reg.dims)

bind_dimensions(reg::SecondOrderTotalVariation, image_dims) = _with_dims(reg, _spatial_ndims(reg, image_dims))
default_spatial_dims(reg::SecondOrderTotalVariation, n::Int) = reg.dims === nothing ? _with_dims(reg, n) : reg

function materialize(reg::SecondOrderTotalVariation, x::Variable{T}; threaded::Bool) where {T}
    n_spatial = _spatial_ndims(reg, dims_of(~x))
    Δ² = get_operator(reg, ~x; threaded)
    # The two trailing axes are the two direction axes, so collapsing them groups the `n_spatial^2` second
    # derivatives of one voxel into one row of the matrix `NormL21` takes the row-wise ℓ₂ norm of.
    Δ² = _collapse_direction_axes(Δ², ~x, n_spatial^2)
    λ = real(T)(reg.λ)
    repr = @sprintf "%g ⋅ ‖∇²%s‖₂,₁" λ get_name(x)
    return StructuredOptimization.Term(1, NormL21(λ, 2; threaded), Δ² * x, repr)
end
