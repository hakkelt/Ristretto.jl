"""
	SecondOrderTotalVariation(λ; dims = nothing)

Create a second-order Total Variation regularization term with parameter `λ`: `λ‖∇²x‖_{2,1}`, the sum
over voxels of the Euclidean norm of the second derivatives along the spatial dimensions, obtained by
applying the finite-difference gradient twice. A 2D term has four of them,
`λ ∑_voxels ‖(∂ₓₓx, ∂ₓᵧx, ∂ᵧₓx, ∂ᵧᵧx)‖₂`, and a 3D term nine.

# Arguments
- `λ`: Regularization parameter, must be a scalar.
- `dims`: the dimensions the term acts on, as for [`L1Wavelet`](@ref): by default the spatial dimensions
  the acquisition encodes.

# Notes
- First-order TV ([`TotalVariation`](@ref)) penalizes any deviation from a *piecewise constant* image and
  therefore produces staircasing on smooth intensity ramps — a well known artifact on, e.g., coil-shading or
  slow tissue transitions. Second-order TV penalizes deviations from a *piecewise linear* image instead, so
  ramps cost nothing and staircasing disappears; the price is that genuine edges are blurred more than by
  first-order TV, because a jump is now penalized through its (large) second derivative.
- In practice second-order TV is rarely used alone. Combining it with first-order TV, either as a plain sum
  or as the infimal convolution of the two (see the *Infimal convolution TV* section of the regularization
  documentation), keeps the edge preservation of first-order TV and the ramp fidelity of the second-order
  term; that combination is also the motivation behind [total generalized variation](@ref
  TotalGeneralizedVariation). See Chambolle & Lions, *Image recovery via total variation minimization and
  related problems*, Numer Math 1997, and Bredies, Kunisch & Pock, *Total generalized variation*,
  SIAM J Imaging Sci 2010.
- Dimensions beyond the spatial ones are treated as batch dimensions: each 2D slice or 3D volume is
  regularized independently.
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
	get_operator(reg::SecondOrderTotalVariation, x; threaded=true)

Return the operator computing all second derivatives of `x`. The gradient operator is applied twice: the
first application appends a direction axis, and the second is batched over that axis (and over any
non-spatial dimension of `x`), so the result carries two direction axes as its two trailing dimensions.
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
