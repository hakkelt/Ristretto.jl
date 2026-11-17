"""
	TotalVariation(λ; dims = nothing)

Create a Total Variation regularization term with parameter `λ`. The regularization term is given by
`λ‖Δx‖_{2,1}`, where `Δ` is the finite difference operator computing gradients along the two or three
spatial dimensions of the image.

# Arguments
- `λ`: Regularization parameter, must be a scalar.
- `dims`: the dimensions the term acts on, as for [`L1Wavelet`](@ref): by default the spatial dimensions
  the acquisition encodes.
"""
struct TotalVariation{T, D} <: Regularization
    λ::T
    dims::D
    function TotalVariation(λ; dims = nothing)
        _check_spatial_dims(dims, "TotalVariation")
        return new{typeof(λ), typeof(dims)}(λ, dims)
    end
end

_with_dims(reg::TotalVariation, dims) = TotalVariation(reg.λ; dims)

# The finite-difference gradient along the first `N` dimensions of `x`, repeated over the others.
function _tv_operator(::Val{N}, x::AbstractArray; threaded::Bool = true) where {N}
    Δ = Variation(
        view(unname(x), ntuple(_ -> :, Val(N))..., (ones(Int, ndims(x) - N)...));
        threaded = threaded && ndims(x) == N
    )
    if ndims(x) > N
        Δ = _batch_gradient(Δ, x, N, size(x)[(N + 1):end]; threaded)
    end
    Δ = reshape(Δ, size(x)[1:N]..., size(Δ, 1)[2:end]...) # not necessary but gives an output shape easier to understand
    if x isa NamedDimsArray
        input_dimnames = dimnames(x)
        # The BatchOp codomain mask is `(:_, :b..., :_)`, so after the reshape above the codomain is
        # `(spatial..., batch..., ndir)` -- the direction axis is last, after the batch dims, not before.
        output_dimnames = (dimnames(x)[1:N]..., dimnames(x)[(N + 1):end]..., :direction)
        Δ = NamedDimsOp{input_dimnames, output_dimnames}(Δ)
    end
    return Δ
end

function get_operator(reg::TotalVariation, x::AbstractArray; threaded::Bool = true)
    N = _spatial_ndims(reg, dims_of(x))
    return _tv_operator(Val(N), x; threaded)
end

get_affected_dims(reg::TotalVariation, image_dims) = image_dims[1:_spatial_ndims(reg, image_dims)]

# λ‖Δx‖_{2,1} is homogeneous of degree 1, so λ scales linearly (see scale_regularization docstring).
scale_regularization(reg::TotalVariation, factor::Real) = TotalVariation(reg.λ .* factor; dims = reg.dims)

bind_dimensions(reg::TotalVariation, image_dims) = _with_dims(reg, _spatial_ndims(reg, image_dims))
_default_spatial_dims(reg::TotalVariation, n::Int) = reg.dims === nothing ? _with_dims(reg, n) : reg

"""
	AnisotropicTotalVariation(λ; dims = nothing)

Create an anisotropic Total Variation regularization term with parameter `λ`. The regularization
term is `λ‖Δx‖_1`, the sum of the absolute finite differences along each spatial dimension
separately: `λ(‖Δˣx‖_1 + ‖Δʸx‖_1)` for a 2D term and `λ(‖Δˣx‖_1 + ‖Δʸx‖_1 + ‖Δᶻx‖_1)` for a 3D one.

Unlike [`TotalVariation`](@ref), which sums the ℓ₂ norm of the gradient *vector* at each pixel,
this term treats the directional derivatives independently. The penalty is therefore separable, so
its proximal map is plain soft thresholding of the difference coefficients — cheaper, and usable by
a proximal-gradient algorithm. The price is that the penalty is no longer rotation invariant: it is
smallest for edges aligned with the sampling grid, so it favours horizontal and vertical structure
and can leave a faint blocky, axis-aligned texture on diagonal edges.

# Arguments
- `λ`: Regularization parameter, must be a scalar.
- `dims`: the dimensions the term acts on, as for [`L1Wavelet`](@ref): by default the spatial dimensions
  the acquisition encodes.
"""
struct AnisotropicTotalVariation{T, D} <: Regularization
    λ::T
    dims::D
    function AnisotropicTotalVariation(λ; dims = nothing)
        _check_spatial_dims(dims, "AnisotropicTotalVariation")
        return new{typeof(λ), typeof(dims)}(λ, dims)
    end
end

_with_dims(reg::AnisotropicTotalVariation, dims) = AnisotropicTotalVariation(reg.λ; dims)

# The operator is the same finite-difference stack as the isotropic terms; only the norm applied
# to it differs, so the operator and dimension bookkeeping are shared verbatim.
function get_operator(reg::AnisotropicTotalVariation, x::AbstractArray; threaded::Bool = true)
    N = _spatial_ndims(reg, dims_of(x))
    return _tv_operator(Val(N), x; threaded)
end

get_affected_dims(reg::AnisotropicTotalVariation, image_dims) = image_dims[1:_spatial_ndims(reg, image_dims)]

# λ‖Δx‖₁ is homogeneous of degree 1, so λ scales linearly (see scale_regularization docstring).
scale_regularization(reg::AnisotropicTotalVariation, factor::Real) =
    AnisotropicTotalVariation(reg.λ .* factor; dims = reg.dims)

bind_dimensions(reg::AnisotropicTotalVariation, image_dims) = _with_dims(reg, _spatial_ndims(reg, image_dims))
_default_spatial_dims(reg::AnisotropicTotalVariation, n::Int) = reg.dims === nothing ? _with_dims(reg, n) : reg

function materialize(reg::AnisotropicTotalVariation, x::Variable{T}; threaded::Bool) where {T}
    N = _spatial_ndims(reg, dims_of(~x))
    Δ = get_operator(reg, ~x; threaded)
    Δ = _collapse_direction_axes(Δ, ~x, size(Δ, 1)[end])
    λ = real(T)(reg.λ)
    λ_repr = @sprintf "%g" λ
    x_repr = get_name(x)
    repr = if N == 2
        "$λ_repr ⋅ (‖Δˣ$(x_repr)‖₁ + ‖Δʸ$(x_repr)‖₁)"
    else
        "$λ_repr ⋅ (‖Δˣ$(x_repr)‖₁ + ‖Δʸ$(x_repr)‖₁ + ‖Δᶻ$(x_repr)‖₁)"
    end
    return StructuredOptimization.Term(1, NormL1(λ; threaded), Δ * x, repr)
end

function materialize(reg::TotalVariation, x::Variable{T}; threaded::Bool) where {T}
    N = _spatial_ndims(reg, dims_of(~x))
    Δ = get_operator(reg, ~x; threaded)
    # New shape: (length(~x), 2) for 2D or (length(~x), 3) for 3D -- the shape the ℓ₂,₁ mixed norm needs.
    Δ = _collapse_direction_axes(Δ, ~x, size(Δ, 1)[end])
    λ = real(T)(reg.λ)
    λ_repr = @sprintf "%g" λ
    x_repr = get_name(x)
    repr = if N == 2
        "$λ_repr ⋅ (‖Δˣ$(x_repr)‖₂ + ‖Δʸ$(x_repr)‖₂)"
    else
        "$λ_repr ⋅ (‖Δˣ$(x_repr)‖₂ + ‖Δʸ$(x_repr)‖₂ + ‖Δᶻ$(x_repr)‖₂)"
    end
    return StructuredOptimization.Term(1, NormL21(λ, 2; threaded), Δ * x, repr)
end
