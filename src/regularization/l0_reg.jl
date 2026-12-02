# Shared validation for the `L0*` family: `threshold` (penalty form) and `count` (constraint form)
# are mutually exclusive ways to specify the same ℓ₀ term, and exactly one must be given.
function _check_l0_args(threshold, count, name::String)
    @argcheck (threshold === nothing) != (count === nothing) "$name requires exactly one of `threshold` or `count` (they are mutually exclusive), got threshold=$(repr(threshold)), count=$(repr(count))"
    threshold !== nothing && @argcheck threshold >= 0 "threshold must be non-negative"
    count !== nothing && @argcheck count > 0 "count must be positive"
    return nothing
end

"""
    L0Image(; threshold = nothing, count = nothing)

Create an ℓ₀ regularization on the image itself. Exactly one of `threshold` and `count` is given;
both or neither is an `ArgumentError`.

# Arguments
- `threshold`: penalty form `λ‖x‖₀` with `λ = threshold ≥ 0`. Its proximal operator is hard
  thresholding at `sqrt(2γλ)`, so a `λ` taken from an ℓ₁ term does not give comparable sparsity.
  This is BART's `-R N`.
- `count`: constraint form: at most `count > 0` non-zero voxels. Its proximal operator keeps the
  `count` largest magnitudes. The count is over the whole array, batch dimensions included, so this
  form disables task splitting.

# Notes
- Hard thresholding does not shrink the values it keeps, so unlike [`L1Image`](@ref) it adds no
  amplitude bias.
- The term is non-convex in both forms: use `ISTA` or `ADMM` (`FISTA` and `POGM` reject a non-convex
  term), start from a good estimate such as an ℓ₁ solution, and expect a stationary point that
  depends on it.
- Blumensath & Davies, *Iterative hard thresholding for compressed sensing*, ACHA 2009.
"""
struct L0Image{T} <: Regularization
    threshold::Union{T, Nothing}
    count::Union{Int, Nothing}
    function L0Image(; threshold::Union{Real, Nothing} = nothing, count::Union{Integer, Nothing} = nothing)
        _check_l0_args(threshold, count, "L0Image")
        T = threshold === nothing ? Float64 : typeof(threshold)
        return new{T}(threshold, count === nothing ? nothing : Int(count))
    end
end

function get_operator(reg::L0Image, x::AbstractArray; threaded::Bool = true)
    return identity_operator(x)
end

function get_affected_dims(reg::L0Image, image_dims)
    # A count budget couples every voxel of the coefficient array (see the docstring), so it blocks task
    # splitting regardless of domain; a threshold penalty is separable and only affects the domain's dims.
    return reg.count !== nothing ? Tuple(image_dims) : ()
end

# ‖·‖₀ is homogeneous of degree 0, so with `k=1, p=0` the docstring's rule gives λ_eff = λ ⋅ factor² for the
# threshold form. The count form is scale-invariant (nnz(factor * x) == nnz(x)); no correction needed.
function scale_regularization(reg::L0Image, factor::Real)
    reg.threshold === nothing && return reg
    return L0Image(threshold = reg.threshold * factor^2)
end

function materialize(reg::L0Image, x::Variable{T}; threaded::Bool) where {T}
    op = get_operator(reg, ~x; threaded)
    if reg.threshold !== nothing
        λ = real(T)(reg.threshold)
        repr = @sprintf "%g ⋅ ‖%s‖₀" λ get_name(x)
        return StructuredOptimization.Term(1, NormL0(λ; threaded), op * x, repr)
    else
        repr = @sprintf "nnz(%s) ≤ %d" get_name(x) reg.count
        return StructuredOptimization.Term(1, IndBallL0(reg.count), op * x, repr)
    end
end

"""
    L0Wavelet(; threshold = nothing, count = nothing, wavelet = WT.db2, levels = 2, dims = nothing)

Create an ℓ₀ regularization in a 2D or 3D wavelet domain: the penalty `threshold ⋅ ‖𝒲x‖₀`, or the
constraint of at most `count` non-zero wavelet coefficients. Exactly one of the two is given.

# Arguments
- `threshold`, `count`: as for [`L0Image`](@ref), on the wavelet coefficients.
- `wavelet`, `levels`, `dims`: the wavelet, the number of decomposition levels and the dimensions
  the transform acts on, as for [`L1Wavelet`](@ref).

# Notes
- See [`L0Image`](@ref): the term is non-convex (use `ISTA` or `ADMM`), and the `count` form
  disables task splitting.
"""
struct L0Wavelet{T, W, D} <: Regularization
    threshold::Union{T, Nothing}
    count::Union{Int, Nothing}
    wavelet::W
    levels::Int
    dims::D
    function L0Wavelet(;
            threshold::Union{Real, Nothing} = nothing, count::Union{Integer, Nothing} = nothing,
            wavelet::W = WT.db2, levels::Integer = 2, dims::D = nothing,
        ) where {W, D}
        _check_l0_args(threshold, count, "L0Wavelet")
        check_spatial_dims(dims, "L0Wavelet")
        T = threshold === nothing ? Float64 : typeof(threshold)
        return new{T, W, D}(threshold, count === nothing ? nothing : Int(count), wavelet, levels, dims)
    end
end

_with_dims(reg::L0Wavelet, dims) = L0Wavelet(;
    threshold = reg.threshold, count = reg.count, wavelet = reg.wavelet, levels = reg.levels, dims
)

function get_operator(reg::L0Wavelet, x::AbstractArray; threaded::Bool = true)
    N = _spatial_ndims(reg, dims_of(x))
    return _wavelet_operator(reg.wavelet, reg.levels, Val(N), x; threaded)
end

function get_affected_dims(reg::L0Wavelet, image_dims)
    reg.count !== nothing && return Tuple(image_dims)
    return Tuple(image_dims[1:_spatial_ndims(reg, image_dims)])
end

function scale_regularization(reg::L0Wavelet, factor::Real)
    reg.threshold === nothing && return reg
    return L0Wavelet(;
        threshold = reg.threshold * factor^2, wavelet = reg.wavelet, levels = reg.levels, dims = reg.dims
    )
end

bind_dimensions(reg::L0Wavelet, image_dims) = _with_dims(reg, _spatial_ndims(reg, image_dims))
default_spatial_dims(reg::L0Wavelet, n::Int) = reg.dims === nothing ? _with_dims(reg, n) : reg

function materialize(reg::L0Wavelet, x::Variable{T}; threaded::Bool) where {T}
    op = get_operator(reg, ~x; threaded)
    if reg.threshold !== nothing
        λ = real(T)(reg.threshold)
        repr = @sprintf "%g ⋅ ‖𝒲%s‖₀" λ get_name(x)
        return StructuredOptimization.Term(1, NormL0(λ; threaded), op * x, repr)
    else
        repr = @sprintf "nnz(𝒲%s) ≤ %d" get_name(x) reg.count
        return StructuredOptimization.Term(1, IndBallL0(reg.count), op * x, repr)
    end
end
