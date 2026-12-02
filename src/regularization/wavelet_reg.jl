"""
    L1Wavelet(λ; wavelet = WT.db2, levels = 2, dims = nothing, padding = :free)

Create the ℓ₁ wavelet regularization `λ‖𝒲x‖₁`, where `𝒲` is a 2D or 3D wavelet transform over the
spatial dimensions, applied separately at every index of the other dimensions.

# Arguments
- `λ`: a non-negative scalar, or an array of the size of the wavelet coefficients
  (`size(Ristretto.get_operator(reg, x), 1)`). An array `λ` covers the whole image, so the
  reconstruction is not split into tasks over batch dimensions.
- `wavelet`: the wavelet, a `WT` constant. Default `WT.db2`.
- `levels`: the number of decomposition levels. Default `2`.
- `dims`: the dimensions the transform acts on.
  - `nothing` (default): the spatial dimensions the acquisition encodes, so a 2D transform for a 2D
    or multi-slice acquisition and a 3D one for a 3D acquisition. Outside `reconstruct` this is a
    2D transform for an image with two dimensions or a named image without `:z`; any other image
    needs `dims`.
  - `2` or `3`: the first two or three dimensions of the image.
  - a tuple of names or indices, which must be the leading dimensions of the image.
- `padding`: how a spatial size that is not a multiple of `2^levels` is extended to the next
  multiple (other sizes are not padded).
  - `:free` (default): the margin is an extra variable solved for with the image, so the penalty is
    `λ‖𝒲(𝒵x + ℳp)‖₁` minimized over the margin `p` too. For an orthogonal wavelet, such as the
    default, the term keeps its closed-form proximal operator, so `FISTA` and `POGM` solve it
    directly.
  - `:zero`: the margin is zero, `λ‖𝒲𝒵x‖₁`. The term has no closed-form proximal operator and
    needs a splitting algorithm such as `ADMM`. The zero margin adds an edge at the image border
    that the penalty pays for.

# Examples
```julia
reg = L1Wavelet(5e-3)                                   # the acquisition's spatial dimensions
reg = L1Wavelet(5e-3; wavelet = WT.db4, levels = 3, dims = 3)
reg = L1Wavelet(5e-3; dims = (:x, :y))                  # a 3D volume, slice by slice
reg = L1Wavelet(5e-3; dims = (:x, :y, :z))              # 3D across the slices of a multi-slice scan
```
"""
struct L1Wavelet{T, W, D} <: Regularization
    λ::T
    wavelet::W
    levels::Int
    dims::D
    padding::Symbol
    function L1Wavelet(λ; wavelet = WT.db2, levels = 2, dims = nothing, padding::Symbol = :free)
        _check_λ(λ, "L1Wavelet")
        check_spatial_dims(dims, "L1Wavelet")
        @argcheck padding in (:free, :zero) "L1Wavelet: padding must be :free or :zero, got $(repr(padding))"
        return new{typeof(λ), typeof(wavelet), typeof(dims)}(λ, wavelet, levels, dims, padding)
    end
end

_with_dims(reg::L1Wavelet, dims) =
    L1Wavelet(reg.λ; wavelet = reg.wavelet, levels = reg.levels, dims, padding = reg.padding)

# The spatial size of `spatial_size` rounded up to a multiple of `2^levels`.
_wavelet_padded_size(spatial_size, levels::Int) = cld.(spatial_size, 2^levels) .* 2^levels

# The wavelet transform of the first `N` dimensions of `x`, repeated over the others.
function _wavelet_operator(
        wavelet_type, levels::Int, ::Val{N}, x::AbstractArray{T}; threaded::Bool = true
    ) where {N, T}
    spatial_size = ntuple(i -> size(x, i), Val(N))
    padded_size = _wavelet_padded_size(spatial_size, levels)
    if padded_size != spatial_size
        𝒲 = WaveletOp(T, wavelet(wavelet_type), padded_size, levels; threaded, array_type = _array_type_of(x))
        x_view = view(x, ntuple(_ -> :, Val(N))..., fill(1, ndims(x) - N)...)
        𝒵 = ZeroPad(x_view, padded_size .- spatial_size)
        𝒲 = 𝒲 * 𝒵
    else
        𝒲 = WaveletOp(T, wavelet(wavelet_type), spatial_size, levels; threaded, array_type = _array_type_of(x))
    end
    if ndims(x) > N
        𝒲 = BatchOp(𝒲, size(x)[(N + 1):end]; threaded)
    end
    if x isa NamedDimsArray
        𝒲 = NamedDimsOp{dimnames(x), dimnames(x)}(𝒲)
    end
    return 𝒲
end

function get_operator(reg::L1Wavelet, x::AbstractArray; threaded::Bool = true)
    N = _spatial_ndims(reg, dims_of(x))
    return _wavelet_operator(reg.wavelet, reg.levels, Val(N), x; threaded)
end

function get_affected_dims(reg::L1Wavelet, image_dims)
    # An array λ covers the coefficients of the whole image (see `_elementwise_affected_dims`).
    reg.λ isa AbstractArray && return Tuple(image_dims)
    return image_dims[1:_spatial_ndims(reg, image_dims)]
end

# L1 norm is homogeneous of degree 1, so λ scales linearly (see scale_regularization docstring).
scale_regularization(reg::L1Wavelet, factor::Real) =
    L1Wavelet(reg.λ .* factor; wavelet = reg.wavelet, levels = reg.levels, dims = reg.dims, padding = reg.padding)

bind_dimensions(reg::L1Wavelet, image_dims) = _with_dims(reg, _spatial_ndims(reg, image_dims))
default_spatial_dims(reg::L1Wavelet, n::Int) = reg.dims === nothing ? _with_dims(reg, n) : reg

function materialize(reg::L1Wavelet, x::Variable; threaded::Bool)
    terms, _ = materialize_with_auxiliaries(reg, x; threaded)
    return terms
end

function materialize_with_auxiliaries(reg::L1Wavelet, x::Variable{T}; threaded::Bool) where {T}
    x_val = ~x
    N = _spatial_ndims(reg, 1:ndims(x_val))
    spatial_size = size(x_val)[1:N]
    padded_size = _wavelet_padded_size(spatial_size, reg.levels)
    if reg.padding === :zero || padded_size == spatial_size
        𝒲 = get_operator(reg, x_val; threaded)
        return _l1_wavelet_term(reg, x, 𝒲, 𝒲 * x, ""; threaded), ()
    end
    # The padded image is `𝒵x + ℳp`: `x` in the leading corner, the margin variable `p` (of the
    # padded size, its corner block unused) everywhere else.
    batch_size = size(x_val)[(N + 1):end]
    template = _storage_template(x_val)
    𝒲 = WaveletOp(T, wavelet(reg.wavelet), padded_size, reg.levels; threaded, array_type = _array_type_of(template))
    if !isempty(batch_size)
        𝒲 = BatchOp(𝒲, batch_size; threaded)
    end
    𝒵 = ZeroPad(x_val, ((padded_size .- spatial_size)..., map(zero, batch_size)...))
    margin = fill!(similar(template, T, padded_size..., batch_size...), one(T))
    fill!(view(margin, axes(x_val)...), zero(T))
    p = Variable(fill!(similar(template, T, size(margin)), zero(T)))
    ℳ = DiagOp(margin)
    return _l1_wavelet_term(reg, x, 𝒲, 𝒲 * (𝒵 * x + ℳ * p), " + margin"; threaded), (p,)
end

function _l1_wavelet_term(reg::L1Wavelet, x::Variable{T}, 𝒲, expression, suffix; threaded::Bool) where {T}
    if reg.λ isa AbstractArray
        @argcheck size(reg.λ) == size(𝒲, 1) "L1Wavelet: an array λ must have the size of the wavelet coefficients $(size(𝒲, 1)), got $(size(reg.λ))"
        λ = _storage_like(x, convert(AbstractArray{real(T)}, reg.λ))
        repr = "‖Γ .* 𝒲($(get_name(x))$suffix)‖₁"
    else
        λ = real(T)(reg.λ)
        repr = isempty(suffix) ? @sprintf("%g ⋅ ‖𝒲%s‖₁", λ, get_name(x)) :
            @sprintf("%g ⋅ ‖𝒲(%s%s)‖₁", λ, get_name(x), suffix)
    end
    return StructuredOptimization.Term(1, NormL1(λ; threaded), expression, repr)
end
