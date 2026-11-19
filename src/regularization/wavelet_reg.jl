"""
	L1Wavelet(λ; wavelet = WT.db2, levels = 2, dims = nothing)

L1 wavelet regularization `λ‖𝒲x‖₁`, where `𝒲` is a 2D or 3D wavelet transform over the spatial
dimensions of the image, applied separately for every index of the other dimensions.

# Arguments
- `λ`: regularization weight, a real number, or an array of the size of the wavelet coefficients
  (`size(get_operator(reg, x), 1)`) to weight every coefficient separately. An array `λ` covers
  the whole image, so the reconstruction is then not split into tasks over batch dimensions.
- `wavelet`: the wavelet, a `WT` constant. Default `WT.db2` (Daubechies 2).
- `levels`: number of decomposition levels. Default `2`.
- `dims`: the dimensions the transform acts on.
  - `nothing` (default): the spatial dimensions the acquisition encodes — a 2D transform for a 2D
    acquisition, also a multi-slice one, and a 3D transform for a 3D acquisition;
  - `2` or `3`: the first two or three dimensions of the image;
  - a tuple of names or indices, which must be the leading dimensions of the image:
    `dims = (:x, :y)` transforms a 3D volume slice by slice, `dims = (:x, :y, :z)` applies a
    3D transform across the slices of a multi-slice acquisition.

  Outside `reconstruct` there is no acquisition to read this from: the default is a 2D transform
  for an image with two dimensions and for a named image without a `:z` dimension, and any other
  image needs `dims` given.

An image whose size is not divisible by `2^levels` is zero-padded to the next multiple.
"""
struct L1Wavelet{T, W, D} <: Regularization
    λ::T
    wavelet::W
    levels::Int
    dims::D
    function L1Wavelet(λ; wavelet = WT.db2, levels = 2, dims = nothing)
        _check_λ(λ, "L1Wavelet")
        check_spatial_dims(dims, "L1Wavelet")
        return new{typeof(λ), typeof(wavelet), typeof(dims)}(λ, wavelet, levels, dims)
    end
end

_with_dims(reg::L1Wavelet, dims) = L1Wavelet(reg.λ; wavelet = reg.wavelet, levels = reg.levels, dims)

# The wavelet transform of the first `N` dimensions of `x`, repeated over the others.
function _wavelet_operator(
        wavelet_type, levels::Int, ::Val{N}, x::AbstractArray{T}; threaded::Bool = true
    ) where {N, T}
    spatial_size = ntuple(i -> size(x, i), Val(N))
    divisions = 2^levels
    if any(!iszero, spatial_size .% divisions)
        padded_size = cld.(spatial_size, divisions) .* divisions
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
    L1Wavelet(reg.λ .* factor; wavelet = reg.wavelet, levels = reg.levels, dims = reg.dims)

bind_dimensions(reg::L1Wavelet, image_dims) = _with_dims(reg, _spatial_ndims(reg, image_dims))
default_spatial_dims(reg::L1Wavelet, n::Int) = reg.dims === nothing ? _with_dims(reg, n) : reg

function materialize(reg::L1Wavelet, x::Variable{T}; threaded::Bool) where {T}
    𝒲 = get_operator(reg, ~x; threaded)
    if reg.λ isa AbstractArray
        @argcheck size(reg.λ) == size(𝒲, 1) "L1Wavelet: an array λ must have the size of the wavelet coefficients $(size(𝒲, 1)), got $(size(reg.λ))"
        λ = _storage_like(x, convert(AbstractArray{real(T)}, reg.λ))
        repr = "‖Γ .* 𝒲$(get_name(x))‖₁"
    else
        λ = real(T)(reg.λ)
        repr = @sprintf "%g ⋅ ‖𝒲%s‖₁" λ get_name(x)
    end
    return StructuredOptimization.Term(1, NormL1(λ; threaded), 𝒲 * x, repr)
end
