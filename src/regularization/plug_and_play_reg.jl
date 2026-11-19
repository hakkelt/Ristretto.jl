"""
	DenoiserProx(denoiser, strength, complex_handling, spatial_size, num_batch)

Proximable function whose proximal operator is an arbitrary image denoiser, as used by plug-and-play priors.

This is the function behind [`PlugAndPlay`](@ref). It is *not* the proximal operator of any function that is
known in closed form, so `DenoiserProx(...)(x)` returns `NaN`: the value of the implicit prior is unavailable.
Solvers that only need the prox and do not require it to belong to a convex function (`ISTA`, `ADMM`) work
with it; `FISTA` requires its proximable term to be convex and rejects it at parse time, and solvers that
compare objective values across iterations (`PANOC`, `PANOCplus`, `ZeroFPR`) do not work either.
"""
struct DenoiserProx{D, R <: Real, N}
    denoiser::D
    strength::R
    complex_handling::Symbol
    spatial_size::NTuple{N, Int}
    num_batch::Int
    function DenoiserProx(
            denoiser::D, strength::R, complex_handling::Symbol, spatial_size::NTuple{N, Integer}, num_batch::Integer
        ) where {D, R <: Real, N}
        _check_pnp_args(strength, complex_handling)
        return new{D, R, N}(denoiser, strength, complex_handling, spatial_size, num_batch)
    end
end

function _check_pnp_args(strength, complex_handling)
    @argcheck strength isa Real "strength must be a scalar"
    @argcheck strength >= 0 "strength must be non-negative"
    @argcheck complex_handling in (:split, :magnitude, :native) "complex_handling must be :split, :magnitude or :native, got :$complex_handling"
    return nothing
end

# The prior behind a denoiser is generally unknown, so nothing may be claimed about it. In particular it is
# not assumed convex: plug-and-play convergence results rest on the denoiser being non-expansive, not on
# convexity of any underlying function.
ProximalCore.is_convex(::Type{<:DenoiserProx}) = false
ProximalCore.is_smooth(::Type{<:DenoiserProx}) = false
ProximalCore.is_separable(::Type{<:DenoiserProx}) = false

(f::DenoiserProx)(x) = real(eltype(x))(NaN)

_pnp_reshaped(f::DenoiserProx, x) = reshape(x, f.spatial_size..., f.num_batch)

function ProximalCore.prox!(y, f::DenoiserProx, x, gamma)
    # The denoiser is parameterized by an assumed noise standard deviation. For the proximal step of a
    # penalty of weight λ with step size γ the effective noise level is sqrt(γλ); `strength` plays the role
    # of sqrt(λ), so that halving `strength` halves the noise level the denoiser is told to remove.
    σ = f.strength * sqrt(gamma)
    xr = _pnp_reshaped(f, x)
    yr = _pnp_reshaped(f, y)
    for batch in 1:(f.num_batch)
        slice = selectdim(xr, ndims(xr), batch)
        out = selectdim(yr, ndims(yr), batch)
        copyto!(out, _denoise(f, collect(slice), σ))
    end
    return real(eltype(x))(NaN)
end

_denoise(f::DenoiserProx, slice::AbstractArray{<:Real}, σ) = f.denoiser(slice, σ)

function _denoise(f::DenoiserProx, slice::AbstractArray{<:Complex}, σ)
    f.complex_handling === :native && return f.denoiser(slice, σ)
    if f.complex_handling === :split
        return complex.(f.denoiser(real.(slice), σ), f.denoiser(imag.(slice), σ))
    end
    # :magnitude -- denoise the magnitude and keep the original phase, which is the usual choice when the
    # denoiser was trained on magnitude images and the phase is smooth anyway.
    magnitude = f.denoiser(abs.(slice), σ)
    return magnitude .* cis.(angle.(slice))
end

"""
	PlugAndPlay(denoiser; complex_handling, strength = 1, dims = nothing)

Create a plug-and-play regularization term: the proximal operator of the regularizer is replaced by an
off-the-shelf image `denoiser`, so that any denoiser can act as an implicit image prior in an iterative
reconstruction.

# Arguments
- `denoiser`: A callable `denoiser(image, σ)` returning a denoised copy of `image`, where `σ` is the noise
  standard deviation to remove. It is called once per batch slice (see `dims`).
- `strength`: (optional) Scales the noise level handed to the denoiser: the prox at step size `γ` calls the
  denoiser with `σ = strength * sqrt(γ)`. This is the tuning knob that plays the role of `λ` in an explicit
  penalty; larger values denoise more aggressively.
- `complex_handling`: How to apply the denoiser to a complex image; there is no default, since the right
  choice depends on what the denoiser was trained on. `:magnitude` denoises the magnitude and keeps the
  phase, `:split` denoises the real and imaginary parts separately, and `:native` passes the complex
  array to the denoiser unchanged. A real image is passed unchanged whatever the choice.
- `dims`: (optional) the leading dimensions forming one image for the denoiser, as for
  [`L1Wavelet`](@ref): by default the spatial dimensions the acquisition encodes, so a 2D denoiser
  for a 2D acquisition and a 3D one for a 3D acquisition. Every dimension after them is looped over.

# Notes
- Plug-and-play priors were introduced by Venkatakrishnan, Bouman & Wohlberg, *Plug-and-play priors for model
  based reconstruction*, GlobalSIP 2013, and applied to MRI by, among others, Ahmad et al., *Plug-and-play
  methods for magnetic resonance imaging*, IEEE Signal Process Mag 2020. Common choices of `denoiser` are
  BM3D and learned denoisers (DnCNN and successors).
- The implicit prior has no value function, so the objective reported by the solvers is `NaN` and any
  convergence check based on the objective is meaningless. Convergence is a fixed-point property here, not a
  descent property. Use `ISTA` or `ADMM`; `FISTA` requires its proximable term to be convex (`is_convex`
  is deliberately `false` here, since a generic denoiser is not provably convex) and rejects it at parse
  time, and the line-search algorithms (`PANOC`, `PANOCplus`, `ZeroFPR`) require objective values and will
  not work either.
- Convergence guarantees for plug-and-play require the denoiser to be non-expansive (and, for the strongest
  results, a proximal operator of a convex function itself). Ordinary denoisers satisfy neither exactly, so
  the iteration can in principle stall or oscillate; in practice a moderate `strength` and a bounded number
  of iterations is what makes it work.
- No denoiser is bundled with this package. Anything callable works, e.g.
  `PlugAndPlay((img, σ) -> bm3d(img, σ); complex_handling = :magnitude, strength = 0.05)` with BM3D.jl,
  or a wrapper around a neural network.
- A soft-thresholding "denoiser" that thresholds at `σ²` has the proximal operator of
  `L1Image(strength^2)` under `:magnitude` handling, which makes it a useful sanity check: an `ISTA`
  reconstruction with it matches one with `L1Image(strength^2)` to rounding error, whatever the data
  `scaling`. The two differ when task splitting rescales the terms of one slice: `strength`, a noise
  level, is multiplied by the factor, so the threshold `strength²` by its square, while the `λ` of
  `L1Image` is multiplied by the factor itself.

# Example
```julia
julia> soft_threshold(img, σ) = sign.(img) .* max.(abs.(img) .- σ^2, 0);

julia> reg = PlugAndPlay(soft_threshold; complex_handling = :magnitude, strength = sqrt(0.1));
```
"""
struct PlugAndPlay{D, T, S} <: Regularization
    denoiser::D
    strength::T
    complex_handling::Symbol
    dims::S
    function PlugAndPlay(
            denoiser::D; complex_handling::Symbol, strength::T = 1, dims::S = nothing
        ) where {D, T, S}
        _check_pnp_args(strength, complex_handling)
        check_spatial_dims(dims, "PlugAndPlay")
        return new{D, T, S}(denoiser, strength, complex_handling, dims)
    end
end

get_operator(::PlugAndPlay, x::AbstractArray; threaded::Bool = true) = identity_operator(x)

_with_dims(reg::PlugAndPlay, dims) =
    PlugAndPlay(reg.denoiser; strength = reg.strength, complex_handling = reg.complex_handling, dims)

# The denoiser sees the leading dimensions jointly; the rest are looped over and stay splittable.
get_affected_dims(reg::PlugAndPlay, image_dims) = image_dims[1:_spatial_ndims(reg, image_dims)]

# The denoiser is a black box: nothing is known about how its output scales with its input, so the noise
# level it is asked to remove is scaled with the image instead (σ has the units of the image).
scale_regularization(reg::PlugAndPlay, factor::Real) = PlugAndPlay(
    reg.denoiser; strength = reg.strength * factor, complex_handling = reg.complex_handling,
    dims = reg.dims
)

bind_dimensions(reg::PlugAndPlay, image_dims) = _with_dims(reg, _spatial_ndims(reg, image_dims))
default_spatial_dims(reg::PlugAndPlay, n::Int) = reg.dims === nothing ? _with_dims(reg, n) : reg

function materialize(reg::PlugAndPlay, x::Variable{T}; threaded::Bool) where {T}
    x_val = ~x
    n_spatial = _spatial_ndims(reg, dims_of(x_val))
    spatial_size = NTuple{n_spatial, Int}(size(x_val)[1:n_spatial])
    num_batch = prod(size(x_val)[(n_spatial + 1):end]; init = 1)
    f = DenoiserProx(reg.denoiser, real(T)(reg.strength), reg.complex_handling, spatial_size, num_batch)
    op = get_operator(reg, x_val; threaded)
    repr = @sprintf "PnP[σ=%g√γ](%s)" real(T)(reg.strength) get_name(x)
    return StructuredOptimization.Term(1, f, op * x, repr)
end
