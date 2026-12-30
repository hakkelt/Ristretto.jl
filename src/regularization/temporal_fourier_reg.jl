"""
    L1TemporalFourier(λ; time_dim = nothing)

Create the temporal Fourier sparsity regularization `λ‖𝓕ₜx‖₁`, where `𝓕ₜ` is the discrete Fourier
transform along `time_dim`.

# Arguments
- `λ`: a non-negative scalar, or an array of the size of the image. An array `λ` covers the whole
  image, so the reconstruction is not split into tasks over batch dimensions.
- `time_dim`: the temporal dimension, an `Integer` index or a `Symbol` name. By default the
  dimension named `:time` of a named image.
"""
struct L1TemporalFourier{T, D} <: Regularization
    λ::T
    time_dim::D
    function L1TemporalFourier(λ::T; time_dim::D = nothing) where {T, D}
        _check_λ(λ, "L1TemporalFourier")
        _check_dim_spec(time_dim, "time_dim")
        return new{T, D}(λ, time_dim)
    end
end

function get_operator(reg::L1TemporalFourier, x::AbstractArray; threaded::Bool = true)
    time_dim = get_time_dim(reg.time_dim, dims_of(x))
    num_threads = threaded ? Threads.nthreads() : 1
    F = DFT(unname(x), time_dim; num_threads)
    if x isa NamedDimsArray
        transformed_dimnames = ntuple(
            i -> i == time_dim ? :frequency : dimnames(x, i),
            ndims(x),
        )
        F = NamedDimsOp{dimnames(x), transformed_dimnames}(F)
    end
    return F
end

function get_affected_dims(reg::L1TemporalFourier, image_dims)
    reg.λ isa AbstractArray && return Tuple(image_dims)
    # Return the image_dims entry (a Symbol for named dimensions) rather than the index.
    return (image_dims[get_time_dim(reg.time_dim, image_dims)],)
end

# L1 norm is homogeneous of degree 1, so λ scales linearly (see scale_regularization docstring).
scale_regularization(reg::L1TemporalFourier, factor::Real) = L1TemporalFourier(reg.λ .* factor; time_dim = reg.time_dim)

_drop_dims(reg::L1TemporalFourier, dropped) = L1TemporalFourier(reg.λ; time_dim = _shift_dim(reg.time_dim, dropped))

bind_dimensions(reg::L1TemporalFourier, image_dims) = L1TemporalFourier(reg.λ; time_dim = get_time_dim(reg.time_dim, image_dims))

function materialize(reg::L1TemporalFourier, x::Variable{T}; threaded::Bool) where {T}
    _check_λ_size(reg, size(~x), "the image")
    R = real(T)
    λ = _storage_like(x, R.(reg.λ))
    op = get_operator(reg, ~x; threaded)
    repr = if reg.λ isa AbstractArray
        "‖Γ .* 𝓕ₜ$(get_name(x))‖₁"
    else
        @sprintf "%g ⋅ ‖𝓕ₜ%s‖₁" λ get_name(x)
    end
    return StructuredOptimization.Term(1, NormL1(λ; threaded), op * x, repr)
end
