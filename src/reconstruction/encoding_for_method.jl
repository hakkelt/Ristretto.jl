"""
    TemporalBasis(Φ::AbstractMatrix; time_dim = nothing)

Signal model of a dynamic series in a temporal subspace,
``x(r, t) = \\sum_{k=1}^K \\Phi(t, k) c(r, k)``: the optimization variable holds the coefficients
`c`, whose time dimension has size `K` instead of `Nt`.

# Arguments
- `Φ`: the `Nt × K` basis, `Nt` the number of time frames.
- `time_dim`: the time dimension of the image, as an index or a name. `nothing` (default) means the
  dimension named `:time`. A name, and so the default, requires named k-space data; for unnamed
  data pass the index, or an `ArgumentError` is thrown.

Regularizers act on the coefficients. Task splitting keeps the time dimension whole.
"""
struct TemporalBasis{T, M <: AbstractMatrix{T}, D} <: SignalModel
    Φ::M
    time_dim::D
    function TemporalBasis(Φ::M; time_dim::D = nothing) where {T, M <: AbstractMatrix{T}, D}
        _check_dim_spec(time_dim, "time_dim")
        return new{T, M, D}(Φ, time_dim)
    end
end

"""
    signal_model_operator(method::ReconstructionMethod, acq::AcquisitionInfo; threaded = true)
    signal_model_operator(model, acq::AcquisitionInfo; threaded = true)

Build the linear operator `ℳ` that maps the optimization variable of `method` (or of the signal
model `model`) to the image, or return `nothing` when there is none. Only [`TemporalBasis`](@ref)
has one: `ℳ` expands the coefficients into the image series, as a `NamedDimsOp` when the k-space is
named.
"""
signal_model_operator(::ReconstructionMethod, ::AcquisitionInfo; threaded::Bool = true) = nothing

function signal_model_operator(method::IterativeReconstruction, acq::AcquisitionInfo; threaded::Bool = true)
    return signal_model_operator(method.signal_model, acq; threaded)
end

signal_model_operator(::Nothing, ::AcquisitionInfo; threaded::Bool = true) = nothing
signal_model_operator(::SignalModel, ::AcquisitionInfo; threaded::Bool = true) = nothing

function signal_model_operator(model::TemporalBasis, acq::AcquisitionInfo; threaded::Bool = true)
    img_dims = get_image_dims(acq)
    img_size = get_image_size(acq)
    time_dim_idx = get_time_dim(model.time_dim, img_dims)
    Nt = size(model.Φ, 1)
    K = size(model.Φ, 2)
    @argcheck img_size[time_dim_idx] == Nt "TemporalBasis time frame count ($Nt) does not match acquisition time dimension size ($(img_size[time_dim_idx]))"

    coeff_size = ntuple(i -> i == time_dim_idx ? K : img_size[i], length(img_size))
    T = complex(eltype(model.Φ))
    at = _array_type_of(acq)
    Φᵀ = _to_storage_of(acq, Matrix(transpose(model.Φ)))

    ℳ = if time_dim_idx == length(img_size)
        _trailing_temporal_basis_op(T, img_size, coeff_size, Φᵀ, at; threaded)
    else
        _permuted_temporal_basis_op(T, img_size, coeff_size, time_dim_idx, Φᵀ, at; threaded)
    end

    if _has_dimnames(acq.kspace_data)
        in_dimnames = ntuple(i -> i == time_dim_idx ? :coeff : img_dims[i], length(img_dims))
        out_dimnames = img_dims
        ℳ = NamedDimsOp{in_dimnames, out_dimnames}(ℳ)
    end
    return ℳ
end

# `ℳ` for a trailing time dimension: the flat spatial dimension is `prod(img_size[1:end-1])` and
# `Φᵀ` (`K × Nt`) multiplies along the last axis.
function _trailing_temporal_basis_op(T, img_size, coeff_size, Φᵀ, at; threaded)
    K, Nt = size(Φᵀ)
    N_spatial = prod(img_size[1:(end - 1)])
    R_in = Reshape(Eye(T, (N_spatial, K); array_type = at), coeff_size...)
    L = LMatrixOp(T, (N_spatial, K), Φᵀ; threaded)
    R_out = Reshape(Eye(T, (N_spatial, Nt); array_type = at), img_size...)
    return R_out * (L * R_in')
end

# `ℳ` for any other time dimension: permute it to the trailing axis, multiply, permute back.
# `perm` moves the time/coeff axis to the last position (output dim time_dim_idx..N-1 come from
# input time_dim_idx+1..N, output dim N from input time_dim_idx); `inv_perm` is its inverse and
# restores the original axis order.
function _permuted_temporal_basis_op(T, img_size, coeff_size, time_dim_idx, Φᵀ, at; threaded)
    K, Nt = size(Φᵀ)
    N = length(img_size)
    perm = ntuple(i -> i < time_dim_idx ? i : (i == N ? time_dim_idx : i + 1), N)
    inv_perm = ntuple(i -> i == time_dim_idx ? N : (i >= time_dim_idx ? i - 1 : i), N)
    perm_img_size = ntuple(i -> img_size[perm[i]], length(img_size))
    perm_coeff_size = ntuple(i -> coeff_size[perm[i]], length(coeff_size))

    N_spatial = prod(perm_img_size[1:(end - 1)])
    P_in = PermuteDims(T, coeff_size, perm; array_type = at)
    R_in = Reshape(Eye(T, (N_spatial, K); array_type = at), perm_coeff_size...)
    L = LMatrixOp(T, (N_spatial, K), Φᵀ; threaded)
    R_out = Reshape(Eye(T, (N_spatial, Nt); array_type = at), perm_img_size...)
    P_out = PermuteDims(T, perm_img_size, inv_perm; array_type = at)
    return P_out * R_out * L * R_in' * P_in
end

# `dims = nothing` on a spatial regularization stands for the dimensions the acquisition encodes.
default_spatial_dims(method::ReconstructionMethod, ::AcquisitionInfo) = method
function default_spatial_dims(method::IterativeReconstruction, acq::AcquisitionInfo)
    return _with_regularization(method, default_spatial_dims(method.regularization, acq.is3D ? 3 : 2))
end

# Dimension queries for signal models and methods

# The method a task of a split reconstruction runs, whose image lacks the dimensions `dropped`.
_drop_dims(method::ReconstructionMethod, dropped) = method
_drop_dims(method::IterativeReconstruction, dropped) = _with_regularization(
    method, _drop_dims(method.regularization, dropped); signal_model = _drop_dims(method.signal_model, dropped)
)
_drop_dims(model::Union{Nothing, SignalModel}, dropped) = model
_drop_dims(model::TemporalBasis, dropped) = TemporalBasis(model.Φ; time_dim = _shift_dim(model.time_dim, dropped))

get_affected_dims(::Nothing, image_dims) = ()
get_affected_dims(model::TemporalBasis, image_dims) = (image_dims[get_time_dim(model.time_dim, image_dims)],)
get_affected_dims(::KSpaceToImage, image_dims) = image_dims

"""
    variable_size(model, acq::AcquisitionInfo) -> Tuple

Return the size of the optimization variable under the signal model `model` (`nothing` for none:
the image size). See [`SignalModel`](@ref).
"""
variable_size(method::IterativeReconstruction, acq::AcquisitionInfo) = variable_size(method.signal_model, acq)
variable_size(::Nothing, acq::AcquisitionInfo) = get_image_size(acq)
function variable_size(model::TemporalBasis, acq::AcquisitionInfo)
    img_size = get_image_size(acq)
    t_idx = get_time_dim(model.time_dim, get_image_dims(acq))
    return ntuple(i -> i == t_idx ? size(model.Φ, 2) : img_size[i], length(img_size))
end
function variable_size(::KSpaceToImage, acq::AcquisitionInfo)
    # `KSpaceToImage` optimizes over a *full, dense* k-space grid, which the partitioned layout is
    # precisely not.
    _reject_partitioned(acq.kspace_data, "the KSpaceToImage signal model")
    img_sz = get_image_size(acq)
    return (img_sz[1], img_sz[2], size(acq.kspace_data)[3:end]...)
end

"""
    output_dims(model, acq::AcquisitionInfo) -> Tuple

Return the dimension names of the image a reconstruction with the signal model `model` returns
(`nothing` for none). See [`SignalModel`](@ref).
"""
output_dims(method::IterativeReconstruction, acq::AcquisitionInfo) = output_dims(method.signal_model, acq)
output_dims(::Nothing, acq::AcquisitionInfo) = get_image_dims(acq)
output_dims(::TemporalBasis, acq::AcquisitionInfo) = get_image_dims(acq)
output_dims(model::KSpaceToImage, acq::AcquisitionInfo) = _coil_output(model.coil_combination, acq, get_image_dims(acq), :coil)

"""
    model_encoding_operator(model, acq::AcquisitionInfo; threaded::Bool)

Return the operator mapping the optimization variable under `model` to the measured k-space:
- `nothing`: the encoding operator `𝒜`;
- `TemporalBasis`: `𝒜 * ℳ`, with `ℳ` expanding the subspace coefficients into the image series;
- `KSpaceToImage`: the subsampling operator `𝒫` (the variable is the k-space).
"""
function model_encoding_operator(::Nothing, acq::AcquisitionInfo; threaded::Bool)
    return get_encoding_operator(acq; threaded)
end

function model_encoding_operator(model::TemporalBasis, acq::AcquisitionInfo; threaded::Bool)
    𝒜 = get_encoding_operator(acq; threaded)
    ℳ = signal_model_operator(model, acq; threaded)
    if 𝒜 isa NamedDimsOp && ℳ isa NamedDimsOp
        @argcheck dimnames(𝒜, 2) == dimnames(ℳ, 1) "signal model codomain does not match encoding operator domain"
    end
    return 𝒜 * ℳ
end

function model_encoding_operator(::KSpaceToImage, acq::AcquisitionInfo; threaded::Bool)
    isnothing(acq.subsampling) || return get_subsampling_operator(acq; threaded)
    raw = unname(acq.kspace_data)
    P = Eye(eltype(raw), size(raw)...; array_type = _array_type_of(raw))
    return _has_dimnames(acq.kspace_data) ?
        NamedDimsOp{dimnames(acq.kspace_data), dimnames(acq.kspace_data)}(P) : P
end

"""
    apply_signal_model(model, x̂, acq::AcquisitionInfo; threaded::Bool)

Map a solved optimization variable `x̂` to the output image: identity for `nothing`, `ℳ * x̂` for
`TemporalBasis`, and an inverse Fourier transform + coil combination for `KSpaceToImage`.
"""
apply_signal_model(::Nothing, x̂, ::AcquisitionInfo; threaded::Bool) = x̂
function apply_signal_model(model::TemporalBasis, x̂, acq::AcquisitionInfo; threaded::Bool)
    return signal_model_operator(model, acq; threaded) * x̂
end
function apply_signal_model(model::KSpaceToImage, x̂, acq::AcquisitionInfo; threaded::Bool)
    return _kspace_to_image(x̂, model.coil_combination, acq.sensitivity_maps, acq; threaded)
end

"""
    build_encoding_operator(acq::AcquisitionInfo, method::ReconstructionMethod; threaded = true)

Build the operator mapping `method`'s optimization variable to the measured k-space: the
[`model_encoding_operator`](@ref) of its signal model, or the encoding operator `𝒜` for a method
without one (every method other than `IterativeReconstruction`).
"""
function build_encoding_operator(
        acq::AcquisitionInfo,
        method::ReconstructionMethod;
        threaded::Bool = true,
    )
    model = method isa IterativeReconstruction ? method.signal_model : nothing
    return model_encoding_operator(model, acq; threaded)
end

_algorithm_maxit(alg::ProximalAlgorithms.IterativeAlgorithm) = alg.maxit
_algorithm_maxit(algs::Tuple) = minimum(_algorithm_maxit, algs)
_algorithm_maxit(_) = 100
