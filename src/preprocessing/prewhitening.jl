"""
    estimate_noise_covariance(noise_data::AbstractArray; coil_dim = nothing)

Estimate the inter-coil noise covariance matrix ``\\Psi \\in \\mathbb{C}^{N_c \\times N_c}`` from a pure-noise
k-space or calibration acquisition.

# Arguments
- `noise_data`: Multi-coil noise acquisition array.
- `coil_dim`: (optional) Dimension index or name of the receiver coils. By default it is the
  `:coil` dimension of named data, else the last dimension of a 2-dimensional `(samples, coils)`
  array, dimension 4 of an array with four or more dimensions and dimension 3 otherwise.
"""
function estimate_noise_covariance(noise_data::AbstractArray; coil_dim = nothing)
    _check_one_based("noise_data", noise_data)
    n = ndims(noise_data)
    c_idx = _resolve_coil_dim(noise_data, coil_dim; fallback = n == 2 ? 2 : (n >= 4 ? 4 : 3))

    Nc = size(noise_data, c_idx)
    # Permute coil dimension to first dimension and flatten remaining dimensions
    perm = _front_perm(c_idx, ndims(noise_data))
    perm_data = permutedims(unname(noise_data), perm)
    flat_noise = reshape(perm_data, Nc, :)
    Nsamples = size(flat_noise, 2)
    @argcheck Nsamples > 0 "Noise acquisition has no samples"

    Ψ = (flat_noise * flat_noise') ./ Nsamples
    return Ψ
end

"""
    prewhiten(acq::AcquisitionInfo)
    prewhiten(acq::AcquisitionInfo, Ψ::AbstractMatrix)
    prewhiten(data::AbstractArray, Ψ::AbstractMatrix; coil_dim = nothing)

Prewhitens multi-coil k-space data (and sensitivity maps if present) using the noise covariance matrix ``\\Psi``.
Applies ``L^{-1}`` where ``\\Psi = L L^*`` is the Cholesky factorization of the noise covariance.

An acquisition's [`extra_profiles`](@ref) are whitened with the same matrix and kept, so the noise
groups afterwards hold white noise of unit variance. Without `Ψ`, the covariance is estimated with
[`estimate_noise_covariance`](@ref) from the samples of all the acquisition's `:noise` groups
together; an acquisition without one throws.

Frames holding different numbers of samples (a [`PartitionedArray`](@ref)) are whitened frame by
frame with the same matrix; `data` may be one too.

For an acquisition the coil axes of the k-space and of the maps are their `:coil` dimensions, else
the axis that follows the sample axes of the k-space and the spatial axes of the maps. For an array,
`coil_dim` names or indexes the coil axis; by default it is the `:coil` dimension of named data,
else dimension 4 of data with four or more dimensions and dimension 3 otherwise.
"""
function prewhiten(acq::AcquisitionInfo, Ψ::AbstractMatrix)
    whitened_ksp = prewhiten(acq.kspace_data, Ψ; coil_dim = _kspace_coil_dim(acq))
    whitened_sens = isnothing(acq.sensitivity_maps) ? nothing :
        prewhiten(acq.sensitivity_maps, Ψ; coil_dim = _maps_coil_dim(acq))
    extra = ProfileGroup[_with_samples(g, prewhiten(g.samples, Ψ; coil_dim = 2)) for g in acq.extra_profiles]
    return AcquisitionInfo(acq; kspace_data = whitened_ksp, sensitivity_maps = whitened_sens, extra_profiles = extra)
end

function prewhiten(acq::AcquisitionInfo)
    noise = extra_profiles(acq, :noise)
    @argcheck !isempty(noise) "this acquisition carries no :noise profiles to estimate the noise covariance from; pass the covariance, prewhiten(acq, Ψ)"
    # The covariance is a small coil-by-coil matrix, estimated on the host.
    flat = reduce(hcat, (reshape(permutedims(_to_host(g.samples), (2, 1, 3)), size(g.samples, 2), :) for g in noise))
    return prewhiten(acq, estimate_noise_covariance(flat; coil_dim = 1))
end

function prewhiten(data::AbstractArray, Ψ::AbstractMatrix; coil_dim = nothing)
    _check_one_based("data", data)
    _check_one_based("the noise covariance", Ψ)
    c_idx = _resolve_coil_dim(data, coil_dim)

    Nc = size(data, c_idx)
    @argcheck size(Ψ, 1) == Nc && size(Ψ, 2) == Nc "Noise covariance size $(size(Ψ)) does not match coil count $Nc"

    L = cholesky(Hermitian(Ψ)).L
    orig_dims = size(data)
    perm = _front_perm(c_idx, ndims(data))
    inv_perm = _front_inv_perm(c_idx, ndims(data))

    perm_data = permutedims(unname(data), perm)
    flat_data = reshape(perm_data, Nc, :)
    # On a device the small coil-by-coil inverse is formed on the host and applied as one product.
    whitened_flat = _is_device(data) ? _to_storage_of(data, Matrix(inv(L))) * flat_data : L \ flat_data
    whitened_perm = reshape(whitened_flat, size(perm_data))
    whitened_data = permutedims(whitened_perm, inv_perm)

    if data isa NamedDimsArray
        return NamedDimsArray{dimnames(data)}(whitened_data)
    else
        return whitened_data
    end
end

prewhiten(data::PartitionedArray, Ψ::AbstractMatrix; coil_dim = nothing) =
    PartitionedArray(map(part -> prewhiten(part, Ψ; coil_dim), parts(data)), ragged_dim(data), data.dimnames)
