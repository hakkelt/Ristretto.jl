"""
    pseudo_replica(
        acq::AcquisitionInfo,
        method::ReconstructionMethod = DirectReconstruction();
        replicas::Integer = 64,
        noise_std::Real = 1.0,
        rng::AbstractRNG = Random.default_rng(),
        reference::Union{Nothing, AcquisitionInfo} = nothing,
        kwargs...,
    )

Estimate noise propagation through a reconstruction by Monte Carlo pseudo-replicas (Robson et al.,
MRM 60:895-907, 2008). Reconstructs `replicas` realizations of the k-space data, each with complex Gaussian noise of
standard deviation `noise_std` added, and returns `(; mean, std, snr, g_factor)`: the voxel-wise
mean and standard deviation over the replicas, the SNR map `abs.(mean) ./ std`, and the g-factor
map.

The g-factor is `std / (σ_ref √R)`, with `R` the acceleration: the number of samples per frame of
the fully sampled acquisition over that of `acq`.

- With `reference`, a fully sampled acquisition of the same object (the same image size and
  coils), `σ_ref` is the standard deviation of `reference` reconstructed the same way, from
  `replicas` replicas with the same `noise_std`. This is Robson's definition and holds for any
  acquisition, coil combination and method; `R` counts the samples of `reference`.
- Without it, for a Cartesian acquisition, `σ_ref = noise_std / √N` on the `N` voxels of
  `acq.image_size`, the noise of a fully sampled single-coil reconstruction, and `R` is `N` over
  the acquired samples. This is exact for one coil, or for coil combination with sensitivity maps
  whose `Σ|S|²` is one at every voxel.
- Without it, for a non-Cartesian acquisition, `g_factor` is `nothing`.

For frames holding different numbers of samples (a [`PartitionedArray`](@ref) k-space), `R` is
counted per frame.

`kwargs` are passed on to [`reconstruct`](@ref). `scaling` must be a `FixedScaling(scale)` or
`NoScaling()` (the default here), so that every replica is scaled the same; any other scaling
throws an `ArgumentError`. `replicas` must be at least 2.

# Examples

```julia
using Random: Xoshiro
phantom = zeros(ComplexF32, 51, 51)
phantom[15:37, 15:37] .= 1
pattern = create_sampling_pattern(RegularLatticeSampling(2; center_fraction = 0.2), (32, 32))
acq = simulate_acquisition(phantom, AcquisitionInfo(; subsampling = pattern, image_size = (32, 32)))
result = pseudo_replica(acq; replicas = 8, noise_std = 0.01, rng = Xoshiro(1))
result.g_factor
```
"""
function pseudo_replica(
        acq::AcquisitionInfo,
        method::ReconstructionMethod = DirectReconstruction();
        replicas::Integer = 64,
        noise_std::Real = 1.0,
        rng::AbstractRNG = Random.default_rng(),
        reference::Union{Nothing, AcquisitionInfo} = nothing,
        kwargs...,
    )
    @argcheck replicas >= 2 "Number of pseudo-replicas must be at least 2"

    config_kwargs = Dict{Symbol, Any}(kwargs)
    if !haskey(config_kwargs, :scaling)
        config_kwargs[:scaling] = NoScaling()
    end
    # Replicas are quiet by default -- a per-replica log repeated 64 times is noise. A
    # `ProgressBar` belongs to the replica loop rather than to each individual reconstruction, so
    # it is lifted out here; an explicitly requested `Verbose` is left on each reconstruction,
    # which is what asking for the log means.
    outer_verbosity = as_verbosity(get(config_kwargs, :verbosity, Silent()))
    config_kwargs[:verbosity] = outer_verbosity isa Verbose ? outer_verbosity : Silent()
    norm_mode = config_kwargs[:scaling]
    @argcheck norm_mode isa Union{FixedScaling, NoScaling} "pseudo_replica requires FixedScaling or NoScaling to preserve noise variance across replicas (got $(typeof(norm_mode)))"

    isnothing(reference) || _check_reference(acq, reference)

    total = isnothing(reference) ? replicas : 2 * replicas
    images, ref_images = with_progress(outer_verbosity, total; desc = "Replicas ") do verbosity
        tick = progress_tick(verbosity)
        imgs = _replica_images(acq, method, replicas, noise_std, rng, config_kwargs, tick)
        refs = isnothing(reference) ? nothing :
            _replica_images(reference, method, replicas, noise_std, rng, config_kwargs, tick)
        imgs, refs
    end

    mean_img, std_img = _replica_mean_std(images)
    snr_img = abs.(mean_img) ./ std_img
    g_factor = if isnothing(reference) || isnothing(ref_images)
        _pseudo_replica_g_factor(acq, std_img, noise_std)
    else
        _, ref_std = _replica_mean_std(ref_images)
        @argcheck size(ref_std) == size(std_img) "the reference reconstructs to size $(size(ref_std)), the acquisition to $(size(std_img)); they must image the same grid with the same coils and batch axes"
        std_img ./ (ref_std .* sqrt.(_samples_per_frame(reference) ./ _samples_per_frame(acq, std_img)))
    end

    first_img = first(images)
    first_img isa NamedDimsArray || return (mean = mean_img, std = std_img, snr = snr_img, g_factor = g_factor)
    named(a) = isnothing(a) ? a : NamedDimsArray{dimnames(first_img)}(a)
    return (mean = named(mean_img), std = named(std_img), snr = named(snr_img), g_factor = named(g_factor))
end

function _check_reference(acq, reference)
    _reject_partitioned(reference.kspace_data, "the pseudo-replica reference")
    @argcheck reference.image_size == acq.image_size "the reference has image_size $(reference.image_size), the acquisition $(acq.image_size)"
    if reference isa CartesianAcquisitionInfo
        @argcheck isnothing(reference.subsampling) || _samples_per_frame(reference) == prod(reference.image_size) "the reference must be fully sampled; it holds $(_samples_per_frame(reference)) of $(prod(reference.image_size)) samples per frame"
    end
    return nothing
end

# Reconstructions of `replicas` noisy copies of `acq`, as plain arrays. The noise is drawn on the
# host, so that a seeded `rng` gives the same replicas on every device.
function _replica_images(acq, method, replicas, noise_std, rng, config_kwargs, tick)
    return map(1:replicas) do _
        replica_ksp = _with_noise(acq.kspace_data, noise_std, rng)
        img = parent(reconstruct(AcquisitionInfo(acq; kspace_data = replica_ksp), method; config_kwargs...))
        isnothing(tick) || tick()
        img
    end
end

function _with_noise(ksp, noise_std, rng)
    raw = unname(ksp)
    T = eltype(raw)
    noise = (randn(rng, real(T), size(raw)) .+ im .* randn(rng, real(T), size(raw))) .* (real(T)(noise_std / sqrt(2)))
    return _rewrap_like(ksp, raw .+ _to_storage_of(raw, noise))
end
_with_noise(ksp::PartitionedArray, noise_std, rng) =
    PartitionedArray(map(part -> _with_noise(part, noise_std, rng), parts(ksp)), ragged_dim(ksp), ksp.dimnames)

function _replica_mean_std(images)
    n = length(images)
    mean_img = sum(unname, images) ./ n
    std_img = sqrt.(sum(abs2.(unname(r) .- mean_img) for r in images) ./ (n - 1))
    return mean_img, std_img
end

# Acquired k-space samples per frame: the extent of the sample axes of the k-space.
_samples_per_frame(acq::AcquisitionInfo) = _sample_count(acq.kspace_data, _get_sample_dims_count(acq))
_sample_count(ksp, nsample) = prod(size(unname(ksp), i) for i in 1:nsample; init = 1)

# The same, shaped to broadcast against the image `img` reconstructed from `acq`: one number, or,
# for frames holding different numbers of samples, one count per frame along the last image axis,
# which is the frame axis.
function _samples_per_frame(acq::AcquisitionInfo, img)
    ksp = acq.kspace_data
    ksp isa PartitionedArray || return _samples_per_frame(acq)
    counts = [_sample_count(part, _get_sample_dims_count(acq)) for part in parts(ksp)]
    @argcheck size(img, ndims(img)) == length(counts) "the image's last axis has $(size(img, ndims(img))) entries, the k-space $(length(counts)) frames"
    return _to_storage_of(img, reshape(real(eltype(img)).(counts), ntuple(_ -> 1, ndims(img) - 1)..., length(counts)))
end

_pseudo_replica_g_factor(::NonCartesianAcquisitionInfo, std_img, noise_std) = nothing
function _pseudo_replica_g_factor(acq::CartesianAcquisitionInfo, std_img, noise_std)
    N = prod(acq.image_size)
    ref_std = noise_std / sqrt(N)
    return std_img ./ (ref_std .* sqrt.(N ./ _samples_per_frame(acq, std_img)))
end
