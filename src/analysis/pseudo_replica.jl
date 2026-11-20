"""
    pseudo_replica(
        acq::AcquisitionInfo,
        method::ReconstructionMethod = DirectReconstruction();
        replicas::Integer = 64,
        noise_std::Real = 1.0,
        rng::AbstractRNG = Random.default_rng(),
        kwargs...,
    )

Computes Monte Carlo pseudo-replica noise propagation (Robson et al. 2008, MRM 60:895-907).
Reconstructs `replicas` realizations of the k-space data, each with complex Gaussian noise of
standard deviation `noise_std` added, and returns `(; mean, std, snr, g_factor)`: the voxel-wise
mean and standard deviation over the replicas, the SNR map `abs.(mean) ./ std`, and the g-factor
map.

The g-factor is `std / (σ₀ √R)`, where `σ₀ = noise_std / √N` is the image noise of a fully sampled
single-coil reconstruction on the `N` voxels of `acq.image_size` and `R` the acceleration: the
number of voxels over the number of acquired samples per frame. It is defined for Cartesian
acquisitions only; for a non-Cartesian one, which has no fully sampled reference, `g_factor` is
`nothing`.

`kwargs` are passed on to [`reconstruct`](@ref). `scaling` must be fixed (`FixedScaling()` or
`NoScaling()`, the default here) so that the noise variance is the same for every replica.
"""
function pseudo_replica(
        acq::AcquisitionInfo,
        method::ReconstructionMethod = DirectReconstruction();
        replicas::Integer = 64,
        noise_std::Real = 1.0,
        rng::AbstractRNG = Random.default_rng(),
        kwargs...,
    )
    _reject_partitioned(acq.kspace_data, "the pseudo-replica analysis")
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

    raw_ksp = unname(acq.kspace_data)
    T = eltype(raw_ksp)
    ksp_size = size(raw_ksp)

    results = Array{Any}(undef, replicas)
    with_progress(outer_verbosity, replicas; desc = "Replicas ") do verbosity
        tick = progress_tick(verbosity)
        for i in 1:replicas
            # Drawn on the host, so that a seeded `rng` gives the same replicas on every device.
            noise = (randn(rng, real(T), ksp_size) .+ im .* randn(rng, real(T), ksp_size)) .* (real(T)(noise_std / sqrt(2)))
            replica_ksp = raw_ksp .+ _to_storage_of(raw_ksp, noise)
            if acq.kspace_data isa NamedDimsArray
                replica_ksp = NamedDimsArray{dimnames(acq.kspace_data)}(replica_ksp)
            end
            replica_acq = AcquisitionInfo(acq; kspace_data = replica_ksp)
            results[i] = reconstruct(replica_acq, method; config_kwargs...)
            isnothing(tick) || tick()
        end
    end

    images = [parent(r) for r in results]
    mean_img = sum(unname, images) ./ replicas
    diff_sq_sum = sum(abs2.(unname(r) .- mean_img) for r in images)
    std_img = sqrt.(diff_sq_sum ./ (replicas - 1))
    snr_img = abs.(mean_img) ./ std_img
    g_factor = _pseudo_replica_g_factor(acq, std_img, noise_std)

    first_img = first(images)
    first_img isa NamedDimsArray || return (mean = mean_img, std = std_img, snr = snr_img, g_factor = g_factor)
    named(a) = isnothing(a) ? a : NamedDimsArray{dimnames(first_img)}(a)
    return (mean = named(mean_img), std = named(std_img), snr = named(snr_img), g_factor = named(g_factor))
end

_pseudo_replica_g_factor(::NonCartesianAcquisitionInfo, std_img, noise_std) = nothing
function _pseudo_replica_g_factor(acq::CartesianAcquisitionInfo, std_img, noise_std)
    N = prod(acq.image_size)
    # Acquired samples per frame: the extent of the subsampled k-space axes, which holds the same
    # count for every frame (ragged frames are rejected above).
    n_sampled = isnothing(acq.subsampling) ? N :
        prod(size(acq.kspace_data, i) for i in 1:_get_subsampled_dims_count(acq.subsampling))
    ref_std = noise_std / sqrt(N)
    return std_img ./ (ref_std * sqrt(N / n_sampled))
end
