"""
    add_noise(data; snr_db = nothing, noise_std = nothing, snr = nothing, signal_box = nothing,
              rng = Random.default_rng())
    add_noise(acq_info::AcquisitionInfo; snr_db = nothing, noise_std = nothing,
              rng = Random.default_rng())

Return `data` (k-space or an image) with complex white Gaussian noise added. `data` is an
`AbstractArray` (a `NamedDimsArray` keeps its names) or a [`PartitionedArray`](@ref). For an
`AcquisitionInfo`, the noise is added to its `kspace_data` (which must not be `nothing`) and a
copy of the acquisition is returned.

Exactly one noise level must be given, otherwise an `ArgumentError` is thrown:

- `snr_db`: signal-to-noise ratio in dB relative to the RMS of the data,
  `σ = rms(data) * 10^(-snr_db / 20)`.
- `noise_std`: the standard deviation `σ` of the complex noise, split evenly between the real and
  imaginary parts (each `𝒩(0, σ²/2)`).
- `snr`: an image-domain SNR as a plain ratio: the mean magnitude in a centered box of size
  `signal_box` voxels (see [`estimate_snr`](@ref)) over the per-component noise level. For images
  only; an `AcquisitionInfo` or a `PartitionedArray` does not accept it.

`rng` draws the noise (on the host, so a seed gives the same noise on every device).

# Examples

```julia
using Random: Xoshiro
phantom = zeros(ComplexF32, 64, 64)
phantom[20:44, 20:44] .= 1
noisy_image = add_noise(phantom; snr = 20, rng = Xoshiro(1))     # estimate_snr(noisy_image) ≈ 20
kspace = rand(ComplexF32, 64, 64, 4)
noisy_kspace = add_noise(kspace; snr_db = 20)
acq = AcquisitionInfo(kspace; image_size = (64, 64))
noisy_acq = add_noise(acq; noise_std = 0.01)
```
"""
function add_noise(
        kspace_data::AbstractArray;
        snr_db::Union{Real, Nothing} = nothing,
        noise_std::Union{Real, Nothing} = nothing,
        snr::Union{Real, Nothing} = nothing,
        signal_box = nothing,
        rng::AbstractRNG = Random.default_rng(),
    )
    _check_one_based("kspace_data", kspace_data)
    σ = _resolve_noise_std(kspace_data, snr_db, noise_std, snr, signal_box)
    raw = kspace_data isa NamedDimsArray ? NamedDims.unname(kspace_data) : kspace_data
    T = eltype(raw)
    # Drawn on the host with `rng`, so a seed gives the same noise on every storage, then moved
    # to the storage of the data.
    noise = (randn(rng, real(T), size(raw)) .+ im .* randn(rng, real(T), size(raw))) .* (real(T)(σ / sqrt(2)))
    noisy = raw .+ _to_storage_of(raw, noise)
    return kspace_data isa NamedDimsArray ? NamedDimsArray{dimnames(kspace_data)}(noisy) : noisy
end

# Partitioned k-space needs no special case beyond the bookkeeping: σ is resolved once over the
# whole acquisition, so the SNR means the same thing it does for a dense array, and the noise is
# then drawn per frame.
function add_noise(
        kspace_data::PartitionedArray;
        snr_db::Union{Real, Nothing} = nothing,
        noise_std::Union{Real, Nothing} = nothing,
        rng::AbstractRNG = Random.default_rng(),
    )
    σ = _resolve_noise_std(kspace_data, snr_db, noise_std)
    noisy = map(part -> add_noise(part; noise_std = σ, rng), parts(kspace_data))
    return PartitionedArray(noisy, kspace_data.ragged_dim, kspace_data.dimnames)
end

function add_noise(
        acq_info::AcquisitionInfo;
        snr_db::Union{Real, Nothing} = nothing,
        noise_std::Union{Real, Nothing} = nothing,
        snr::Union{Real, Nothing} = nothing,
        rng::AbstractRNG = Random.default_rng(),
    )
    # `snr` segments an image into foreground and background; a k-space array has neither.
    @argcheck isnothing(snr) "`snr` is an image-domain measure and cannot be targeted on k-space; use `snr_db` or `noise_std` here, or add the noise to the image before simulating"
    @argcheck !isnothing(acq_info.kspace_data) "acq_info.kspace_data must not be `nothing`"
    noisy_kspace = add_noise(acq_info.kspace_data; snr_db, noise_std, rng)
    return AcquisitionInfo(acq_info; kspace_data = noisy_kspace)
end

_resolve_noise_std(kspace_data::PartitionedArray, snr_db, noise_std, snr = nothing, signal_box = nothing) =
    _resolve_noise_std(to_array_partition(kspace_data), snr_db, noise_std, snr, signal_box)

function _resolve_noise_std(kspace_data, snr_db, noise_std, snr = nothing, signal_box = nothing)
    given = count(!isnothing, (snr_db, noise_std, snr))
    @argcheck given == 1 "exactly one of `snr_db`, `noise_std` or `snr` must be provided"
    if !isnothing(noise_std)
        return noise_std
    end
    if !isnothing(snr)
        @argcheck snr > 0 "`snr` must be positive"
        # `estimate_snr` reports `mean(signal box) / σ_component`, so the noise level per component
        # is `mean(signal box) / snr`; `σ` here is the standard deviation of the complex noise,
        # which is `√2` times the per-component one.
        return sqrt(2) * signal_box_mean(kspace_data, signal_box) / snr
    end
    raw = kspace_data isa NamedDimsArray ? NamedDims.unname(kspace_data) : kspace_data
    rms = norm(raw) / sqrt(length(raw))
    return rms * 10.0^(-snr_db / 20)
end
