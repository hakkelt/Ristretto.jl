"""
    _cartesian_fourier_op(acq::CartesianAcquisitionInfo, template::AbstractArray; threaded = true, fft_planning = :estimate)

Bare Cartesian Fourier operator (image → k-space) for `acq`, planned for an array shaped like
`template`. Honors `shifted_kspace_dims` / `shifted_image_dims`; `op * x` is the forward transform,
`op' * k` the inverse. Reuses [`get_fourier_operator`](@ref) — no `fft`/`fftshift` calls here.

`template` must be a plain array (not a `NamedDimsArray`) so the operator stays unwrapped and its
outputs stay plain; the direct methods re-attach dimension names themselves.
"""
function _cartesian_fourier_op(
        acq::CartesianAcquisitionInfo, template::AbstractArray; threaded::Bool = true, fft_planning::Symbol = :estimate
    )
    is3D = acq.is3D
    sk = _normalize_shifted_dims(acq.shifted_kspace_dims, is3D, acq.kspace_data, "shifted_kspace_dims", (:kx, :ky, :kz))
    si = _normalize_shifted_dims(acq.shifted_image_dims, is3D, acq.kspace_data, "shifted_image_dims", (:x, :y, :z))
    return get_fourier_operator(template; is3D, shifted_kspace_dims = sk, shifted_image_dims = si, threaded, fft_planning)
end

# Thin direction-named aliases over a `_cartesian_fourier_op` result.
_direct_fft(op, x::AbstractArray) = op * x       # image → k-space
_direct_ifft(op, k::AbstractArray) = op' * k     # k-space → image

"""
    _kspace_to_image(ksp, coil_combine, sens, acq::CartesianAcquisitionInfo; threaded = true, fft_planning = :estimate)

Transform a completed multi-coil Cartesian k-space `ksp` (laid out as the image grid followed by the
k-space's trailing axes) to an image, applying `coil_combine` (`AdjointSensitivity` with `sens`,
`RootSumSquares`, or `NoCoilCombination`) over the coil axis. Shared tail of GRAPPA, SPIRiT and the
`KSpaceToImage` signal model; the result has the dimensions `output_dims` gives for the combination.
"""
function _kspace_to_image(
        ksp::AbstractArray,
        coil_combine::CoilCombination,
        sens::Union{Nothing, AbstractArray},
        acq::CartesianAcquisitionInfo;
        threaded::Bool = true,
        fft_planning::Symbol = :estimate,
    )
    # GRAPPA/SPIRiT fill a dense k-space grid and read the acquisition's layout back off `acq`;
    # neither step has a meaning when the frames hold different numbers of samples.
    _reject_partitioned(acq.kspace_data, "GRAPPA/SPIRiT k-space-to-image reconstruction")
    kplain = unname(ksp)
    op = _cartesian_fourier_op(acq, kplain; threaded, fft_planning)
    # `op` is `BACKWARD`-normalized (forward = plain fft, adjoint = fully N-normalized ifft), so
    # `op' * kplain` already matches DirectReconstruction's `𝒜' * kspace_data` convention with no
    # further scaling needed.
    coil_imgs = op' * kplain
    _release_device_plans!(op, kplain)

    c = _direct_image_coil_dim(acq)
    # A single-coil acquisition has no coil axis: there is nothing to combine.
    c == 0 && return _pf_finalize(acq, coil_combine isa RootSumSquares ? abs.(coil_imgs) : coil_imgs, false, 0)
    img_out, reduced = if coil_combine isa AdjointSensitivity
        @argcheck !isnothing(sens) "AdjointSensitivity coil combination requires sensitivity maps."
        sum(coil_imgs .* conj.(unname(sens)); dims = c), true
    elseif coil_combine isa RootSumSquares
        sqrt.(sum(abs2, coil_imgs; dims = c)), true
    elseif coil_combine isa NoCoilCombination
        coil_imgs, false
    else
        throw(ArgumentError("Unsupported coil combination: $(typeof(coil_combine))"))
    end
    return _pf_finalize(acq, img_out, reduced, c)
end
