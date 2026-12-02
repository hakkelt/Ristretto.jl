"""
    Homodyne(; filter = LinearRamp(), coil_combination = nothing)

Homodyne reconstruction of a partial Fourier acquisition (Noll et al. 1991): weight the k-space
with an asymmetric filter, demodulate each coil image by the phase estimated from the symmetric
band around the k-space center, and keep the real part.

# Keywords
- `filter`: the [`PartialFourierFilter`](@ref) across the symmetric band, [`LinearRamp`](@ref) or
  [`StepRamp`](@ref).
- `coil_combination`: `AdjointSensitivity()` (needs sensitivity maps), `RootSumSquares()` or
  `NoCoilCombination()`. `nothing` (default) resolves to `AdjointSensitivity()` with sensitivity
  maps and `NoCoilCombination()` without.
"""
struct Homodyne{F <: PartialFourierFilter, C <: Union{Nothing, CoilCombination}} <: DirectMethod
    filter::F
    coil_combination::C
    function Homodyne(;
            filter::PartialFourierFilter = LinearRamp(),
            coil_combination::Union{Nothing, CoilCombination} = nothing,
        )
        return new{typeof(filter), typeof(coil_combination)}(filter, coil_combination)
    end
end

lower(method::Homodyne{<:Any, Nothing}, acq::AcquisitionInfo) =
    Homodyne(; method.filter, coil_combination = _default_coil_combination(acq))

function _direct_reconstruct(
        acq::CartesianAcquisitionInfo, method::Homodyne;
        progress = nothing, threaded::Bool = true,
    )
    ksp = _get_full_kspace(acq)
    ℱ = _cartesian_fourier_op(acq, ksp; threaded)

    band = partial_fourier_band(acq)
    dim = band.dim
    sym_range = band.symmetric_range
    acq_range = band.acquired_range
    N = band.total_size

    # Build 1D Homodyne weight vector
    W_1d = zeros(Float32, N)
    if method.filter isa LinearRamp
        for k in 1:N
            if k in sym_range
                frac = Float32(k - first(sym_range)) / Float32(length(sym_range) - 1)
                W_1d[k] = 2.0f0 * (first(acq_range) == 1 ? (1.0f0 - frac) : frac)
            elseif k in acq_range
                W_1d[k] = 2.0f0
            else
                W_1d[k] = 0.0f0
            end
        end
    else
        for k in 1:N
            if k in sym_range
                W_1d[k] = 1.0f0
            elseif k in acq_range
                W_1d[k] = 2.0f0
            else
                W_1d[k] = 0.0f0
            end
        end
    end

    # Low-pass filter for phase estimate
    W_sym = zeros(Float32, N)
    W_sym[sym_range] .= 1.0f0

    w_shape = ntuple(i -> i == dim ? N : 1, ndims(ksp))
    W_mat = _to_storage_of(ksp, reshape(W_1d, w_shape))
    W_sym_mat = _to_storage_of(ksp, reshape(W_sym, w_shape))

    c = _direct_image_coil_dim(acq)
    cc = method.coil_combination

    # 1. Estimate phase
    phase_est = angle.(_pf_combine_adjoint(_direct_ifft(ℱ, ksp .* W_sym_mat), cc, acq, c))

    # 2. Homodyne weighted inverse FFT
    img = _pf_combine_adjoint(_direct_ifft(ℱ, ksp .* W_mat), cc, acq, c)
    _release_device_plans!(ℱ, ksp)

    # 3. Demodulate phase and take real part
    img_out = complex.(real.(img .* cis.(-phase_est)))

    return _pf_finish(acq, img_out, cc, c)
end
