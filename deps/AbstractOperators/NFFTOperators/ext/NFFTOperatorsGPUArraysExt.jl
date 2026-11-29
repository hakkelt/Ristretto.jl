module NFFTOperatorsGPUArraysExt

using ..NFFTOperators
import ..NFFTOperators: _nfft_adapt, _embedding_fft_plans, _fft_once!
using GPUArrays
using Adapt
using AbstractFFTs: plan_fft!, plan_bfft!

# NFFT.jl's GPU plans take their storage type (`storage`) and need nothing here; the operator's
# buffers and the dcf are adapted to it, and the Toeplitz embedding uses the device's FFT.
_nfft_adapt(array_type::Type{<:AbstractGPUArray}, arr::AbstractArray) = adapt(array_type, arr)

_embedding_fft_plans(buf::AbstractGPUArray, D, threaded) = (plan_fft!(buf, 1:D), plan_bfft!(buf, 1:D))

# The plan made here is finalized before returning: a device library may hand a plan's resources
# back only then.
function _fft_once!(λ::AbstractGPUArray, D, threaded)
    p = plan_fft!(λ, 1:D)
    p * λ
    finalize(p)
    return λ
end

end # module NFFTOperatorsGPUArraysExt
