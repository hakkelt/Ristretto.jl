module NFFTOperatorsGPUArraysExt

using ..NFFTOperators
import ..NFFTOperators: _nfft_adapt, _embedding_fft_plans, _fft_once!, _release_plan!
using GPUArrays
using Adapt
using AbstractFFTs: AbstractFFTs, plan_fft!, plan_bfft!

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

# A device plan's FFT plans hold library handles that come back only when each plan is finalized,
# so a plan that goes out of scope has its FFT plans finalized here rather than by the garbage
# collector. Arrays of numbers (the plan's buffers) hold no plans and are not walked.
function _release_plan!(p, ::Type{<:AbstractGPUArray})
    _finalize_fft_plans!(Base.IdSet{Any}(), p)
    return nothing
end

_finalize_fft_plans!(seen, p::AbstractFFTs.Plan) = (p in seen || (push!(seen, p); finalize(p)); nothing)
_finalize_fft_plans!(seen, ::Union{Number, Symbol, AbstractString, Type, Function, Module, Nothing}) = nothing
_finalize_fft_plans!(seen, ::AbstractArray{<:Number}) = nothing
function _finalize_fft_plans!(seen, x)
    isbits(x) && return nothing
    if !ismutable(x) || !(x in seen)
        ismutable(x) && push!(seen, x)
        if x isa Union{AbstractArray, Tuple}
            foreach(y -> _finalize_fft_plans!(seen, y), x)
        else
            for i in 1:nfields(x)
                isdefined(x, i) && _finalize_fft_plans!(seen, getfield(x, i))
            end
        end
    end
    return nothing
end

end # module NFFTOperatorsGPUArraysExt
