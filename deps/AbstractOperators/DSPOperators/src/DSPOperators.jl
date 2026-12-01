module DSPOperators

using ..AbstractOperators
using FFTL
using AbstractFFTs: AbstractFFTs
import LinearAlgebra: mul!
import Base: size, ndims

import ..AbstractOperators:
    domain_type,
    codomain_type,
    check,
    fun_name,
    get_normal_op,
    allocate_in_domain,
    allocate_in_codomain,
    domain_array_type,
    codomain_array_type,
    is_full_column_rank,
    is_full_row_rank,
    is_thread_safe,
    supports_threading,
    is_threaded,
    _resolve_threaded,
    _is_cpu_array,
    _copy_operator_impl

# ─── Threading ────────────────────────────────────────────────────────────────
#
# `Conv` and `Xcorr` plan their own FFTL transforms (this package does not depend on
# DSP.jl). An FFTL plan takes its thread count when it is built, so threading is a property
# of the plan, fixed at construction, as for the FFTWOperators subpackage's DFT/DCT/etc. See
# `_dsp_fftw_num_threads` below and each operator's `num_threads`/`threaded` constructor
# keywords. `Filt` and `MIMOFilt` have no threaded path at any level: IIR filtering is a
# sequential recursion (each output sample depends on the previous one), not an FFT, so
# there is nothing to parallelize -- their `is_threaded`/`supports_threading = false`
# declarations are right after their `include`s below.

const THRESHOLD_C2C = 2^19

"""
	_dsp_fftw_num_threads(num_threads, threaded, n, ref) -> Int

Resolve the plan-time thread count for `Conv`/`Xcorr`, mirroring
`FFTWOperators._fftw_num_threads`: `num_threads` is an explicit command (wins outright if
given); `threaded` is the package-wide keyword and follows the package-wide rule (`false`
vetoes, `true` enables subject to the size policy).

`n` is the *padded* transform length (`fftlen`), not the input length: that is what the
planned FFT actually costs, and for a short kernel the two differ by a factor of two.
`ref` is an array in the operator's storage: on a device the count is always 1, because the
plan runs on the device and `is_threaded` must report `false`.

PROVENANCE: measured. Real-input FFTL pair (`rfft`, pointwise product, `irfft`) as in
`Xcorr`'s `mul!`, Float64, AMD EPYC 7352, speedup over one thread: 2 and 4 threads gain at
most 5 % at any length from 2^13 to 2^23; 8 threads give 0.98x at 2^17, 1.75x at 2^19, 2.9x at
2^21. Below 2^19 threads buy nothing, so the threshold is the first length where they win.
"""
function _dsp_fftw_num_threads(num_threads, threaded::Bool, n::Int, ref::AbstractArray)
    _is_cpu_array(ref) || return 1
    num_threads !== nothing && return Int(num_threads)
    use = _resolve_threaded(threaded) do
        Threads.nthreads() > 1 && n >= THRESHOLD_C2C
    end
    return use ? Threads.nthreads() : 1
end

include("Conv.jl")
include("Filt.jl")
include("MIMOFilt.jl")
include("Xcorr.jl")

# `Filt`/`MIMOFilt` have no threaded path at any level -- see the module docstring above.
# Declaring `supports_threading = false` is what lets a threaded batch operator wrap them
# (`threaded = false` then asks nothing of them, so `copy_operator`'s fallback can answer
# with a plain deepcopy instead of refusing); without it, batching either of them raises.
for OpType in (:AbstractFilt, :AbstractMIMOFilt)
    @eval AbstractOperators.is_threaded(::$OpType) = false
    @eval AbstractOperators.supports_threading(::$OpType) = false
end

end # module DSPOperators
