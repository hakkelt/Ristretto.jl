module NFFTOperators

export NFFTOp

using LinearAlgebra
using ..AbstractOperators
using FastBroadcast
using NestedThreading: @budgeted_threads, quiesce_foreign_pools
import LinearAlgebra: mul!
import Base: size
import ..NFFT: NFFT
import ..NFFTTools: NFFTTools
import ..AbstractOperators:
    domain_type,
    codomain_type,
    fun_name,
    get_normal_op,
    allocate_in_domain,
    allocate_in_codomain,
    domain_array_type,
    codomain_array_type,
    _array_wrapper_type,
    is_threaded,
    supports_threading,
    _resolve_threaded,
    is_thread_safe,
    is_symmetric,
    _copy_operator_impl,
    AdjointOperator

import FFTL: FFTL

include("NFFTOp.jl")
include("NormalNfftOp.jl")

end # module NFFTOperators
