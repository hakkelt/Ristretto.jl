module FFTWOperators

using ..AbstractOperators
using FFTL, LinearAlgebra
using Base.Cartesian: @ncall
using Polyester: @batch
using FastBroadcast: @..
import LinearAlgebra: mul!
import Base: size, ndims

import ..AbstractOperators:
    _normalize_array_type,
    _array_wrapper_type,
    domain_type,
    codomain_type,
    fun_name,
    get_normal_op,
    has_optimized_normalop,
    allocate_in_domain,
    allocate_in_codomain,
    domain_array_type,
    codomain_array_type,
    can_be_combined,
    combine,
    _slice_operator,
    is_thread_safe,
    is_AcA_diagonal,
    is_AAc_diagonal,
    diag_AcA,
    diag_AAc,
    is_orthogonal,
    is_invertible,
    is_full_row_rank,
    is_full_column_rank,
    is_symmetric,
    has_fast_opnorm,
    check,
    is_threaded,
    supports_threading,
    _resolve_threaded,
    _is_cpu_array,
    _elementwise_threaded,
    threading_threshold,
    _copy_operator_impl

"""
	fftw_threading_threshold(kind::Symbol) -> Int

Element count at which threading a transform of this `kind` starts to pay.

PROVENANCE: measured on 2026-11-29 with FFTL 0.3.4 (AMD EPYC 7763, 16 cores of one node,
threads unpinned), timing `mul!` of a plan built with one thread against the same transform
planned with every thread, in processes started with `-t 2`, `-t 4`, `-t 8` and `-t 16`.
Sizes are powers of two from 2^10 to 2^20, `Float32` and `Float64`, 1D, square 2D and (c2c)
2D over 8 coils. The threshold is the smallest swept size from which threading is never
slower at any of those thread counts; the worst case below it and the range at it:

| kind | worst below the threshold | threshold | at the threshold |
|---|---|---|---|
| `:c2c` (DFT/IDFT) | 0.80x (32x32, 4 threads) | 2^16 | 1.0x (1D) to 2.0x (256x256) |
| `:r2r` (DCT/IDCT) | 0.95x (32x32) | 2^16 | 1.0x (1D) to 2.4x (256x256) |
| `:r2c` (RDFT/IRDFT) | 0.89x (2^14, 16 threads) | 2^16 | 1.0x (1D) to 2.5x (256x256) |

FFTL keeps a 1D c2c or r2c transform below 2^15 on one thread whatever it is given, which is
why those rows show no loss there. A 1D r2r transform is the exception the table cannot
express: threaded, it measures 0.22x-0.91x from 2^17 at every thread count, so a
one-dimensional DCT is always planned serial (see `_fftw_num_threads`).
"""
fftw_threading_threshold(kind::Symbol) = 2^16

"""
	_fftw_num_threads(kind, num_threads, threaded, x) -> Int

Resolve the plan-time thread count for a transform of `x`.

`num_threads` is FFTW.jl's vocabulary and is an explicit **command**: given, it wins
outright, which keeps an escape hatch for callers who know what they want. `threaded` is the
package-wide keyword and follows the package-wide rule -- `false` vetoes, `true`/`nothing`
enable subject to the policy above. See `AbstractOperators._resolve_threaded`.

A device array always gets 1, whatever was asked: its plan runs on the device, which has no
CPU thread count, so `is_threaded` must report `false`. A one-dimensional r2r transform gets 1
as well, unless `num_threads` asks otherwise (see [`fftw_threading_threshold`](@ref)).

Past the threshold the whole pool is used. An intermediate count was measured with FFTW plans
and rejected (AMD EPYC 7352, 8 threads, `FFTW.ESTIMATE`, `ComplexF64` in-place c2c, min of 300 reps,
2026-09-20): sweeping every thread count over a grid of transform size x batch count, capping
to two threads in the first octave above the threshold and four in the second costs more than
it saves -- 1.47x on a 2^15 DCT and 1.64x on a 256x256 one at 2^16, against at most 1.45x
bought in a single c2c cell (64x64 x4 at 2^14: 25.52 us at four threads, 37.07 at eight).
The full count is the best or within 15 % of the best on every other cell measured, and never
slower than one thread anywhere above the threshold.

What the transform size genuinely cannot express is **nesting**: an 8-thread plan applied from an
already-saturated outer loop oversubscribes. Measured with FFTW plans at `nthreads()` concurrent
tasks each applying its own plan, an 8-thread plan is 7-32 % slower than a 1-thread one (64^2x8: 213.22
vs 162.50 us; 320^2x8: 11896.72 vs 11116.78), while at half that concurrency it is still
1.4-1.9x faster. The crossover is a property of the caller, not of the transform, so it
belongs to the caller: pass `threaded = false` or an explicit `num_threads` when planning an
operator that will be applied from inside a threaded region.
"""
function _fftw_num_threads(kind::Symbol, num_threads, threaded::Bool, x::AbstractArray)
    _is_cpu_array(x) || return 1
    num_threads !== nothing && return Int(num_threads)
    kind === :r2r && ndims(x) == 1 && return 1
    n = length(x)
    use = _resolve_threaded(threaded) do
        Threads.nthreads() > 1 && n >= fftw_threading_threshold(kind)
    end
    return use ? Threads.nthreads() : 1
end

include("DFT.jl")
include("RDFT.jl")
include("IRDFT.jl")
include("DCT.jl")
include("Shift.jl")
include("combination_rules.jl")

end # module FFTWOperators
