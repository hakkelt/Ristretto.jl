"""
    @conditionally_enable_threading threaded expr

Run `expr` with every registered thread pool opened up to `NestedThreading.capacity()` when
`threaded` is true (BLAS included), and with all of them pinned to one thread when it is false.
The iterative solve narrows BLAS again inside this scope; see [`with_serial_blas`](@ref).
"""
macro conditionally_enable_threading(threaded, expr)
    return quote
        if $(esc(threaded))
            with_threads_enabled() do
                $(esc(expr))
            end
        else
            with_threads_disabled() do
                $(esc(expr))
            end
        end
    end
end

"""
    DEFAULT_SERIAL_BLAS_THRESHOLD_BYTES

The default of [`serial_blas_threshold_bytes`](@ref): 16 MiB. See
[`set_serial_blas_threshold_bytes!`](@ref) for changing it.
"""
const DEFAULT_SERIAL_BLAS_THRESHOLD_BYTES = 16 * 2^20

const _SERIAL_BLAS_THRESHOLD_BYTES = Ref(DEFAULT_SERIAL_BLAS_THRESHOLD_BYTES)

"""
    serial_blas_threshold_bytes() -> Int

Return the size of one work item below which it cannot keep the machine busy by itself and a
threaded BLAS costs more than it returns. `suggest_executor` uses it to choose between spreading
slices over threads and running them one at a time; whether an operator threads is decided by the
operator (`AbstractOperators.threading_threshold`, `ProximalOperators.should_thread`).

Defaults to [`DEFAULT_SERIAL_BLAS_THRESHOLD_BYTES`](@ref); set it per process with
[`set_serial_blas_threshold_bytes!`](@ref) or the `RISTRETTO_SERIAL_BLAS_THRESHOLD_BYTES`
environment variable.
"""
serial_blas_threshold_bytes() = _SERIAL_BLAS_THRESHOLD_BYTES[]

"""
    set_serial_blas_threshold_bytes!(bytes::Integer) -> Int

Set [`serial_blas_threshold_bytes`](@ref) for this process to the non-negative `bytes` and return
it; pass [`DEFAULT_SERIAL_BLAS_THRESHOLD_BYTES`](@ref) to restore the default. The environment
variable `RISTRETTO_SERIAL_BLAS_THRESHOLD_BYTES`, read when Ristretto loads, sets it too.

The size at which threading inside one work item starts to pay depends on the BLAS backend and the
machine. The default is safe with both OpenBLAS and MKL; with MKL a smaller value can be faster.

```julia
using Ristretto

Ristretto.set_serial_blas_threshold_bytes!(4 * 2^20)
Ristretto.set_serial_blas_threshold_bytes!(Ristretto.DEFAULT_SERIAL_BLAS_THRESHOLD_BYTES)
```
"""
function set_serial_blas_threshold_bytes!(bytes::Integer)
    @argcheck bytes >= 0 "the threshold is a byte count"
    return _SERIAL_BLAS_THRESHOLD_BYTES[] = Int(bytes)
end

# Read once at load, so a job script can set the threshold without touching the caller's code.
# A malformed value is a warning, not an error: it must not take down a reconstruction.
function _init_serial_blas_threshold!()
    raw = get(ENV, "RISTRETTO_SERIAL_BLAS_THRESHOLD_BYTES", nothing)
    raw === nothing && return nothing
    parsed = tryparse(Int, strip(raw))
    if parsed === nothing || parsed < 0
        @warn "ignoring malformed RISTRETTO_SERIAL_BLAS_THRESHOLD_BYTES" value = raw
        return nothing
    end
    set_serial_blas_threshold_bytes!(parsed)
    return nothing
end

"""
    with_serial_blas(f)

Run `f()` with BLAS at one thread by default, restore the previous count afterwards (also on
exception), and return `f()`'s value. Opens no scope when BLAS is already serial.

The limit is a soft default (`NestedThreading.with_thread_default`): a call inside `f` that is worth
threading takes BLAS threads back with `NestedThreading.with_thread_grant`, up to any hard limit
open around it. The operator stack does so for three kinds of call, each behind a size gate:

| call                                   | gate                                             | default         |
|----------------------------------------|--------------------------------------------------|-----------------|
| dense `svd!` / `eigen!` (low-rank prox)| `ProximalOperators.FACTORIZATION_THREAD_WORK`    | `m·n·min(m,n)` ≥ 2^22 |
| `MatrixOp` / `LMatrixOp` `gemm`        | `AbstractOperators.BLAS3_THREAD_WORK`            | `m·n·k` ≥ 2^25  |
| a CG step's `dot` / `axpy!`            | `ProximalAlgorithms.CG_BLAS_THREAD_BYTES`        | 8 MiB MKL, never OpenBLAS |

Each gate is a `Ref`; set it to `typemax(Int)` to keep that kind of call serial. CG's and ADMM's
vector updates on `Array` iterates of at least `ProximalAlgorithms.VECTOR_THREADING_LENGTH[]`
elements do not call BLAS and need no grant: they run in chunks on Julia's threads. Only the `:blas`
and `:mkl` pools are narrowed: FFTs, NFFT and Polyester decide per kernel whether their input is
large enough to thread.

Every iterative solve runs inside this scope. Its BLAS calls are mostly level 1 (the `dot`,
`axpy!` and `norm` of the CG inner loop, the residual norms of ADMM) on one slab, where a threaded
BLAS pays a fork/join barrier per call that costs more than the arithmetic.
"""
function with_serial_blas(f::F) where {F}
    LinearAlgebra.BLAS.get_num_threads() == 1 && return f()
    return with_thread_default(f, 1; only = (:blas, :mkl))
end

"""
    _should_thread_work_item(config, bytes) -> Bool

Whether a work item of `bytes` bytes can occupy the machine by itself: `config.threaded` is on and
`bytes` is at least [`serial_blas_threshold_bytes`](@ref). `suggest_executor` asks it to choose
how to spread slices; whether a kernel threads is the operator's decision.
"""
_should_thread_work_item(config, bytes) =
    config.threaded && bytes >= serial_blas_threshold_bytes()
