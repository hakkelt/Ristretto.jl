# Performance & Threading

Reconstruction speed on a multi-core machine depends on a handful of settings that are easy to
get wrong. This page covers what you need to do; Ristretto handles the rest.

## Quick checklist

```bash
export KMP_BLOCKTIME=0          # only if you use MKL
julia --project -t 8 recon.jl   # -t = number of cores you actually have
```

- Give Julia as many threads as you have physical cores — no more.
- On Slurm, make `--cpus-per-task` match `-t`, and always ask for memory explicitly.
- Don't call `BLAS.set_num_threads` yourself. Ristretto manages it during reconstruction.

That is usually all you need.

## Why threading can make things slower

Julia and BLAS each have their own thread pool, and by default each one sizes itself
from the machine without knowing about the others. Nest them and you get more threads than cores,
all paying synchronisation costs on work that was already busy.

MRI reconstruction makes this worse than usual, because the natural unit of work is small — a
128×128 slice is 1 MiB and fits in cache. Splitting *that* across 8 cores costs more in
coordination than it saves in arithmetic.

The right structure is: **parallelise across slices, keep each slice serial.** Ristretto does this for
you. Problems appear when something underneath the slice loop starts its own threads anyway.

Concretely, on an 8-core run of a typical iterative solve:

| BLAS threads | time    |
|--------------|---------|
| 1            | 2.7 s   |
| 8            | 15.6 s  |

Same code, same cores — nearly 6x slower just from letting BLAS thread. OpenBLAS and MKL behave
the same way here; this is not a bug in either.

## What Ristretto does for you

- **Splits work across slices** and tells the libraries underneath to stay single-threaded.
- **Skips threading for small FFTs**, where it would cost more than it saves.
- **Leaves the per-kernel threading decision to the operator.** Whether a given kernel is worth
  threading depends on that kernel and the size it is actually handed, so it is decided by
  `AbstractOperators.threading_threshold` and `ProximalOperators.should_thread`, per operator,
  per input — not by one rule applied to a whole solve.
- **Spreads slices of a task-split problem over threads when there are enough of them**, and then
  runs the work *inside* a slice sequentially, because the slice loop is already using every
  thread. With a `SequentialExecutor` the threads are free and the inside threads as usual.

A small solve is not narrowed to one thread as a whole: apart from BLAS (below), every kernel
decides from its own input size whether to thread. On a 128²×8-coil phantom at 8 threads (min of
15), leaving the other pools open is worth 1.45x on an L1-Wavelet FISTA solve and costs 1.07x on a
TV-ADMM one.

## Planning FFTs

The FFTs of both the Cartesian and the non-Cartesian encoding operators (including those inside
the NFFT and its Toeplitz normal operator) are planned by [FFTL.jl](https://github.com/JuliaMath/FFTL.jl). Planning a transform takes
milliseconds, FFTW's planner flags (`ESTIMATE`, `MEASURE`, ...) have no effect on it, and it keeps
no wisdom, so there is no planning choice to make and nothing to cache between sessions.

## What you have to set yourself

### `KMP_BLOCKTIME=0` — MKL only, before Julia starts

Intel's MKL keeps its worker threads spinning at full CPU for 200 ms after finishing each piece
of work. Those spinning threads crowd out the Julia threads doing the FFTs and prox steps.

```bash
export KMP_BLOCKTIME=0
```

On the benchmark above, with MKL and 8 BLAS threads, this is the difference between 16.1 s and
3.8 s.

!!! warning "This cannot be set from inside Julia"
    MKL reads the variable once, when it loads, which happens before any of your code runs.
    Setting `ENV["KMP_BLOCKTIME"]` in a script or a package is too late to have any effect, and
    the runtime function that claims to change it (`kmp_set_blocktime`) succeeds while silently
    doing nothing. It has to come from the shell, a job script, or your `.bashrc`.

    Ristretto warns you if it sees MKL loaded without it.

### Slurm

```bash
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
julia --project -t 8 recon.jl
```

Ask for memory explicitly — the default per-CPU allowance is small, and a single-core job will be
killed by a reconstruction that would otherwise fit in a few GB.

Julia detects your allocation correctly, so BLAS sizes itself to `--cpus-per-task`. Note that
`Sys.CPU_THREADS` reports the whole node regardless of what you were given; don't use it to size
anything.

### Pinning threads to cores

```julia
using ThreadPinning
pinthreads(:affinitymask)   # stays within your Slurm allocation
```

This matters when the OS scheduler would otherwise move your threads around and cost you memory
locality:

- **Multi-socket / multi-NUMA machines** — most HPC compute nodes, dual-socket workstations, and
  the larger Threadripper/EPYC desktops. A thread that migrates to the other socket reads its
  data across the interconnect. This is the big one.
- **Shared machines** — a login node or a workstation with other users, where contention makes
  the scheduler reshuffle runnable threads.
- **Benchmarking** — pinning removes a large source of run-to-run variance regardless of topology.

On a single-socket machine that you have to yourself (a typical laptop or desktop) it does
little, and aggressive pinning can fight the OS power management. `pinthreads(:affinitymask)` is
the safe default: it pins within whatever cores you were actually given and is a no-op if that
is the whole machine.

### OpenBLAS or MKL?

Either is fine. They perform the same on typical reconstruction work once threading is set up
correctly. MKL is somewhat better at the SVDs in low-rank methods; its downside is the
`KMP_BLOCKTIME` trap above. Loading `MKL.jl` replaces OpenBLAS rather than running alongside it,
so there is nothing to balance between them.

## If a reconstruction is slow

Try this first:

```julia
using LinearAlgebra
BLAS.set_num_threads(1)
```

If that makes it faster, some library underneath the slice loop is threading when it shouldn't
be. Report it — that is a bug in Ristretto's threading setup, not something you should have to work
around.

Otherwise, check what is actually configured:

```julia
using LinearAlgebra
@show Threads.nthreads() BLAS.get_num_threads()
@show get(ENV, "KMP_BLOCKTIME", "unset")
```

## Non-Cartesian accuracy / speed trade-off

`get_fourier_operator`/`get_encoding_operator` take a `reltol` keyword, the relative accuracy
NFFT.jl is asked for. NFFT.jl treats it as a bound on the error of a transform and picks the
cheapest window and oversampling that meet it. The default is `DEFAULT_NFFT_RELTOL = 1e-3`
(`src/encoding/fourier_operators.jl`); the error it reaches is several times smaller:

| `reltol` | measured relative error (2D radial, `ComplexF32`) |
|---|---|
| 1e-3 (default) | 1.25e-4 |
| 3e-4 | 1.4e-5 |

Iterative reconstructions depend on the transform's error, not on how it is reached. Each method
of the `benchmark/` harness was run on the radial Shepp-Logan case (8 coils, 64 spokes) and the
radial torso cine (8 coils, 34 spokes × 30 frames), in `ComplexF32`, with NFFTs of increasing
error, and compared with the same reconstruction through a near-exact transform:

| NFFT error | change in magnitude NRMSE vs the near-exact reconstruction |
|---|---|
| 6e-6 | ≤ 3e-5 |
| 5e-5 | ≤ 4e-5 (CG-SENSE, L1-wavelet, TV ADMM / Chambolle-Pock, low rank, temporal TV) |
| 4e-4 – 7e-4 | ≤ 3e-4 |
| 2e-3 | up to 9e-4 (temporal TV 1.4% worse, TV ADMM 1% worse) |
| 7e-3 | up to 3e-3 (TV ADMM 9% worse) |

The NRMSEs themselves are 0.03-0.27, so accuracy starts to matter near 1e-3 NFFT error; the
default's error of about 1e-4 lies well below that. The direct (gridding) reconstruction is less
sensitive still: its error against the phantom is dominated by sampling and density compensation,
not by the gridding kernel.

Ask for a different point on the curve explicitly:

```julia
𝒜 = get_encoding_operator(info; reltol = 1e-2)   # faster, less accurate
𝒜 = get_encoding_operator(info; reltol = 1e-5)   # slower, more accurate
```

## Notes for developers

- `serial_blas_threshold_bytes()` (16 MiB) decides how the slices of a task-split reconstruction
  are spread: a slice smaller than that cannot keep the machine busy by itself, so several slices
  run at once, one per thread. It does not gate BLAS, which is serial in every solve (below), nor
  an operator's own threading. Fitted on real solves on an exclusive node, the crossover depends
  on the BLAS backend: below 4 MiB the threaded and serial paths are within 2% of each other on both, but at 8 MiB threading is a 1.3x *loss* on OpenBLAS
  and a 1.4x *win* on MKL. 16 MiB is the value that is safe on both. Move it with the
  `RISTRETTO_SERIAL_BLAS_THRESHOLD_BYTES` environment variable, set before `using Ristretto`, if
  you know your backend and hardware.
- `NestedThreading`'s `exclude` keyword honors counted pools since 0.1.1, and `only` gives the
  allowlist form. Before that release `exclude` affected Polyester alone and naming
  `:blas`/`:mkl`/`:fftw`/`:nfft` did nothing silently, which is why the BLAS budget used to be
  narrowed from the inside instead.
- Every iterative solve runs with BLAS serial *by default*
  (`NestedThreading.with_thread_default(f, 1; only = (:blas, :mkl))`), since almost every
  BLAS call in a solve is a level-1 update too small to thread. The calls that are large enough
  take BLAS's threads back with `NestedThreading.with_thread_grant`, each behind its own size gate:

  | call | knob (a `Ref`) | default |
  |------|----------------|---------|
  | dense `svd!`/`eigen!` in a low-rank prox | `ProximalOperators.FACTORIZATION_THREAD_WORK` | `m·n·min(m,n)` ≥ 2^22 |
  | `MatrixOp`/`LMatrixOp` `gemm` | `AbstractOperators.BLAS3_THREAD_WORK` | `m·n·k` ≥ 2^25 |
  | a CG step's `dot`/`axpy!` (iterates the chunked form below does not take) | `ProximalAlgorithms.CG_BLAS_THREAD_BYTES` | 8 MiB on MKL, never on OpenBLAS |

  A grant never goes past a hard limit, so inside a slice loop that already occupies every
  thread nothing changes. Set a knob to `typemax(Int)` to keep that kind of call serial.
  CG's and ADMM's own vector updates, dot products and norms on `Array` iterates of at least
  `ProximalAlgorithms.VECTOR_THREADING_LENGTH[]` elements (2^20) call no BLAS: they run in
  fixed-size chunks on Julia's threads, within the enclosing thread budget, with the same result
  at any thread count. Set it to `typemax(Int)` to keep the BLAS forms. On
  OpenBLAS, closing a grant also shuts the BLAS worker threads down
  (the `park` hook NestedThreading registers for the `:blas` pool), which would otherwise spin for about 0.1 s on the cores the
  next FFT needs; this costs about 1 ms per grant, which is what the gates are sized against.
  A CG step is too short for either: granting OpenBLAS at every step of a 128³ solve made it
  1.5x slower, which is why CG never grants OpenBLAS by default.
- Restricting BLAS is not the same as restricting the process: `with_threads_disabled` also
  narrows FFTW and switches Polyester off, so `BLAS.get_num_threads() == 1` is never
  evidence that entering the scope would be a no-op.
- `with_threads_enabled` raises thread counts to capacity, overriding a lower count you set
  deliberately. Don't wrap one around hand-tuned settings.
- `--gcthreads` does not help the residual `-t 8` cost (GC growing from ~10 ms to ~35-46 ms per
  solve on an allocation-heavy serial solve): measured at `--gcthreads=1`, no change. The lever
  for that residual is allocation, not GC thread count.
