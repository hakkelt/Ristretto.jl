"""
	IterativeReconstruction{R, A, F<:DataFidelity, M, C} <: IterativeMethod

Configures an iterative reconstruction problem with regularization terms, solver algorithms,
data fidelity, and signal modeling options.

# Fields
- `regularization::R`: Tuple of regularization terms (`Regularization` or `Component`).
- `algorithm::A`: Solver algorithm or tuple of candidate algorithms.
- `fidelity::F`: Data fidelity term (default `L2Loss()`).
- `signal_model`: [`SignalModel`](@ref) mapping the optimization variable to the image (default `nothing`);
  e.g. `TemporalBasis` for subspace reconstruction or `KSpaceToImage` for a k-space-domain solve.
- `exact_opnorm::Bool`: Compute `‖𝒜‖` with a fully converged iteration (`opnorm`) rather than with
  `AbstractOperators.estimate_opnorm` (default `false`). That iteration converges from below
  and stops short, so the result is a slight *under*-estimate and `Lf` comes out slightly too
  small, the unsafe direction for a step size; FISTA and POGM therefore keep their secant
  safeguard (`lipschitz_safeguard`), which shortens a step that turns out too long, unless the
  operator's norm has a closed form. The default estimate errs upwards instead. Use this when the
  number itself is wanted, not to make a step size safer.

`𝒜` is left at its natural norm and `Lf = n‖𝒜‖²` is passed to the algorithm instead, so the problem
solved is `½‖𝒜x - y‖² + R(x)`: `λ` weights the regularizer in the data's own units and the result
comes back in them. See "Operator norm, step size and λ" in `docs/src/high-level/methods.md`.
The estimate is skipped when nothing would read it: a pure unregularized CG/CGNR solve, ADMM, and
an algorithm that already carries its step constant (`FISTA(; Lf)`, `POGM(; Lf)`,
`DouglasRachford(; gamma)`, `VuCondat(; beta_f)`), which is how to reuse a known `‖𝒜‖`.
- `maxit::Union{Nothing, Int}`: Maximum solver iterations (default `100`). An `algorithm` constructed
  with its own `maxit` (`algorithm = FISTA(maxit = 500)`) runs that many instead, and setting
  `maxit` on both throws an `ArgumentError`. `nothing` defers to the `algorithm`'s `maxit`, its
  own default included.
- `reltol::Union{Nothing, Float64}`: Stopping tolerance (default `1e-4`), **relative** — hence the
  name: the absolute threshold handed to the solver is `max(10*eps, reltol * maximum(abs, x₀))`,
  where `x₀` is the initial guess. `ProximalAlgorithms`' own `tol` is absolute, which is why this
  one is not called `tol`. An `algorithm` constructed with its own `tol` (or `stop`) stops by that
  criterion instead, and setting `reltol` as well throws an `ArgumentError`. `0` disables the
  tolerance test (CG and CGNR still stop at an exact solution, where their recurrence would
  divide by a zero residual) and `nothing` defers to the `algorithm`'s own stopping criterion.

- `on_iteration::C`: `nothing` (default) or a callback invoked once per solver iteration; see
  "Observing the iterations" below.

`maxit` and `reltol` are keyword-only on every constructor; regularization terms are the only
positional arguments.

# Observing the iterations

`on_iteration = f` makes the solver call `f(info)` once per iteration, with a single `NamedTuple`
carrying at least

- `iteration::Int` — 1-based count of completed iterations,
- `x` — the current image estimate, already inverse-scaled and re-wrapped as a `NamedDimsArray`
  (or a `ReconImage` holding the components on the `Component` path), i.e. in the same units and shape as the value
  `reconstruct` will return,
- `elapsed_ns::UInt64` — nanoseconds since the solve started, from the monotonic `time_ns` clock,
- `slice::String` — present only when the reconstruction was split into tasks, naming the slab.

Algorithm-dependent fields are present only where the algorithm actually computes them, and are
*absent* rather than `nothing` when it does not:

| algorithm | extra fields |
|---|---|
| `POGM` / `FISTA` / `ISTA` (forward-backward) | `objective`, `smooth_value`, `nonsmooth_value`, `stepsize`, `fixed_point_residual` |
| `DouglasRachford` | `objective`, `smooth_value`, `nonsmooth_value`, `fixed_point_residual` |
| `ADMM` | `primal_residual`, `dual_residual`, `iterate_change` |
| `CG` / `CGNR` | `residual_norm` |
| `ChambollePock` | `primal_change`, `dual_change` (`‖x - x⁻‖∞`, `‖y - y⁻‖∞`) |
| `NCG` / `LBFGS` | `objective`, `stepsize`, `gradient_norm` |

For the forward-backward family, `smooth_value` (and with it `objective`) is evaluated from the
residual at the solver's current point, at the cost of one more application of the encoding
operator per iteration; the value the solver itself carries is not reliable in Float32 near the
solution.

Use [`IterationTrace`](@ref) rather than writing a collector by hand. The callback fires from the
solver task, so under task splitting several slabs may call it concurrently — `IterationTrace`
takes a lock; a hand-written callback must be thread-safe itself.

When `on_iteration === nothing` nothing is installed in the solver loop at all: the hook is
dispatched away at compile time, so an unobserved reconstruction pays neither a branch nor an
allocation for this feature.

```julia
trace = IterationTrace(x -> nrmse(x, reference))
reconstruct(acq, IterativeReconstruction(L1Wavelet(0.01); maxit = 60, on_iteration = trace))
trace.iterations, trace.times, trace.values  # for an NRMSE-vs-iteration / -vs-time plot
```
"""
struct IterativeReconstruction{R <: Tuple, A, F <: DataFidelity, M <: Union{Nothing, SignalModel}, C} <: IterativeMethod
    regularization::R
    algorithm::A
    fidelity::F
    signal_model::M
    exact_opnorm::Bool
    maxit::Union{Nothing, Int}
    reltol::Union{Nothing, Float64}
    on_iteration::C

    function IterativeReconstruction(
            regularization::Tuple,
            algorithm,
            fidelity::F,
            signal_model,
            exact_opnorm::Bool;
            maxit::Union{Nothing, Integer} = 100,
            reltol::Union{Nothing, Real} = 1.0e-4,
            on_iteration::C = nothing,
        ) where {F <: DataFidelity, C}
        _validate_regularization(regularization)
        _check_stationary_objective(regularization, algorithm)
        @argcheck signal_model isa Union{Nothing, SignalModel} "signal_model must be a SignalModel or nothing, got a $(typeof(signal_model))"
        return new{typeof(regularization), typeof(algorithm), F, typeof(signal_model), C}(
            regularization,
            algorithm,
            fidelity,
            signal_model,
            exact_opnorm,
            isnothing(maxit) ? nothing : Int(maxit),
            isnothing(reltol) ? nothing : Float64(reltol),
            on_iteration,
        )
    end
end

function _validate_regularization(regs::Tuple)
    has_comp = any(r -> r isa Component, regs)
    has_bare = any(r -> r isa Regularization, regs)
    if has_comp && has_bare
        throw(ArgumentError("Cannot mix bare regularization terms with `Component`s; wrap loose regularization terms in a `Component`."))
    end
    return regs
end

# A term whose objective is redrawn between iterations: a block grid shifted at random.
_moves_objective(::Regularization) = false
_moves_objective(reg::Union{LocallyLowRank, MultiScaleLowRank}) = reg.shift === :random
_moves_objective(c::Component) = any(_moves_objective, c.regularizations)

_is_pogm(::Any) = false
_is_pogm(::ProximalAlgorithms.IterativeAlgorithm{<:ProximalAlgorithms.POGMIteration}) = true
_is_pogm(algs::Tuple) = any(_is_pogm, algs)

# POGM's momentum and its restart test compare iterates of one objective; with a block grid that
# moves every iteration they restart and shorten the step for no reason.
function _check_stationary_objective(regs::Tuple, algorithm)
    (any(_moves_objective, regs) && _is_pogm(algorithm)) || return nothing
    throw(
        ArgumentError(
            "a low-rank term with `shift = :random` changes the objective at every iteration, which POGM " *
                "cannot handle$(algorithm isa Tuple ? " (POGM is among the default algorithms)" : ""); pass " *
                "`algorithm = FISTA()` (or `ISTA()`, `ADMM()`), or use `shift = :none` or `shift = :fixed`"
        )
    )
end

# `maxit` and `reltol` left out of a constructor call: the algorithm's own value when it sets one,
# else Ristretto's default.
struct _NotGiven end

# Whether `algorithm` (or any algorithm of a tuple) sets the termination parameter `name`
# (`:maxit` or `:tol`) itself.
_algorithm_sets(alg::ProximalAlgorithms.IterativeAlgorithm, name::Symbol) = name in ProximalAlgorithms.explicit_parameters(alg)
_algorithm_sets(algs::Tuple, name::Symbol) = any(a -> _algorithm_sets(a, name), algs)
_algorithm_sets(_, ::Symbol) = false

function _resolve_termination(given, algorithm, name::Symbol, own::Symbol, default)
    given isa _NotGiven && return default
    !isnothing(given) && _algorithm_sets(algorithm, own) && throw(
        ArgumentError(
            "both the method and its algorithm set the $(own == :tol ? "stopping tolerance" : "iteration limit"): `$name = $given` on the method and `$own` on the algorithm; set only one of them"
        )
    )
    return given
end

# Keyword constructor
function IterativeReconstruction(;
        regularization = (),
        algorithm = DEFAULT_ALGORITHMS,
        fidelity::DataFidelity = L2Loss(),
        signal_model = nothing,
        exact_opnorm::Bool = false,
        maxit::Union{Nothing, Integer, _NotGiven} = _NotGiven(),
        reltol::Union{Nothing, Real, _NotGiven} = _NotGiven(),
        on_iteration = nothing,
    )
    regs_tuple = ensure_tuple(regularization)
    return IterativeReconstruction(
        regs_tuple,
        algorithm,
        fidelity,
        signal_model,
        exact_opnorm;
        maxit = _resolve_termination(maxit, algorithm, :maxit, :maxit, 100),
        reltol = _resolve_termination(reltol, algorithm, :reltol, :tol, 1.0e-4),
        on_iteration,
    )
end

# Positional vararg constructor (requires at least 1 term to prevent collision with keyword constructor)
function IterativeReconstruction(
        reg::Union{Regularization, Component},
        more_regs::Union{Regularization, Component}...;
        algorithm = DEFAULT_ALGORITHMS,
        fidelity::DataFidelity = L2Loss(),
        signal_model = nothing,
        exact_opnorm::Bool = false,
        maxit::Union{Nothing, Integer, _NotGiven} = _NotGiven(),
        reltol::Union{Nothing, Real, _NotGiven} = _NotGiven(),
        on_iteration = nothing,
    )
    regs = (reg, more_regs...)
    return IterativeReconstruction(;
        regularization = regs,
        algorithm,
        fidelity,
        signal_model,
        exact_opnorm,
        maxit,
        reltol,
        on_iteration,
    )
end

# Rebuild `method` with a different regularization tuple, every other field carried over. The
# task-splitting path needs this per slice (λ is scale-compensated there); going through the
# keyword constructor keeps that call site from having to be edited every time a field is added.
function _with_regularization(method::IterativeReconstruction, regs::Tuple)
    return IterativeReconstruction(
        regs,
        method.algorithm,
        method.fidelity,
        method.signal_model,
        method.exact_opnorm;
        maxit = method.maxit,
        reltol = method.reltol,
        on_iteration = method.on_iteration,
    )
end

# The iteration limit and the tolerance a solve with `algorithm` (the one selected from
# `method.algorithm`) runs with: the algorithm's own where it sets one or the method defers
# (`nothing`), the method's otherwise.
_iteration_limit(method::IterativeReconstruction, algorithm) =
    (isnothing(method.maxit) || _algorithm_sets(algorithm, :maxit)) ? _algorithm_maxit(algorithm) : method.maxit
_uses_method_reltol(method::IterativeReconstruction, algorithm) =
    !isnothing(method.reltol) && !_algorithm_sets(algorithm, :tol)

progress_total(method::IterativeReconstruction, acq_data) = _iteration_limit(method, method.algorithm)
