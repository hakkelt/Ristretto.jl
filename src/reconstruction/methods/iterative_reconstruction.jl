"""
    IterativeReconstruction(regs...; algorithm = DEFAULT_ALGORITHMS, fidelity = L2Loss(),
                            signal_model = nothing, exact_opnorm = false, maxit = 100,
                            reltol = 1e-4, on_iteration = nothing)
    IterativeReconstruction(; regularization = (), kwargs...)

Reconstruct by solving an optimization problem, by default ½‖𝒜x − y‖² + R(x), with a proximal
or Krylov algorithm.

# Arguments
- `regs`: regularization terms, or [`Component`](@ref)s for an image decomposition; mixing the two
  throws an `ArgumentError`. With none, the problem is unregularized least squares (CG-SENSE).

# Keywords
- `algorithm`: a solver (`FISTA()`, `POGM()`, `ADMM()`, `CG()`, …) or a tuple of candidates, of
  which the first the problem parses into runs. The default is
  `(CG(), CGNR(), LBFGS(), POGM(), ADMM(), DouglasRachford())`.
- `fidelity`: [`L2Loss`](@ref) (default), [`HardConsistency`](@ref) or [`NoFidelity`](@ref).
- `signal_model`: a [`SignalModel`](@ref) mapping the optimization variable to the image, such as
  [`TemporalBasis`](@ref) or [`KSpaceToImage`](@ref); `nothing` (default) optimizes the image.
- `exact_opnorm`: compute `‖𝒜‖` with a converged iteration instead of the default upper estimate.
  The converged value is a slight underestimate; use it when the number itself is wanted.
- `maxit`: iteration limit (default `100`); `nothing` uses the algorithm's own.
- `reltol`: relative stopping tolerance (default `1e-4`): the solver's absolute tolerance is
  `max(10*eps, reltol * maximum(abs, x₀))`, with `x₀` the initial guess. `0` disables the test;
  `nothing` uses the algorithm's own criterion.
- `on_iteration`: `nothing` (default) or a callback `f(info)` called once per iteration (see below).

An algorithm constructed with its own `maxit` or `tol` (`FISTA(maxit = 500)`) runs by it; setting
the same limit on the method too throws an `ArgumentError`. A `LocallyLowRank` or
`MultiScaleLowRank` term with `shift = :random` cannot be solved by `POGM`, which the default tuple
contains: pass another `algorithm` or `shift`.

Step constants (`Lf`, Douglas–Rachford's `gamma`, `VuCondat`'s `beta_f`) are filled in from an
estimate of `‖𝒜‖` unless set on the algorithm, and `ADMM` runs with `cg_maxit = 10` unless given;
see "Operator norm, step size and λ" in the manual's Reconstruction Methods page.

# Observing the iterations
`f(info)` receives a `NamedTuple` with `iteration::Int` (1-based), `x` (the current estimate in the
units and shape `reconstruct` returns), `elapsed_ns::UInt64` (since the solve started) and, under
task splitting, `slice::String`; plus the fields the algorithm computes, absent where it does not:

| algorithm | extra fields |
|---|---|
| `POGM` / `FISTA` / `ISTA` | `objective`, `smooth_value`, `nonsmooth_value`, `stepsize`, `fixed_point_residual` |
| `DouglasRachford` | `objective`, `smooth_value`, `nonsmooth_value`, `fixed_point_residual` |
| `ADMM` | `primal_residual`, `dual_residual`, `iterate_change` |
| `CG` / `CGNR` | `residual_norm` |
| `ChambollePock` | `primal_change`, `dual_change` (`‖x - x⁻‖∞`, `‖y - y⁻‖∞`) |
| `NCG` / `LBFGS` | `objective`, `stepsize`, `gradient_norm` |

`smooth_value` costs one more application of `𝒜` per iteration. Split tasks may call `f`
concurrently, so it must be thread-safe; [`IterationTrace`](@ref) is.

# Examples
```julia
using Ristretto

# ℓ₁ penalty solved by FISTA, with its own iteration limit and tolerance
method = IterativeReconstruction(L1Wavelet(0.2f0); algorithm = FISTA(), maxit = 50, reltol = 1.0e-5)

# Two penalties; the algorithm is chosen from the default tuple
method = IterativeReconstruction(L1Wavelet(0.2f0), TotalVariation(0.1f0); maxit = 50)

# Image decomposition: one variable per component, the image is their sum
method = IterativeReconstruction(
    Component(:smooth, L2Image(0.01)), Component(:sparse, L1Image(5.0)); maxit = 30,
)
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
function _with_regularization(method::IterativeReconstruction, regs::Tuple; signal_model = method.signal_model)
    return IterativeReconstruction(
        regs,
        method.algorithm,
        method.fidelity,
        signal_model,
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
