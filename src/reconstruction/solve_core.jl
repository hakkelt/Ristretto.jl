"""
    _iterative_reconstruct_core(𝒜, acq_data, x₀_or_x₀s, scale, method, config; build, present = identity, prior = _NO_PRIOR, preconditioner = nothing)

Shared driver of the single-variable and `Component` iterative reconstructions: scale the k-space
and warm start, estimate the step constant, build the model with `build(𝒜, y; x₀)` (which returns
`(model, vars, auxiliaries)` as `build_model` does, `vars` a `Variable` or a tuple of them),
solve, and return the inverse-scaled solution.

`present(x)` turns an inverse-scaled iterate into the value `reconstruct` would return; it is
called only to build the `on_iteration` callback's `x`. `prior` is what forming the default warm
start computed ([`_warm_start_prior`](@ref)), reused instead of recomputed.
"""
function _iterative_reconstruct_core(
        𝒜, acq_data, x₀_or_x₀s, scale, method::IterativeReconstruction, config;
        build::Function, present::Function = identity, prior = _NO_PRIOR, preconditioner = nothing,
    )
    if scale != 1
        @step "Scaling k-space data" config begin
            acq_data = AcquisitionInfo(acq_data; kspace_data = _scale_kspace(acq_data.kspace_data, scale))
            # Solver iterates in scaled units, so warm start and tolerance must match.
            x₀_or_x₀s = _scale_x0(x₀_or_x₀s, scale)
        end
    end
    # `‖𝒜‖` is wanted only as a step size: a proximal algorithm needs `Lf`, not a unit-norm
    # operator. Scaling `𝒜` by `1/L` would also multiply the effective regularization weight by `L`
    # and return the image `L` times too large. See `docs/src/high-level/methods.md`, "Operator
    # norm, step size and λ".
    # `@printing_step`, not `@step`: `@step`'s verbose path runs its body inside `@spawn`, so the
    # `model` / `vars` bindings would live only in that task's closure — the solve closures below
    # capture them, and neither inference (JET) nor a reader can then see they are defined.
    @printing_step "Building optimization model" config begin
        model, vars, auxiliaries = build(𝒜, _measurement(acq_data.kspace_data); x₀ = x₀_or_x₀s)
    end
    # A tuple of algorithms is resolved to the one `solve` would run before anything is estimated
    # for it: whether `‖𝒜‖` is needed depends on that algorithm alone.
    selected_algorithm = _select_algorithm(model, method.algorithm)
    should_estimate_L = _should_estimate_operator_norm(method, selected_algorithm)
    # `prior.L` lets a caller that already estimated `‖𝒜‖` for the warm start
    # (`_direct_reconstruct`/`_direct_reconstruct_components`) hand it in instead of paying for
    # `estimate_opnorm` a second time here.
    L = should_estimate_L ? _stepsize_opnorm(𝒜, method, config, prior) : nothing
    @printing_step "Reconstructing image" config begin
        verbose, freq, display = solver_output(config.verbosity, _iteration_limit(method, selected_algorithm))
        R_type = real(eltype(_first_x0(x₀_or_x₀s)))
        solver_kwargs = _solver_kwargs(method, selected_algorithm, x₀_or_x₀s, (; freq, verbose, display))
        algorithm = _algorithm_with_step_size(
            selected_algorithm, 𝒜, method, model, vars, L, preconditioner; eltype_real = R_type,
        )
        algorithm = _set_admm_penalty(
            algorithm, 𝒜, acq_data, isnothing(L) ? prior.L : L, method, config;
            eltype_real = R_type, curvature = prior.curvature,
        )
        algorithm = _hand_over_normal_rhs(
            algorithm, x₀_or_x₀s, prior.warm_start_divisor, model, vars, auxiliaries, method
        )
        # Only add `hook` to the keyword set when a callback was actually supplied: leaving it out
        # keeps the algorithm's `hook` field `Nothing`-typed, and `ProximalAlgorithms._run_hook`
        # then compiles to nothing at all inside the iteration loop.
        if !isnothing(method.on_iteration)
            hook = _iteration_hook(
                method.on_iteration, _image_selector(model, vars, auxiliaries), present,
                (!config.disable_inverse_scale_output && scale != 1) ? scale : nothing,
                config.slice_id,
            )
            solver_kwargs = (; solver_kwargs..., hook)
        end
        _solve_explaining_parse_errors(model, algorithm, solver_kwargs, method)
        # Read the solution from the image variable(s) themselves: once a regularization contributes
        # auxiliary variables (e.g. total generalized variation), the solver returns them alongside the
        # image and its ordering is not something to depend on.
        x = _extract_solution(vars)
    end
    if !config.disable_inverse_scale_output && scale != 1
        @step "Inverse scaling image" config begin
            x = _inv_scale(x, scale)
        end
    end
    return x
end

# `prior.L` when the caller already estimated `‖𝒜‖`, else a fresh estimate.
_stepsize_opnorm(𝒜, method, config, prior) =
    isnothing(prior.L) ? _operator_norm_for_stepsize(𝒜, method, config) : prior.L

"""
    _solver_kwargs(method, algorithm, x₀_or_x₀s, output_kwargs) -> NamedTuple

The keywords passed to `solve`: `output_kwargs` (`freq`, `verbose`, `display`), then `maxit` and
`stop` from the method. The algorithm's own `maxit`/`tol` apply when it sets them or the method
defers to them (`nothing`): the corresponding keyword is then left out of the `solve` call
entirely, because `ProximalAlgorithms.override_parameters` merges what is passed here *last* and
would otherwise overwrite e.g. `algorithm = FISTA(maxit = 500)`.
"""
function _solver_kwargs(method, algorithm, x₀_or_x₀s, output_kwargs)
    solver_kwargs = output_kwargs
    if !isnothing(method.maxit) && !_algorithm_sets(algorithm, :maxit)
        solver_kwargs = (; solver_kwargs..., maxit = method.maxit)
    end
    if _uses_method_reltol(method, algorithm)
        stop = _reltol_stopping_criterion(method, algorithm, x₀_or_x₀s)
        solver_kwargs = (; solver_kwargs..., stop)
    end
    return solver_kwargs
end

# Ristretto's `reltol` is relative to the initial estimate; ProximalAlgorithms' `tol` is
# absolute, and this is where the one is turned into the other. `reltol = 0` runs
# `maxit` iterations even past an exact fixed point, which one step reaches when
# `𝒜ᴴ𝒜` is a multiple of the identity. A Krylov solver is the exception: its
# recurrence divides by the residual norm, so it still stops at an exact solution.
function _reltol_stopping_criterion(method, algorithm, x₀_or_x₀s)
    method.reltol == 0 && !_is_krylov_solver(algorithm) && return (_, _) -> false
    ϵ = eps(real(eltype(_first_x0(x₀_or_x₀s))))
    tol = method.reltol == 0 ? 0 : max(ϵ * 10, method.reltol * _max_abs(x₀_or_x₀s))
    return (iter, state) -> _stop(tol, method.reltol, iter, state)
end

_stop(tol, reltol, iter, state) = ProximalAlgorithms.default_stopping_criterion(tol, iter, state)

# ADMM's own rule compares the residuals with `tol` times their normalization, which mixes the
# absolute `tol` with a magnitude and makes the test depend on the scale of the data. The residual
# ratios are dimensionless, so they are compared with `reltol` itself.
function _stop(tol, reltol, ::ProximalAlgorithms.ADMMIteration, state)
    isfinite(state.Δx_norm) || return true
    return state.Δx_norm <= tol &&
        all(state.rᵏ_norm .<= reltol .* state.ϵᵖʳⁱ) &&
        all(state.sᵏ_norm .<= reltol .* state.ϵᵈᵘᵃ)
end

"""
    _algorithm_with_step_size(algorithm, 𝒜, method, model, vars, L, preconditioner; eltype_real) -> algorithm

Return `algorithm` with its default parameters filled in from the step constant `Lf`, the Lipschitz
safeguard dropped when `‖𝒜‖` is certified, and a preconditioner's step sizes applied. `L` is
`‖𝒜‖`, or `nothing` when it was not estimated.

For `n` variables sharing `𝒜` the data term is ½‖𝒜(x₁ + … + xₙ) − y‖², whose gradient has
Lipschitz constant `‖[𝒜 … 𝒜]‖² = n‖𝒜‖²`; a smooth regularization term adds its own constant.
"""
function _algorithm_with_step_size(algorithm, 𝒜, method, model, vars, L, preconditioner; eltype_real)
    Lf = isnothing(L) ? nothing :
        eltype_real(_n_vars(vars) * L^2 + _smooth_regularization_lipschitz(model, method.fidelity))
    algorithm = patch_algorithm_with_default_values(algorithm, Lf; eltype_real)
    if !isnothing(L) && _certified_opnorm(𝒜, method)
        algorithm = _without_lipschitz_safeguard(algorithm)
    end
    # The step sizes that go with a preconditioned data term (`_ChambollePockPreconditioner`).
    if !isnothing(preconditioner) && !isnothing(preconditioner.steps)
        algorithm = ProximalAlgorithms.override_parameters(algorithm; preconditioner.steps...)
    end
    return algorithm
end

"""
    _solve_explaining_parse_errors(model, algorithm, solver_kwargs, method)

Run `solve(model, algorithm; solver_kwargs...)` inside [`with_serial_blas`](@ref), turning the
parser's "cannot parse this problem for solver" error into an `ArgumentError` that names the data
fidelity and regularization types.
"""
function _solve_explaining_parse_errors(model, algorithm, solver_kwargs, method)
    try
        with_serial_blas() do
            solve(model, algorithm; solver_kwargs...)
        end
    catch e
        if e isa ErrorException && occursin("cannot parse this problem for solver", e.msg)
            reg_types = map(typeof, ensure_tuple(method.regularization))
            throw(
                ArgumentError(
                    "Cannot parse problem for algorithm $(typeof(algorithm)). " *
                        "Data fidelity: $(typeof(method.fidelity)), Regularization: $(reg_types). " *
                        "Check that the objective satisfies the solver assumptions."
                )
            )
        else
            rethrow(e)
        end
    end
    return nothing
end

_scale_x0(x₀::AbstractArray, scale) = x₀ ./ scale
_scale_x0(x₀s::Tuple, scale) = map(x -> x ./ scale, x₀s)

_inv_scale(x::AbstractArray, scale) = x .* scale
_inv_scale(xs::Tuple, scale) = map(x -> x .* scale, xs)

_max_abs(x₀::AbstractArray) = maximum(abs, x₀)
_max_abs(x₀s::Tuple) = maximum(x -> maximum(abs, x), x₀s)

_first_x0(x₀::AbstractArray) = x₀
_first_x0(x₀s::Tuple) = x₀s[1]

_n_vars(::Variable) = 1
_n_vars(vars::Tuple) = length(vars)

# A copy, so the returned image is never aliased to the solver's buffers or to a caller-provided
# initial guess.
_extract_solution(x_var::Variable) = copy(~x_var)
_extract_solution(vars::Tuple) = map(v -> copy(~v), vars)

"""
    _image_selector(model, vars, auxiliaries) -> Function

Return a function mapping the solver's iterate to the part `vars` stand for. Once a regularization
adds auxiliary variables (total generalized variation's vector field), the iterate is an
`ArrayPartition` over every variable of `model` in the order `solve` extracts them; the positions
of `vars` are looked up once, and the selector returns the image array for a single `Variable` or
the tuple of component arrays for a tuple. Without auxiliaries it is `identity`.
"""
function _image_selector(model, vars, auxiliaries)
    isempty(auxiliaries) && return identity
    # `solve` wraps a single `Term` in a `TermSet` before extracting, so the same is done here.
    terms = model isa StructuredOptimization.TermSet ? model : StructuredOptimization.TermSet(model)
    order = StructuredOptimization.extract_variables(terms)
    positions = map(v -> findfirst(u -> u === v, order), ensure_tuple(vars))
    return function (raw)
        parts = raw.x
        picked = map(i -> parts[i], positions)
        return vars isa Variable ? only(picked) : picked
    end
end

"""
    _iteration_hook(on_iteration, select, present, scale, slice_id) -> Function

Return the `hook(k, alg, iter, state)` handed to `ProximalAlgorithms`, which calls the user's
`on_iteration`. The solver's iterate is in its scaled units and is overwritten in place, so it is
narrowed by `select` ([`_image_selector`](@ref)), copied, inverse-scaled (unless `scale === nothing`,
the `disable_inverse_scale_output` case) and passed through `present` first. `elapsed_ns` counts
from when the hook is built, immediately before `solve`, on the monotonic `time_ns` clock.
"""
function _iteration_hook(on_iteration, select, present::Function, scale, slice_id)
    t₀ = time_ns()
    return function (k, alg, iter, state)
        raw = select(_primal_solution(iter, alg.solution(iter, state)))
        x = present(isnothing(scale) ? _copy_iterate(raw) : _inv_scale(raw, scale))
        base = (; iteration = k, x = x, elapsed_ns = time_ns() - t₀)
        info = merge(base, _iteration_metrics(iter, state))
        on_iteration(isnothing(slice_id) ? info : merge(info, (; slice = slice_id)))
        return nothing
    end
end

# The primal part of what a solver's `solution` returns: the primal-dual family returns the pair
# `(x, y)`, every other algorithm the primal iterate alone.
_primal_solution(iter, sol) = sol
_primal_solution(::Union{ProximalAlgorithms.AFBAIteration, ProximalAlgorithms.ChambollePockIteration}, sol::Tuple) = first(sol)

_copy_iterate(x::AbstractArray) = copy(x)
_copy_iterate(xs::Tuple) = map(copy, xs)

"""
    _iteration_metrics(iter, state) -> NamedTuple

Return the algorithm-specific part of an `on_iteration` payload, read off the solver state: only the
quantities the algorithm computes, and the empty `NamedTuple` for an algorithm without convergence
metrics. The names follow `docs/src/high-level/algorithms.md`.
"""
_iteration_metrics(iter, state) = (;)

function _iteration_metrics(
        iter::Union{
            ProximalAlgorithms.ForwardBackwardIteration,
            ProximalAlgorithms.FastForwardBackwardIteration,
            ProximalAlgorithms.POGMIteration,
        }, state,
    )
    # The solver's own `state.f_x` comes from `gradient!`, which for a least-squares term folded
    # into its normal operator expands the quadratic: near the solution that value is rounding
    # noise in Float32 (and can be negative). The reported value is evaluated again from the
    # residual, which costs one application of the operator per reported iteration.
    f_x = _smooth_value(iter.f, state.x)
    return (;
        objective = f_x + state.g_z,
        smooth_value = f_x,
        nonsmooth_value = state.g_z,
        stepsize = state.gamma,
        fixed_point_residual = norm(state.res, Inf) / state.gamma,
    )
end

_smooth_value(f, x) = real(f(x))

function _iteration_metrics(iter::ProximalAlgorithms.DouglasRachfordIteration, state)
    return (;
        objective = state.f_y + state.g_z,
        smooth_value = state.f_y,
        nonsmooth_value = state.g_z,
        fixed_point_residual = norm(state.res, Inf) / iter.gamma,
    )
end

# `rᵏ_norm` / `sᵏ_norm` are per-block vectors (one entry per splitting block); reducing them with
# `maximum` keeps the payload's field types the same whatever the problem's block structure is,
# which is what lets a trace of these be collected into a concrete vector.
function _iteration_metrics(::ProximalAlgorithms.ADMMIteration, state)
    return (;
        primal_residual = maximum(state.rᵏ_norm),
        dual_residual = maximum(state.sᵏ_norm),
        iterate_change = state.Δx_norm,
    )
end

_iteration_metrics(::ProximalAlgorithms.AbstractCGIteration, state) = (; residual_norm = sqrt(state.r²))

function _iteration_metrics(::ProximalAlgorithms.ChambollePockIteration, state)
    primal_change, dual_change = ProximalAlgorithms._cp_changes(state)
    return (; primal_change, dual_change)
end

function _iteration_metrics(
        ::Union{ProximalAlgorithms.NonlinearCGIteration, ProximalAlgorithms.LimitedMemoryBFGSIteration}, state,
    )
    return (; objective = state.f_x, stepsize = state.alpha, gradient_norm = norm(state.grad, Inf))
end

function get_reasonable_freq(maxit)
    reasonable_freqs = [1, 5, 10, 20, 50, 100]
    freq_i = findfirst(x -> x >= maxit ÷ 20, reasonable_freqs)
    return isnothing(freq_i) ? 100 : reasonable_freqs[freq_i]
end

# `AbstractCGIteration`, not the two concrete unpreconditioned types: `PCGIteration` and
# `PCGNRIteration` (`CG(; P)` / `CGNR(; P)`) are Krylov methods too, and a Krylov subspace never
# reads the `Lf` hint that `estimate_opnorm` would be paid for.
_is_krylov_solver(::ProximalAlgorithms.IterativeAlgorithm{<:ProximalAlgorithms.AbstractCGIteration}) = true
_is_krylov_solver(::Type{<:ProximalAlgorithms.AbstractCGIteration}) = true
_is_krylov_solver(algs::Tuple) = all(_is_krylov_solver, algs)
_is_krylov_solver(::Any) = false

"""
    _should_estimate_operator_norm(method, algorithm = method.algorithm) -> Bool

Return whether `‖𝒜‖` is worth computing: whether `algorithm` takes an `Lf` ([`consumes_lf`](@ref)),
and the solve is not an unregularized CG/CGNR solve, which is scale invariant. For a tuple of
candidates it is `true` when any candidate takes `Lf`, as the default tuple's `POGM` does, even if
another candidate is the one that runs. A solve that needs no `‖𝒜‖` scales its warm start with
[`_warm_start_scale_proxy`](@ref) instead.
"""
function _should_estimate_operator_norm(method::IterativeReconstruction, algorithm = method.algorithm)
    is_pure_cg = isempty(method.regularization) && _is_krylov_solver(algorithm)
    return !is_pure_cg && consumes_lf(algorithm)
end

"""
    _select_algorithm(model, algorithm)

Return the algorithm `solve(model, algorithm)` runs: `algorithm` itself, or for a tuple the first
candidate the model parses into (`StructuredOptimization.select_solver`). A tuple none of whose
members fits is returned unchanged, so that `solve` reports why.
"""
_select_algorithm(model, algorithm) = algorithm
_select_algorithm(model, algorithms::Tuple) = something(select_solver(model, algorithms), algorithms)

"""
    _scale_default_warm_start(𝒜, x̂, y, method, config) -> (x̂, L_or_nothing, curvature_or_nothing)

Put the default warm start `x̂ = 𝒜'y` on the image's scale by dividing it by an estimate of
`ρ(𝒜'𝒜)` (one Landweber step), and return the operator norm `L` when it was computed, or else the
curvature estimate ([`_warm_start_scale_proxy`](@ref)) it was divided by. Used by both the
single-variable and the component path.

`L` is computed when the algorithm needs it as its step constant (for a tuple, when any candidate
does), and then scales the warm start too: the proxy is cheaper but lands below `ρ(𝒜'𝒜)`, and
CG-SENSE with the default tuple converges more slowly from it.
"""
function _scale_default_warm_start(𝒜, x̂, y, method::IterativeReconstruction, config)
    if _should_estimate_operator_norm(method)
        L = _operator_norm_for_stepsize(𝒜, method, config)
        return _scale_x0(x̂, L^2), L, nothing
    end
    ρ = _warm_start_scale_proxy(𝒜, x̂, config, y)
    return _scale_x0(x̂, ρ), nothing, ρ
end

"""
    _warm_start_prior(L, curvature)

Return what forming the default warm start `x̂ = 𝒜'y` learned, for
[`_iterative_reconstruct_core`](@ref) to reuse: the operator norm `L` (or `nothing`), the curvature
estimate that scaled the warm start (or `nothing`), and the divisor `x̂` was scaled by (`L²`, the
curvature, or 1), so that `𝒜'y` is the warm start times the divisor and need not be kept. The
curvature is the Rayleigh quotient of `𝒜'𝒜` at `x̂`, which the scaling of the warm start and of
the data leaves unchanged. `_NO_PRIOR` stands for a warm start that was not the default one.
"""
_warm_start_prior(L, curvature) =
    (; L, curvature, warm_start_divisor = isnothing(L) ? something(curvature, 1) : L^2)
const _NO_PRIOR = (; L = nothing, curvature = nothing, warm_start_divisor = nothing)

"""
    _warm_start_scale_proxy(𝒜, x̂, config, y = nothing) -> Real

Return an estimate of `‖𝒜‖²` from one application of `𝒜` and `𝒜'`, to put the default warm start
`x̂ = 𝒜'y` on the image's scale when nothing else in the solve needs the operator norm
([`_should_estimate_operator_norm`](@ref) is `false`).

It is the Rayleigh quotient `⟨x̂, 𝒜'𝒜x̂⟩ / ⟨x̂, x̂⟩`, which approaches `ρ(𝒜'𝒜)` from below and is
close because `𝒜'y` already lies in the operator's dominant subspace. It is accurate enough to
remove an order-of-magnitude scale mismatch, not to set a step size.

Given `y` with `x̂ = 𝒜'y` exactly, it takes one application of `𝒜` only: `𝒜'` is the adjoint of `𝒜`
up to a positive scalar `c` (`⟨u, 𝒜'v⟩ = c⟨𝒜u, v⟩`), so the quotient is `‖𝒜x̂‖² / Re⟨𝒜x̂, y⟩`
whatever `c` is. A density-compensated NFFT's `𝒜'` is `𝒜ᴴW`, so there `y` is `nothing` (see
[`_adjoint_measurement`](@ref)) and both operators are applied.
"""
function _warm_start_scale_proxy(𝒜, x̂::AbstractArray, config, y = nothing)
    local ρ
    # `@printing_step`, not `@step`, for the same reason as `_operator_norm_for_stepsize`.
    @printing_step "Estimating the warm-start scale" config begin
        # Serial BLAS for the inner products, as for the operator norm (see
        # `_operator_norm_for_stepsize`).
        ρ = with_serial_blas() do
            R = real(eltype(x̂))
            # Unnamed: `dot` of two `NamedDimsArray`s is the generic element loop, scalar indexing
            # on a device array.
            u = unname(x̂)
            if isnothing(y)
                denom = real(dot(u, u))
                num = denom > 0 ? real(dot(u, unname(𝒜' * (𝒜 * x̂)))) : zero(denom)
            else
                v = unname(𝒜 * x̂)
                num = real(dot(v, v))
                denom = real(dot(v, unname(y)))
            end
            # A zero (or numerically degenerate) warm start needs no correction.
            return num > 0 && denom > 0 ? R(num / denom) : one(R)
        end
    end
    return ρ
end

"""
    _adjoint_measurement(acq_data) -> Union{AbstractArray, Nothing}

The measurement `y`, for [`_warm_start_scale_proxy`](@ref) to take its one-application quotient
with, or `nothing` when the encoding operator's `𝒜'` is not a positive multiple of its adjoint:
a density compensation function makes it `𝒜ᴴW`.
"""
_adjoint_measurement(acq_data) = _measurement(acq_data.kspace_data)
_adjoint_measurement(acq_data::NonCartesianAcquisitionInfo) =
    isnothing(acq_data.dcf) ? _measurement(acq_data.kspace_data) : nothing

_admm_start_penalty(c::Component) = _admm_start_penalty(c.regularizations)
_admm_start_penalty(terms::Tuple) = minimum(_admm_start_penalty, terms; init = ADMM_START_PENALTY)

"""
    _admm_penalty_defaults(kwargs, regularization) -> NamedTuple

The penalty keywords to add to those the caller gave ADMM: a starting `rho`, and the adaptive
sequence it starts unless the caller chose one (`rho` alone would mean a fixed penalty). Empty when
the caller gave a `rho`, by itself or in the penalty sequence, or chose `FixedPenalty`.
"""
function _admm_penalty_defaults(kwargs, regularization)
    rho = _admm_start_penalty(regularization)
    sequence = get(kwargs, :penalty_sequence, nothing)
    if !isnothing(get(kwargs, :rho, nothing))
        return (;)
    elseif isnothing(sequence)
        return (; rho, penalty_sequence = ProximalAlgorithms.SpectralRadiusApproximationPenalty())
    elseif sequence isa ProximalAlgorithms.FixedPenalty || !isnothing(sequence.rho)
        return (;)
    else
        return (; rho)
    end
end

"""
    _set_admm_penalty(algorithm, 𝒜, acq_data, L, method, config; eltype_real, curvature = nothing) -> algorithm

Give ADMM a starting penalty `ρ` where the caller set none ([`_admm_penalty_defaults`](@ref)), and
multiply `ρ`, given or not, by the curvature `‖𝒜‖²` of the data term, so that it means the same for
every encoding. ADMM's `x`-update solves `(𝒜'𝒜 + ρ B'B) x = …`, and `‖𝒜‖²` is about 1 for a
Cartesian encoding and about 2·10⁶ for a radial NFFT one; an absolute `ρ` small next to `‖𝒜‖²`
falls below `Float32` rounding and makes the result independent of `λ`.

Without a least-squares data term (`HardConsistency`, `NoFidelity`) the `x`-update has no `𝒜'𝒜`,
and a missing `ρ` stays at `ProximalAlgorithms`' own default.

What the caller gave is never replaced: a `rho`, a `penalty_sequence` with its settings, or a
`rho_scale`, which then takes the place of `‖𝒜‖²`. `‖𝒜‖²` is `L²` when the norm was estimated,
else the Rayleigh quotient of `𝒜'𝒜` at `𝒜'y` ([`_warm_start_scale_proxy`](@ref)): the
`curvature` the default warm start computed, or one computed here. A warm start supplied by the
caller is not used for it, since the penalty would then depend on the initial guess.
"""
_set_admm_penalty(algorithm, 𝒜, acq_data, L, method, config; eltype_real, curvature = nothing) = algorithm

function _set_admm_penalty(
        algorithm::ProximalAlgorithms.IterativeAlgorithm{ProximalAlgorithms.ADMMIteration},
        𝒜, acq_data, L, method::IterativeReconstruction, config; eltype_real, curvature = nothing,
    )
    kwargs = algorithm.kwargs
    defaults = if method.fidelity isa L2Loss
        _admm_penalty_defaults(kwargs, ensure_tuple(method.regularization))
    else
        (;) # no 𝒜'𝒜 in the x-update for the start to be relative to
    end
    rho_scale = if haskey(kwargs, :rho_scale)
        kwargs[:rho_scale]
    elseif !isnothing(L)
        eltype_real(L^2)
    elseif !isnothing(curvature)
        eltype_real(curvature)
    else
        eltype_real(_admm_curvature(𝒜, acq_data, config))
    end
    return ProximalAlgorithms.override_parameters(algorithm; defaults..., rho_scale)
end

"""
    _hand_over_normal_rhs(algorithm, x₀, divisor, model, vars, auxiliaries, method) -> algorithm

Give CGNR, PCGNR or ADMM the right-hand side `𝒜'y` of its normal equations, which forming the
default warm start already computed, instead of letting the algorithm apply `𝒜'` to the
measurement once more. `x₀` is that warm start in the solver's units, `𝒜'y / (divisor·scale)`
(see [`_warm_start_prior`](@ref)), and the model's data term is `½‖𝒜x - y/scale‖²`, so the
right-hand side is `x₀ · divisor`.

Only for the plain least-squares data term (`L2Loss`) over the image alone: an auxiliary variable
(total generalized variation) or a component tuple makes the data term's operator act on more than
the image, and its right-hand side is then not `𝒜'y`. ADMM also gets nothing when the model has a
second quadratic term, such as [`L2Image`](@ref): either one may become the least-squares term of
the `x`-update, whose right-hand side is `𝒜'y` only for the data term.
"""
_hand_over_normal_rhs(algorithm, x₀, divisor, model, vars, auxiliaries, method) = algorithm

function _hand_over_normal_rhs(
        algorithm::ProximalAlgorithms.IterativeAlgorithm{
            <:Union{ProximalAlgorithms.CGNRIteration, ProximalAlgorithms.PCGNRIteration, ProximalAlgorithms.ADMMIteration},
        },
        x₀::AbstractArray, divisor::Real, model, vars::Variable, auxiliaries, method::IterativeReconstruction,
    )
    (method.fidelity isa L2Loss && isempty(auxiliaries)) || return algorithm
    if algorithm isa ProximalAlgorithms.IterativeAlgorithm{ProximalAlgorithms.ADMMIteration} &&
            count(term -> term.f isa SqrNormL2, model) > 1
        return algorithm
    end
    haskey(algorithm.kwargs, :AHb) && return algorithm
    AHb = unname(x₀) .* real(eltype(x₀))(divisor)
    return ProximalAlgorithms.override_parameters(algorithm; AHb)
end

_admm_curvature(𝒜, acq_data, config) =
    _warm_start_scale_proxy(𝒜, 𝒜' * _measurement(acq_data.kspace_data), config, _adjoint_measurement(acq_data))

# `‖𝒜‖` (or `‖W½𝒜‖`) from above, for a step size.
#
# On a Cartesian grid `estimate_opnorm` returns the closed-form `opnorm_bound`, at or above `‖𝒜‖`
# by construction. A non-Cartesian `𝒜` has none, and there the residual estimate `sqrt(θ + ‖r‖)` of
# Lanczos is taken (`failure_probability = nothing`) instead of the probabilistic bound. The
# probabilistic bound's step count is set by the worst spectrum of the size, and encoding operators
# are far from it: every non-Cartesian trajectory oversamples the k-space center, so without
# density compensation the top eigenvalue of `𝒜ᴴ𝒜` stands clear of the rest, and with it the top
# few are within 1% of each other with nothing above them; Lanczos stops in a few steps either way.
# It is not a certificate: a top eigenvalue the start vector barely sees would go unnoticed.
# FISTA and POGM shorten their step when successive gradients show it was too long
# (`lipschitz_safeguard`), which covers the rest.
#
# `residual_margin` is the residual test's margin when there is no closed-form bound; a closed-form
# bound is certified at `OPNORM_REL_MARGIN` whatever it is, since certifying it more tightly costs
# tens of steps and changes nothing returned. The residual estimate stops as soon as it is within
# the margin, so the margin is also how high it may come out.
function _encoding_opnorm(𝒜; residual_margin = OPNORM_REL_MARGIN)
    isfinite(AbstractOperators.opnorm_bound(𝒜)) &&
        return AbstractOperators.estimate_opnorm(𝒜; rel_margin = OPNORM_REL_MARGIN)
    return AbstractOperators.estimate_opnorm(𝒜; rel_margin = residual_margin, failure_probability = nothing)
end

# Whether the `‖𝒜‖` of `_operator_norm_for_stepsize` is at or above the norm by construction: the
# estimate of an `𝒜` with a finite closed-form `opnorm_bound` (every Cartesian encoding operator).
# The residual estimate of a non-Cartesian `𝒜` can come out low, and so can the converged `opnorm`
# of `exact_opnorm`, a Krylov iteration that approaches the norm from below, unless the operator
# has its norm in closed form.
_certified_opnorm(𝒜, method::IterativeReconstruction) =
    method.exact_opnorm ? AbstractOperators.has_fast_opnorm(𝒜) : isfinite(AbstractOperators.opnorm_bound(𝒜))

# FISTA's and POGM's secant safeguard guards a fixed step against an `Lf` that came out low, at the
# cost of a reduction over four arrays per iteration, and on a GPU each reduction waits for the
# device. With `‖𝒜‖` certified it does not shorten the step (a smooth regularization term's
# constant is a bound with probability 1 - 10⁻³), so it is turned off, unless the algorithm was
# given a setting.
_without_lipschitz_safeguard(algorithm) = algorithm
function _without_lipschitz_safeguard(
        algorithm::ProximalAlgorithms.IterativeAlgorithm{
            <:Union{ProximalAlgorithms.FastForwardBackwardIteration, ProximalAlgorithms.POGMIteration},
        },
    )
    haskey(algorithm.kwargs, :lipschitz_safeguard) && return algorithm
    return ProximalAlgorithms.override_parameters(algorithm; lipschitz_safeguard = false)
end

# `‖K‖` of a regularization operator from above, at the margin every reconstruction norm asks for.
_regularization_opnorm(K) = AbstractOperators.estimate_opnorm(K; rel_margin = OPNORM_REL_MARGIN)

# `‖𝒜‖`, for use as `Lf = n‖𝒜‖²` and/or to scale-correct the default warm start, from above (see
# `_encoding_opnorm`): that is the direction a step size needs. How much overshoot to accept comes
# from `OPNORM_REL_MARGIN`. `exact_opnorm = true` still swaps in the converged `opnorm` for callers
# who want the number itself.
function _operator_norm_for_stepsize(𝒜, method::IterativeReconstruction, config)
    local L
    # `@printing_step`, not `@step`: the latter runs its body in a `@spawn`, so `L` would be
    # bound only inside that task's closure.
    #
    # The iteration is level-1 BLAS on one work item, like the solve, so it runs under the
    # same serial-BLAS scope. Outside it, its `dot` and `norm` start MKL's OpenMP team at full
    # width, which re-pins the Julia threads and slows the solve that follows.
    @printing_step "Estimating the operator norm" config begin
        L = with_serial_blas() do
            method.exact_opnorm ? LinearAlgebra.opnorm(𝒜) : _encoding_opnorm(𝒜; residual_margin = LF_REL_MARGIN)
        end
    end
    @argcheck L != 0 "Cannot reconstruct with an encoding operator of zero norm"
    return L
end

# The Lipschitz constant of the gradient of every smooth regularization term, summed.
#
# The parser puts every smooth term into the algorithm's smooth part together with the data term,
# so the step size has to cover their curvature as well: `λ⋅f(K x)` contributes `λ⋅L_f⋅‖K‖²`.
# Leaving it out is harmless while it is small next to `‖𝒜‖²`, but an edge-preserving roughness
# term at its default `δ` has about twenty times the data term's curvature, and the solve then
# oscillates. Summing over terms of different variables overstates the constant of the joint
# gradient (whose Hessian is block diagonal), which only costs step length.
#
# `build_model` puts the least-squares data term first.
_smooth_regularization_lipschitz(model, fidelity) =
    sum(_term_gradient_lipschitz, _regularization_terms(model, fidelity); init = 0.0)

_regularization_terms(model::StructuredOptimization.Term, fidelity) =
    fidelity isa L2Loss ? () : (model,)
_regularization_terms(model::StructuredOptimization.TermSet, fidelity) =
    fidelity isa L2Loss ? Base.tail(model.terms) : model.terms

function _term_gradient_lipschitz(t::StructuredOptimization.Term)
    StructuredOptimization.is_smooth(t) || return 0.0
    L_f = _gradient_lipschitz(t.f)
    iszero(L_f) && return 0.0
    K = StructuredOptimization.operator(t)
    normK = with_serial_blas(() -> _regularization_opnorm(K))  # see `_operator_norm_for_stepsize`
    return Float64(t.lambda * L_f * normK^2)
end

# Lipschitz constant of `∇f`. A smooth function this does not know contributes nothing.
_gradient_lipschitz(f::SqrNormL2) = Float64(maximum(f.lambda))
_gradient_lipschitz(f::SeparableHuberLoss) = Float64(maximum(f.mu))
_gradient_lipschitz(f::HuberLoss) = Float64(f.mu)
_gradient_lipschitz(::Any) = 0.0
