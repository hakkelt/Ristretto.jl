"""
    build_model(𝒜::AbstractOperator, y::AbstractArray, reg::Regularization; threaded = true, x₀ = nothing, fidelity = L2Loss())
    build_model(𝒜::AbstractOperator, y::AbstractArray, regs::Tuple; threaded = true, x₀ = nothing, fidelity = L2Loss())

Build a StructuredOptimization.jl model from the encoding operator, the measured data and one or
more regularizations.

# Arguments
- `𝒜::AbstractOperator`: the encoding operator.
- `y::AbstractArray`: the measured data.
- `reg::Regularization` or `regs::Tuple`: the regularization terms; `()` for none.
- `threaded::Bool`: whether the regularization operators use threading.
- `x₀::Union{Nothing,AbstractArray}`: the initial value of the image variable (default `𝒜' * y`).
  It is copied.
- `fidelity::DataFidelity`: the data term, see [`L2Loss`](@ref), [`HardConsistency`](@ref) and
  [`NoFidelity`](@ref).

# Returns
`(terms, x, auxiliaries)`:
- `terms`: the terms of the optimization problem, the data term first;
- `x::Variable`: the image variable. Read the solution from `~x` after the solve;
- `auxiliaries::Tuple`: the extra variables the regularizations introduced (see
  [`materialize_with_auxiliaries`](@ref)), usually empty. With one, the position of the image
  in the solver's own variable tuple is not defined, which is why `x` is returned.

# Example
```julia
julia> using Ristretto, Ristretto.StructuredOptimization
julia> x = rand(8, 8)
julia> 𝒜 = Eye(x)
julia> y = 𝒜 * x .+ 0.01 .* rand
julia> reg = L1Image(0.2)
julia> terms, x̂, _ = build_model(𝒜, y, reg; threaded=false)
julia> solve(terms, FISTA(maxit = 50))
julia> ~x̂
```
"""
function build_model(
        𝒜::AbstractOperator, y::AbstractArray, reg::Regularization;
        threaded::Bool = true, x₀::Union{Nothing, AbstractArray} = nothing,
        fidelity::DataFidelity = L2Loss(),
    )
    return build_model(𝒜, y, (reg,); threaded, x₀, fidelity)
end

"""
	patch_algorithm_with_default_values(algorithm, Lf::Union{Nothing,Real}=nothing)

Fill in algorithm defaults that depend on the model just built. `Lf`, when not `nothing`, is the
Lipschitz-constant hint appropriate for the (possibly multi-variable) data term against the actual
operator the model was built with. It is `nothing` when the algorithm does not read one
([`consumes_lf`](@ref)), and a constant the algorithm already carries is never overridden.
"""
function patch_algorithm_with_default_values(
        algorithm::ProximalAlgorithms.IterativeAlgorithm{T}, Lf::Union{Nothing, Real} = nothing;
        eltype_real::Type{<:Real} = Float64,
    ) where {
        T <: Union{
            ProximalAlgorithms.ForwardBackwardIteration,
            ProximalAlgorithms.FastForwardBackwardIteration,
            ProximalAlgorithms.POGMIteration,
        },
    }
    if Lf !== nothing && :Lf ∉ keys(algorithm.kwargs)
        return ProximalAlgorithms.override_parameters(algorithm; Lf)
    else
        return algorithm
    end
end

function patch_algorithm_with_default_values(
        algorithm::ProximalAlgorithms.IterativeAlgorithm{ProximalAlgorithms.ADMMIteration}, Lf::Union{Nothing, Real} = nothing;
        eltype_real::Type{<:Real} = Float64,
    )
    # `cg_maxit` is capped well below ADMM's own default of 100 because the inner CG is warm-started
    # from the previous outer iterate, so a short solve per outer step is enough.
    #
    # Neither `rho` nor `cg_tol` is defaulted here, and both omissions are deliberate.
    #
    # `cg_tol` is derived by `ADMM` as `min(1e-2, tol * 100)`, keeping the inner solve tighter than
    # the outer stopping tolerance. Pinning any constant would break that coupling and cap the
    # reachable accuracy whenever a caller tightens `tol`.
    #
    # `rho` is left to ADMM's adaptive `SpectralRadiusApproximationPenalty`, which converges far
    # faster than any fixed penalty on the problems this package builds: on a 2x-undersampled
    # L1Wavelet + TV reconstruction the adaptive penalty reaches 0.035 relative error within 100
    # iterations, while a fixed `rho = 1` needs ~2000 iterations to match it. Terms whose ADMM
    # behaviour is sensitive to the penalty should document a tuned `rho` of their own rather than
    # have one imposed on every caller here. A `rho` the caller does give is relative to `‖𝒜‖²`
    # (`_scale_admm_penalty`).
    :cg_maxit ∈ keys(algorithm.kwargs) && return algorithm
    return ProximalAlgorithms.override_parameters(algorithm; cg_maxit = 10)
end

function patch_algorithm_with_default_values(
        algorithm::ProximalAlgorithms.IterativeAlgorithm{ProximalAlgorithms.DouglasRachfordIteration}, Lf::Union{Nothing, Real} = nothing;
        eltype_real::Type{<:Real} = Float64,
    )
    if :gamma ∉ keys(algorithm.kwargs)
        # `Lf = n‖𝒜‖²` for the data term, so the default step is `1/Lf`.
        # When two indicator / constraint terms are present, the problem is scale-free and gamma sets the rate.
        gamma = Lf !== nothing ? eltype_real(1 / max(Lf, eps(eltype_real))) : eltype_real(1)
        return ProximalAlgorithms.override_parameters(algorithm; gamma = gamma)
    else
        g = algorithm.kwargs[:gamma]
        if g isa Real && typeof(g) != eltype_real
            return ProximalAlgorithms.override_parameters(algorithm; gamma = eltype_real(g))
        end
    end
    return algorithm
end

# `VuCondat` and `AFBA` take the data term as their smooth `f`, whose gradient Lipschitz constant
# `beta_f` they require. `ChambollePock` takes it through its prox and needs no `beta_f`.
function patch_algorithm_with_default_values(
        algorithm::ProximalAlgorithms.IterativeAlgorithm{ProximalAlgorithms.AFBAIteration}, Lf::Union{Nothing, Real} = nothing;
        eltype_real::Type{<:Real} = Float64,
    )
    if Lf !== nothing && :beta_f ∉ keys(algorithm.kwargs)
        return ProximalAlgorithms.override_parameters(algorithm; beta_f = eltype_real(Lf))
    end
    return algorithm
end

function patch_algorithm_with_default_values(algorithm::ProximalAlgorithms.IterativeAlgorithm, Lf::Union{Nothing, Real} = nothing; eltype_real::Type{<:Real} = Float64)
    return algorithm
end

function patch_algorithm_with_default_values(algorithm::Tuple, Lf::Union{Nothing, Real} = nothing; eltype_real::Type{<:Real} = Float64)
    return map(a -> patch_algorithm_with_default_values(a, Lf; eltype_real), algorithm)
end

"""
	consumes_lf(algorithm) -> Bool

Whether this algorithm actually reads the `Lf` hint that
[`patch_algorithm_with_default_values`](@ref) is handed — i.e. whether estimating `‖𝒜‖` buys the
solve anything.

It is deliberately a mirror of the dispatch above, and lives beside it so the two cannot drift.
Three of those methods use `Lf`: the forward-backward family takes it as a step size,
Douglas-Rachford derives `gamma = 1/Lf` from it, and `AFBA` (`VuCondat`) takes it as `beta_f`.
Each reads it only when the algorithm does not already carry that parameter (`Lf`, `gamma`,
`beta_f`): a constant the caller supplied wins, and the estimate would be discarded. The `ADMMIteration` method does not, and neither
does the generic fallback — ADMM with a fixed or adaptive penalty and an inner CG `x`-update has
no Lipschitz step at all (`ProximalAlgorithms`' `admm.jl` has no `Lf` field), so the power
iteration that produced the number was pure cost.

Measured, AMD EPYC 7352, 1 thread, `OPENBLAS_NUM_THREADS=1`, 2026-09-21: `estimate_opnorm` is
48.4 ms of a 444 ms ADMM low-rank solve (10.9%) and 50.2 ms of a 165 ms solve on the
128²×8-coil sparsity case. A FISTA row still pays it, and should: there the number is the step
size, and an `Lf` that is too small costs convergence.
"""
consumes_lf(
    algorithm::ProximalAlgorithms.IterativeAlgorithm{
        <:Union{
            ProximalAlgorithms.ForwardBackwardIteration,
            ProximalAlgorithms.FastForwardBackwardIteration,
            ProximalAlgorithms.POGMIteration,
        },
    }
) = :Lf ∉ keys(algorithm.kwargs)
consumes_lf(algorithm::ProximalAlgorithms.IterativeAlgorithm{ProximalAlgorithms.DouglasRachfordIteration}) =
    :gamma ∉ keys(algorithm.kwargs)
consumes_lf(algorithm::ProximalAlgorithms.IterativeAlgorithm{ProximalAlgorithms.AFBAIteration}) =
    :beta_f ∉ keys(algorithm.kwargs)
consumes_lf(algorithms::Tuple) = any(consumes_lf, algorithms)
consumes_lf(::Any) = false

"""
	OPNORM_REL_MARGIN

The relative margin every `AbstractOperators.estimate_opnorm` call of a reconstruction asks for:
for `Lf` (`_operator_norm_for_stepsize`, `_term_gradient_lipschitz`) and for the norms of the
`ChambollePock` preconditioning.

The estimate is asked for from above (`side = :upper`), since no algorithm here backtracks while
`Lf` is supplied and a value below `‖𝒜‖` costs convergence itself. The margin is how far above it
may sit, and its effect depends on what the estimate returns:

- a finite closed-form [`AbstractOperators.opnorm_bound`](@ref) — every Cartesian SENSE operator,
  within 0.06% of `‖𝒜‖` on the 2D, cine and 3D cases — is returned whatever the margin, and the
  margin only sets how many Lanczos steps certify it;
- a non-Cartesian encoding operator gets the Lanczos residual estimate `sqrt(θₖ + ‖rₖ‖)`, stopped
  once `‖rₖ‖/(2θₖ)` is within the margin (see `_encoding_opnorm` for why its spectrum allows it),
  so at most `1 + margin` times the norm. The `Lf` of FISTA and POGM asks it for
  [`LF_REL_MARGIN`](@ref) instead;
- otherwise — the regularization operators — the value is `sqrt(θₖ)` from the number of Lanczos
  steps that makes it fall below the norm with probability 10⁻³, times `1 + margin`. A looser
  margin means fewer steps and a larger `Lf`, which is a smaller step.

Measured as the time to reach 1.05× the NRMSE of a long run, on every benchmark case for the
FISTA, POGM, ADMM and Chambolle-Pock rows (8 threads, 2026-10-05, with the probabilistic bound on
the non-Cartesian encoding operators too), against the per-algorithm
margins this replaced (1% for FISTA, ADMM and the preconditioning, 0.1% for POGM, 10% for the
Cartesian data block):

| margin | effect |
|---|---|
| 0.03 | never slower beyond noise; radial POGM 1265 → 707 ms, multislice POGM 485 → 357 ms, radial FISTA −10-12%, radial cine PDHG −8% |
| 0.1 | FISTA a few percent faster still; radial PDHG needs more iterations, radial POGM never reaches the target |
| 0.3 | slower |

POGM, which once diverged on an `Lf` 1.2% low, restarts adaptively, and both it and FISTA shorten
their step whenever two successive gradients show `Lf` was too small (`lipschitz_safeguard`). The
safeguard runs only where `‖𝒜‖` is the residual estimate: a closed-form bound or the exact norm
cannot come out low, and the safeguard's per-iteration reduction is not free on a GPU.
"""
const OPNORM_REL_MARGIN = 0.03

"""
	LF_REL_MARGIN

The residual-test margin of the non-Cartesian encoding operator's norm when it sets `Lf`
(`_operator_norm_for_stepsize`), in place of [`OPNORM_REL_MARGIN`](@ref). It costs two or three
more Lanczos steps and keeps the FISTA and POGM step within 0.2% of `1/‖𝒜‖²` instead of up to 6%
short of it (the margin bounds `‖𝒜‖`, so `‖𝒜‖²` carries twice it). A Cartesian operator's
closed-form bound is unaffected.
"""
const LF_REL_MARGIN = 1.0e-3

function build_model(
        𝒜::AbstractOperator, y::AbstractArray, regs::Tuple;
        threaded::Bool = true, x₀::Union{Nothing, AbstractArray} = nothing,
        fidelity::DataFidelity = L2Loss(),
    )
    return _build_model(𝒜, y, regs; threaded, x₀, fidelity)
end

# `build_model` plus the block-diagonal preconditioning a `ChambollePock` solve with default step
# sizes writes its data term for (`_ChambollePockPreconditioner`).
function _build_model(
        𝒜::AbstractOperator, y::AbstractArray, regs::Tuple;
        threaded::Bool = true, x₀::Union{Nothing, AbstractArray} = nothing,
        fidelity::DataFidelity = L2Loss(), preconditioner = nothing,
    )
    x₀ = isnothing(x₀) ? 𝒜' * y : copy(x₀)
    regs = bind_dimensions(regs, dims_of(x₀))
    x = Variable(unname(x₀))
    𝒜 = unname(𝒜)
    y = unname(y)
    reg_term_list, auxiliaries = materialize_all(regs, x; threaded)

    terms = if fidelity isa L2Loss
        # A plain least-squares term: it keeps `𝒜` in the expression, and StructuredOptimization
        # decides at parse time whether to differentiate through the fused normal operator `𝒜'𝒜`
        # instead. That decision belongs there and nowhere else, because only the parser sees the
        # operator expanded over the problem's full variable tuple — image alone, or
        # (image, auxiliary...) once a regularization such as total generalized variation adds one.
        #
        # A `ChambollePock` solve with default step sizes takes the same term written for its
        # block-diagonal preconditioning instead (`_ChambollePockPreconditioner`).
        isnothing(preconditioner) ? (@term ls(𝒜 * x - y)) :
            _preconditioned_data_term(𝒜, y, x, reg_term_list, preconditioner)
    elseif fidelity isa HardConsistency
        prox = hard_consistency_prox(𝒜, y, fidelity.maxit, fidelity.tol)
        StructuredOptimization.Term(1, prox, identity_operator(unname(~x)) * x, "HardConsistency(𝒜x=y)")
    elseif fidelity isa NoFidelity
        if isempty(reg_term_list)
            throw(ArgumentError("No terms in optimization problem: NoFidelity specified with no regularizations."))
        end
        nothing
    else
        throw(ArgumentError("Unsupported data fidelity: $fidelity"))
    end

    if terms === nothing
        terms = first(reg_term_list)
        for reg_terms in reg_term_list[2:end]
            terms += reg_terms
        end
    else
        for reg_terms in reg_term_list
            terms += reg_terms
        end
    end
    return terms, x, auxiliaries
end

"""
    build_model(𝒜::AbstractOperator, y::AbstractArray, components::Tuple{Vararg{Component}}; threaded = true, x₀s, fidelity = L2Loss())

Builds a multi-variable StructuredOptimization.jl model for image decomposition: one
`Variable` per component, with data fidelity term (default `‖𝒜*(x₁ + x₂ + …) - y‖²`).

The data term applies `𝒜` to the *sum* of the component variables
(`𝒜 * (x₁ + x₂ + …)`, i.e. `Compose(𝒜, HCAT(Eye, …))`) rather than summing
`𝒜*x₁ + 𝒜*x₂ + …`, so `𝒜` is applied once per iteration instead of once per
component (requires `Compose`'s `getindex`/`permute` to distribute over a
multi-domain inner factor, upstream AbstractOperators fix).

The data term is the same plain least-squares term the single-variable path builds; whether its
gradient goes through the fused normal operator is decided when the problem is parsed, against
the joint domain of every component variable.

# Returns
- `(terms, vars, auxiliaries)`: `terms::StructuredOptimization.TermSet`, `vars::NTuple{n,Variable}` in
  component order, and the tuple of auxiliary variables the regularizations introduced (see
  [`materialize_with_auxiliaries`](@ref)) — usually empty.
"""
function build_model(
        𝒜::AbstractOperator, y::AbstractArray, components::Tuple{Component, Vararg{Component}};
        threaded::Bool = true, x₀s,
        fidelity::DataFidelity = L2Loss(),
    )
    check_components(components)
    components = bind_dimensions(components, dims_of(first(x₀s)))
    𝒜 = unname(𝒜)
    y = unname(y)
    # `Variable` stores the array by reference and `solve` writes the solution back through it, so
    # the caller's `x₀` must be copied here -- exactly as the single-variable path above does. In
    # the task-splitting path `x₀s` are `@view`s into the caller's full array, which would otherwise
    # be written through as well.
    vars = Tuple(Variable(copy(unname(x₀))) for x₀ in x₀s)
    ex = 𝒜 * reduce(+, vars)

    terms = if fidelity isa L2Loss
        StructuredOptimization.ls(ex - y)
    elseif fidelity isa HardConsistency
        prox = hard_consistency_prox(𝒜, y, fidelity.maxit, fidelity.tol)
        StructuredOptimization.Term(1, prox, reduce(+, vars), "HardConsistency(𝒜(x₁+…)=y)")
    elseif fidelity isa NoFidelity
        nothing
    else
        throw(ArgumentError("Unsupported data fidelity: $fidelity"))
    end

    auxiliaries = ()
    first_term = terms === nothing
    for (component, x) in zip(components, vars)
        component_terms, component_auxiliaries = materialize_with_auxiliaries(component, x; threaded)
        if first_term
            terms = component_terms
            first_term = false
        else
            terms += component_terms
        end
        auxiliaries = (auxiliaries..., component_auxiliaries...)
    end
    if terms === nothing
        throw(ArgumentError("No terms in optimization problem: NoFidelity specified with no regularizations."))
    end
    return terms, vars, auxiliaries
end
