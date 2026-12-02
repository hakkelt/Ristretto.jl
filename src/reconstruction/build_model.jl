"""
    build_model(𝒜::AbstractOperator, y::AbstractArray, reg::Regularization; threaded = true, x₀ = nothing, fidelity = L2Loss())
    build_model(𝒜::AbstractOperator, y::AbstractArray, regs::Tuple; threaded = true, x₀ = nothing, fidelity = L2Loss())

Build a StructuredOptimization.jl model from the encoding operator `𝒜`, the measured data `y` and
one or more regularizations: the data term (½‖𝒜x − y‖² for `L2Loss`) followed by the
regularization terms.

# Arguments
- `reg` or `regs`: the regularization terms; `()` for none.
- `threaded`: whether the regularization operators may thread.
- `x₀`: the initial value of the image variable, copied; `nothing` (default) uses `𝒜' * y`.
- `fidelity`: the data term, [`L2Loss`](@ref), [`HardConsistency`](@ref) or [`NoFidelity`](@ref).
  `NoFidelity()` with no regularization throws an `ArgumentError`.

# Returns
`(terms, x, auxiliaries)`:
- `terms`: the terms of the problem, the data term first;
- `x`: the image `Variable`; read the solution from `~x` after the solve;
- `auxiliaries`: the extra variables the regularizations introduced (see
  [`materialize_with_auxiliaries`](@ref)), usually empty.

# Examples
```julia
using Ristretto
using Ristretto.AbstractOperators: Eye
using Ristretto.StructuredOptimization: solve

x = rand(8, 8)
𝒜 = Eye(x)
y = 𝒜 * x .+ 0.01 .* rand(8, 8)
terms, x̂, _ = build_model(𝒜, y, L1Image(0.2); threaded = false)
solve(terms, FISTA(maxit = 50))
~x̂   # the solution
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
    patch_algorithm_with_default_values(algorithm, Lf = nothing; eltype_real = Float64)

Fill in the algorithm parameters that depend on the model just built: `Lf` for the
forward-backward family, `gamma = 1/Lf` for Douglas–Rachford, `beta_f = Lf` for `AFBA`
(`VuCondat`), and `cg_maxit = 10` for ADMM. `Lf` is the Lipschitz constant of the data term's
gradient, or `nothing` when the algorithm reads none ([`consumes_lf`](@ref)). A parameter the
algorithm already carries is never overridden. A tuple is patched member by member.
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

Return whether `algorithm` reads the `Lf` that [`patch_algorithm_with_default_values`](@ref)
passes it, that is, whether estimating `‖𝒜‖` serves the solve: the forward-backward family takes
it as its step constant, Douglas–Rachford derives `gamma` from it and `AFBA` (`VuCondat`) takes it
as `beta_f`, each only when it does not already carry that parameter. ADMM and every other
algorithm do not; a tuple does when any member does. Keep it in step with the methods of
`patch_algorithm_with_default_values`.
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

The relative margin of every `AbstractOperators.estimate_opnorm` call of a reconstruction: for
`Lf` (`_operator_norm_for_stepsize`, `_term_gradient_lipschitz`) and for the norms of the
`ChambollePock` preconditioning. The estimate is asked for from above (`side = :upper`), and the
margin bounds how far above `‖𝒜‖` it may lie:

- a finite closed-form `AbstractOperators.opnorm_bound` (every Cartesian SENSE operator) is
  returned whatever the margin, which only sets how many Lanczos steps certify it;
- a non-Cartesian encoding operator gets the Lanczos residual estimate `sqrt(θₖ + ‖rₖ‖)`, at most
  `1 + margin` times the norm; the `Lf` of FISTA and POGM uses [`LF_REL_MARGIN`](@ref) instead;
- any other operator gets `sqrt(θₖ)` from enough Lanczos steps that it falls below the norm with
  probability 10⁻³, times `1 + margin`.

A larger margin takes fewer Lanczos steps but gives a larger `Lf`, so a shorter step; it must stay
well below 0.1, where the radial POGM and PDHG solves stop reaching their target accuracy. Where
`‖𝒜‖` is the residual estimate, FISTA and POGM shorten their step when two successive gradients
show `Lf` was too small (`lipschitz_safeguard`).
"""
const OPNORM_REL_MARGIN = 0.03

"""
    LF_REL_MARGIN

The residual-test margin of the non-Cartesian encoding operator's norm when it sets `Lf`
(`_operator_norm_for_stepsize`), in place of [`OPNORM_REL_MARGIN`](@ref). The margin bounds
`‖𝒜‖`, so `‖𝒜‖²` carries twice it: this keeps the FISTA and POGM step within 0.2% of `1/‖𝒜‖²`, at
the cost of a few more Lanczos steps. A Cartesian operator's closed-form bound is unaffected.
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

Build a multi-variable StructuredOptimization.jl model for an image decomposition: one `Variable`
per [`Component`](@ref), initialized with a copy of the matching array of `x₀s`, the data term
½‖𝒜(x₁ + x₂ + …) − y‖² (for `L2Loss`), and each component's regularization terms.

Throws an `ArgumentError` for fewer than two components, repeated names, or `NoFidelity()` with no
regularization.

# Returns
`(terms, vars, auxiliaries)`: the terms, the component variables in component order, and the extra
variables the regularizations introduced (see [`materialize_with_auxiliaries`](@ref)), usually
empty.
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
