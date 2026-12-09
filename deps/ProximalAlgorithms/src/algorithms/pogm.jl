# Kim, Fessler, "Adaptive Restart of the Optimized Gradient Method for
# Convex Optimization", J. Optim. Theory Appl. (2018) (POGM, with the
# gradient-based adaptive restart of that paper's Section 5).

"""
    POGMIteration(; <keyword-arguments>)

Iterator implementing the proximal optimized gradient method (POGM) [1].

This iterator solves convex optimization problems of the form

    minimize f(x) + g(x),

where `f` is smooth. Currently only supports the `mf == 0`, fixed-stepsize case.

Unlike a proximal-gradient method, POGM's worst-case rate is *tight*: the
momentum it carries is the largest a first-order method can carry, so a
stepsize even slightly above `1/Lf` can make it diverge rather than merely
converge more slowly. Since an `Lf` obtained from a power iteration is an
under-estimate (the power method converges from below), `adaptive_restart`
is on by default. It resets the extrapolation parameter to 1 on either of two
gradient conditions: when a subgradient of `f + g` at the new iterate points
along the step just taken, so the objective rose to first order [2], and when
the generalized gradient of [1] at the new iterate does, so the momentum is
fighting descent. Both are needed: with a `Zero` `g` the prox is the identity,
so the generalized gradient is identically zero and only the first test can
fire. Neither reads a value of `f`, which a normal-operator formulation of a
least-squares term computes with cancellation that leaves only rounding near
the solution. Together they accelerate the typical case and keep a slightly
optimistic `Lf` from diverging.

See also: [`POGM`](@ref).

# Arguments
- `x0`: initial point.
- `f=Zero()`: smooth objective term.
- `g=Zero()`: proximable objective term.
- `Lf=nothing`: Lipschitz constant of the gradient of `f`.
- `gamma=nothing`: stepsize to use, defaults to `1/Lf` if not set (but `Lf` is).
- `adaptive_restart=true`: reset the extrapolation whenever the objective rises to first order along the last step or the momentum stops pointing downhill, and, when neither `lipschitz_safeguard` nor `adaptive` measures the stepsize, back `gamma` off when it rises on consecutive iterations.
- `adaptive=(gamma === nothing)`: backtrack the stepsize against a descent condition every iteration, at the cost of one extra evaluation of `f`. On by default exactly when no stepsize was supplied, since the fallback `gamma` is then derived from a *lower* bound on the smoothness constant and is unsafe for POGM.
- `reduce_gamma=0.5`: factor the stepsize is multiplied by when that backoff fires.
- `minimum_gamma=1e-7`: floor for the stepsize backoff.
- `lipschitz_safeguard=true`: with a fixed stepsize, shorten it and restart whenever two successive gradients show `Lf` was too small: the secant quotient `‖∇f(x) - ∇f(x')‖ / ‖x - x'‖` of the points the iteration evaluates `∇f` at bounds the Lipschitz constant from below, and a quotient above `1/gamma` beyond rounding sets `gamma = 1/(1.01 q)`. Free of extra evaluations of `f`; see [`FastForwardBackwardIteration`](@ref).

# References
1. Kim, Fessler, "Adaptive Restart of the Optimized Gradient Method for Convex Optimization", Journal of Optimization Theory and Applications (2018).
2. O'Donoghue, Candès, "Adaptive Restart for Accelerated Gradient Schemes", Foundations of Computational Mathematics (2015).
"""
Base.@kwdef struct POGMIteration{Tx,Tf,Tg,TLf,Tgamma}
    f::Tf = Zero()
    g::Tg = Zero()
    x0::Tx
    Lf::TLf = nothing
    gamma::Tgamma = Lf === nothing ? nothing : (1 / Lf)
    adaptive_restart::Bool = true
    adaptive::Bool = gamma === nothing
    reduce_gamma::Float64 = 0.5
    minimum_gamma::Float64 = 1.0e-7
    lipschitz_safeguard::Bool = true
end

_uses_safeguard(iter::POGMIteration) = iter.lipschitz_safeguard && !iter.adaptive

Base.IteratorSize(::Type{<:POGMIteration}) = Base.IsInfinite()

Base.@kwdef mutable struct POGMState{R,Tx}
    x::Tx             # iterate
    f_x::R            # value f at x
    grad_f_x::Tx      # gradient of f at x
    gamma::R          # stepsize parameter of forward and backward steps
    y::Tx             # forward point
    z::Tx             # forward-backward point
    g_z::R            # value of g at z
    res::Tx           # fixed-point residual at iterate (= z - x)
    theta::R = one(gamma)  # extrapolation "theta" parameter
    y_prev::Tx = copy(y)   # forward point at the previous iteration
    w_prev::Tx = copy(x)   # pre-prox composite point at the previous iteration
    zeta_prev::R = gamma   # prox stepsize at the previous iteration
    bad_streak::Int = 0    # consecutive objective-restart triggers, for the stepsize backoff
    x_prev::Union{Nothing,Tx} = nothing       # previous gradient point, for the safeguard
    grad_f_prev::Union{Nothing,Tx} = nothing  # gradient there
end

function Base.iterate(iter::POGMIteration)
    x = copy(iter.x0)
    f_x, grad_f_x = value_and_gradient(iter.f, x)
    # `f` and `g` may evaluate in a wider type than the iterate (a Float64 weight on Float32 data); the state holds
    # their values, like the stepsize, in the iterate's real type.
    R = real(eltype(x))
    gamma = R(iter.gamma === nothing ? 1 / lower_bound_smoothness_constant(iter.f, I, x, grad_f_x) : iter.gamma)
    y = x - gamma .* grad_f_x
    # With no `Lf` to go on, `gamma` above comes from a *lower* bound on the smoothness constant,
    # i.e. it is an *upper* bound on the stepsize — the one direction POGM cannot survive. Back it
    # off to one that satisfies the descent condition before the momentum ever gets going.
    if iter.adaptive
        gamma, y, f_x = _pogm_backtrack(iter, x, f_x, grad_f_x, gamma, y)
    end

    # First POGM update: theta_0 = 1, so beta = 0 and only the "eta" (OGM)
    # momentum term is active; see [1] in the docstring above.
    theta = R(1)
    theta_new = (1 + sqrt(1 + 4 * theta^2)) / 2
    eta = theta / theta_new
    w = y .+ eta .* (y .- x)
    zeta = gamma * (1 + eta)
    z, g_z = prox(iter.g, w, zeta)

    state = POGMState(
        x = x,
        f_x = R(f_x),
        grad_f_x = grad_f_x,
        gamma = gamma,
        y = y,
        z = z,
        g_z = R(g_z),
        res = x - z,
        theta = theta_new,
        y_prev = copy(y),
        w_prev = w,
        zeta_prev = zeta,
        x_prev = _uses_safeguard(iter) ? copy(x) : nothing,
        grad_f_prev = _uses_safeguard(iter) ? copy(grad_f_x) : nothing,
    )
    return state, state
end

function Base.iterate(iter::POGMIteration, state::POGMState{R,Tx}) where {R,Tx}
    # Carry the previous prox output forward as the point where the
    # gradient is evaluated: POGM has no separate momentum-on-x step,
    # the momentum is folded directly into the pre-prox point below.
    state.f_x = value_and_gradient!(state.grad_f_x, iter.f, state.z)
    # Restart test on the step just taken, from `state.x` (the previous gradient point) to
    # `state.z`, read before `state.x` moves; see the restart below.
    rose = iter.adaptive_restart && _pogm_rose(state.grad_f_x, state.w_prev, state.z, state.x, state.zeta_prev)
    state.x .= state.z
    if _uses_safeguard(iter)
        gamma = lipschitz_safeguard(state.gamma, state.x, state.x_prev, state.grad_f_x, state.grad_f_prev)
        # The momentum was built with the stepsize just found too long; drop it with the stepsize.
        if gamma < state.gamma
            state.gamma = gamma
            state.theta = one(R)
        end
        state.x_prev .= state.x
        state.grad_f_prev .= state.grad_f_x
    end
    state.y .= state.x .- state.gamma .* state.grad_f_x
    if iter.adaptive
        state.gamma, state.y, state.f_x =
            _pogm_backtrack(iter, state.x, state.f_x, state.grad_f_x, state.gamma, state.y)
    end

    # Gradient restart on the objective ([2]): `∇f(x) + (w_prev - x)/zeta_prev` is a subgradient of
    # f + g at the new iterate `x` (the prox that produced `x` from `w_prev` certifies the g part),
    # and a positive inner product with the step just taken means f + g rose to first order along
    # it. The extrapolation has overshot, and the momentum is dropped *before* this step rather
    # than after it. This is the condition that matters when g is `Zero`: the prox is then the
    # identity, so the generalized-gradient test below can never fire, while a stepsize slightly
    # above 1/Lf still diverges. It reads gradients only: a value of f recovered from a normal
    # operator loses its precision near the solution, and a test on it fires on rounding.
    if rose
        state.theta = one(R)
        state.bad_streak += 1
        # A single rise is ordinary non-monotonicity and the restart alone handles it. Rises on
        # *consecutive* iterations suggest the stepsize itself is too long — `Lf` was an
        # under-estimate — which no amount of restarting fixes, so back `gamma` off. A first-order
        # test is weaker evidence than a measured rise of f + g: it can fire twice in a row at a
        # stepsize the secant safeguard has just shortened to a valid one, and halving it again
        # only slows the run. So the backoff runs only when nothing else measures the stepsize,
        # i.e. without the secant safeguard and without backtracking.
        if state.bad_streak >= 2 && state.gamma > iter.minimum_gamma && !_uses_safeguard(iter) && !iter.adaptive
            state.gamma = max(state.gamma * iter.reduce_gamma, iter.minimum_gamma)
            state.y .= state.x .- state.gamma .* state.grad_f_x
            state.bad_streak = 0
        end
    elseif iter.adaptive_restart
        state.bad_streak = 0
    end

    theta_new = (1 + sqrt(1 + 4 * state.theta^2)) / 2
    beta = (state.theta - 1) / theta_new
    eta = state.theta / theta_new

    # Pre-prox composite point; safe to update w_prev in place since the
    # update is elementwise (see [1] in the docstring above).
    coef = beta * state.gamma / state.zeta_prev
    state.w_prev .=
        state.y .+ beta .* (state.y .- state.y_prev) .+ eta .* (state.y .- state.x) .-
        coef .* (state.x .- state.w_prev)
    zeta = state.gamma * (1 + beta + eta)

    state.y_prev .= state.y
    state.g_z = prox!(state.z, iter.g, state.w_prev, zeta)
    state.res .= state.x .- state.z
    state.zeta_prev = zeta
    # Gradient-based adaptive restart ([1], Section 5): `(w - z)/zeta` is the generalized
    # gradient at the new iterate, and `z - x` is the step just taken. A positive inner product
    # means the extrapolation is pushing against descent, and the extrapolation parameter is
    # reset to 1 — which zeroes `beta` on the next iteration, so both memory terms drop out.
    state.theta =
        (iter.adaptive_restart && _pogm_restart(state.w_prev, state.z, state.x)) ? one(R) :
        theta_new

    return state, state
end

# Halve `gamma` until the plain gradient step `y = x - gamma * grad` satisfies the descent
# condition `f(y) <= f(x) - (gamma/2) * ‖grad‖²`, which is what `gamma <= 1/L` guarantees locally.
# The check is on the gradient step alone, so it is independent of the momentum POGM adds after
# it, and it costs one extra evaluation of `f` per backtracking trial. Only reached when no `Lf`
# was supplied; with one, `gamma = 1/Lf` and nothing here runs.
function _pogm_backtrack(iter, x, f_x, grad_f_x, gamma, y)
    sq_grad = real(dot(grad_f_x, grad_f_x))
    f_y = iter.f(y)
    tol = 10 * eps(typeof(gamma)) * (1 + abs(f_x))
    while !(f_y <= f_x - (gamma / 2) * sq_grad + tol) && gamma > iter.minimum_gamma
        gamma = max(gamma * oftype(gamma, iter.reduce_gamma), oftype(gamma, iter.minimum_gamma))
        y = x .- gamma .* grad_f_x
        f_y = iter.f(y)
    end
    return gamma, y, f_x
end

# Whether `real(dot(zeta * g + (w - z), z - x))` is positive beyond the rounding of its terms. Each
# term carries an error of a few ulps of `(zeta|g| + |w| + |z|) |z - x|`, so near the solution,
# where the inner product itself is of that size, its sign is noise: without the margin the test
# fires at random there, and two random firings in a row back a valid stepsize off. `w - z` is
# taken elementwise, so it is exactly zero where the prox is the identity, whatever the size of
# `w`. `!(s <= margin)` rather than `s > margin`, so a `NaN` counts as a rise.
function _pogm_rose(g, w, z, x, zeta)
    s, m = _pogm_descent_sums(g, w, z, x, zeta)
    return !(s <= 10 * eps(typeof(s)) * m)
end

function _pogm_descent_sums(g::Array, w::Array, z::Array, x::Array, zeta)
    s = m = zero(real(eltype(z)))
    @inbounds @simd for i in eachindex(g, w, z, x)
        s += _pogm_descent_term(g[i], w[i], z[i], x[i], zeta)
        m += _pogm_descent_scale(g[i], w[i], z[i], x[i], zeta)
    end
    return s, m
end

function _pogm_descent_sums(g, w, z, x, zeta)
    term = Broadcast.instantiate(Broadcast.broadcasted(_pogm_descent_term, g, w, z, x, zeta))
    scale = Broadcast.instantiate(Broadcast.broadcasted(_pogm_descent_scale, g, w, z, x, zeta))
    return sum(term), sum(scale)
end

_pogm_descent_term(g, w, z, x, zeta) = real(conj(zeta * g + (w - z)) * (z - x))
_pogm_descent_scale(g, w, z, x, zeta) = (zeta * abs(g) + abs(w) + abs(z)) * abs(z - x)

# `real(dot(w - z, z - x)) > 0`, without materializing either difference.
_pogm_restart(w, z, x) = _pogm_restart_sum(w, z, x) > 0

function _pogm_restart_sum(w::Array, z::Array, x::Array)
    acc = zero(real(eltype(z)))
    @inbounds @simd for i in eachindex(z)
        acc += real(conj(w[i] - z[i]) * (z[i] - x[i]))
    end
    return acc
end

# Any other storage reduces a lazy broadcast instead of indexing scalars, which a device array
# does not allow. A partitioned array (RecursiveArrayTools' `ArrayPartition`) is summed part by part
# in the package extension instead, since a broadcast over the partition indexes its parts' elements.
function _pogm_restart_sum(w, z, x)
    terms = Broadcast.instantiate(Broadcast.broadcasted(_pogm_restart_term, w, z, x))
    return sum(terms)
end

_pogm_restart_term(w, z, x) = real(conj(w - z) * (z - x))

default_stopping_criterion(tol, ::POGMIteration, state::POGMState) =
    norm(state.res, Inf) / state.gamma <= tol
default_solution(::POGMIteration, state::POGMState) = state.z
default_iteration_summary(it, ::POGMIteration, state::POGMState) =
    ("" => it, "f(x)" => state.f_x, "g(z)" => state.g_z, "‖x - z‖/γ" => norm(state.res, Inf) / state.gamma)

"""
    POGM(; <keyword-arguments>)

Constructs the proximal optimized gradient method (POGM) [1].

This algorithm solves convex optimization problems of the form

    minimize f(x) + g(x),

where `f` is smooth. It has a worst-case rate a factor of 2 better than
FISTA's; see [`FastForwardBackward`](@ref) for the FISTA-type accelerated
forward-backward splitting algorithm, of which this is a momentum-update
variant. The gradient-based adaptive restart of [1, 2] is on by default; see
[`POGMIteration`](@ref) for why.

The returned object has type `IterativeAlgorithm{POGMIteration}`,
and can be called with the problem's arguments to trigger its solution.

See also: [`POGMIteration`](@ref), [`FastForwardBackward`](@ref), [`IterativeAlgorithm`](@ref).

# Arguments
- `maxit::Int=10_000`: maximum number of iteration
- `tol::1e-8`: tolerance for the default stopping criterion
- `stop::Function`: termination condition, `stop(::T, state)` should return `true` when to stop the iteration
- `solution::Function`: solution mapping, `solution(::T, state)` should return the identified solution
- `verbose::Bool=false`: whether the algorithm state should be displayed
- `freq::Int=100`: every how many iterations to display the algorithm state
- `display::Function`: display function, `display(::Int, ::T, state)` should display a summary of the iteration state
- `kwargs...`: additional keyword arguments to pass on to the `POGMIteration` constructor upon call

# References
1. Kim, Fessler, "Adaptive Restart of the Optimized Gradient Method for Convex Optimization", Journal of Optimization Theory and Applications (2018).
2. O'Donoghue, Candès, "Adaptive Restart for Accelerated Gradient Schemes", Foundations of Computational Mathematics (2015).
"""
POGM(;
    maxit = nothing,
    tol = nothing,
    stop = nothing,
    solution = default_solution,
    verbose = false,
    freq = 100,
    summary = default_iteration_summary,
    display = default_display,
    kwargs...,
) = IterativeAlgorithm(
    POGMIteration;
    termination_parameters(maxit, tol, stop; default_maxit = 10_000, default_tol = 1e-8)...,
    solution,
    verbose,
    freq,
    summary,
    display,
    kwargs...,
)

get_assumptions(::Type{<:POGMIteration}) = AssumptionGroup(
    SimpleTerm(:f => (is_smooth, is_convex)),
    SimpleTerm(:g => (is_proximable, is_convex,))
)
