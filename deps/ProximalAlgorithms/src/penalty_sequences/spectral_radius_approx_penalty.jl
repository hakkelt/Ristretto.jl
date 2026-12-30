"""
    SpectralRadiusApproximationPenalty{R,T,Tmin,Tmax,Teta}

Adaptive penalty parameter strategy based on spectral radius approximation. Every `adp_freq` iterations
the penalty is moved towards the estimate
    ρ̂ = ‖yᵢ - yᵢ₋₁‖ / ‖zᵢ - zᵢ₋₁‖
of McCann and Wohlberg, taken over a single iteration, by the damped update
    ρ ← ρ^(1 - ωₙ) ρ̂^ωₙ,  ωₙ = 2^(-n / eta)
after `n` iterations. The estimate keeps fluctuating near the solution, and following it without
damping can keep the iterates from converging. With `ρ` bounded and `ωₙ` summable the changes of
`ρ` are summable, which is the condition under which non-stationary ADMM converges (Lorenz and
Tran-Dinh, Theorem 3.1). `eta = Inf` gives the undamped published rule.

# Arguments
- `rho::R`: Initial penalty parameters (one per regularizer block)
- `tau::T=10`: Factor `ρ` is multiplied or divided by when only one of the two changes is zero
- `rho_min::Tmin=1e-6`: Lower bound the estimate is clamped to
- `rho_max::Tmax=1e6`: Upper bound the estimate is clamped to -- without it, a block whose
  `z` reaches a fixed point (a satisfied indicator/constraint term is the common case: its prox
  is idempotent once feasible, so `Δz_norm ≈ 0` every iteration after that) compounds `ρ *= τ`
  without limit and overflows within a few dozen iterations
- `eta::Teta=20`: Number of iterations in which the weight `ωₙ` of the estimate halves
- `adp_freq::Int=5`: Frequency of adaptation (every adp_freq iterations)
- `adp_start_iter::Int=max(3, adp_freq + 1)`: Iteration to start adaptation
- `adp_end_iter::Int=typemax(Int)`: Iteration to end adaptation
- `current_iter::Int=0`: Current iteration counter

# References
1. Mccann, M. T., & Wohlberg, B. (2024). Robust and Simple ADMM Penalty Parameter Selection.
   IEEE Open Journal of Signal Processing, 5, 402–420.
   https://doi.org/10.1109/OJSP.2023.3349115
2. Lozenski, L., McCann, M. T., & Wohlberg, B. (2025). An Adaptive Multiparameter
   Penalty Selection Method for Multiconstraint and Multiblock ADMM (No. arXiv:2502.21202).
   arXiv. https://doi.org/10.48550/arXiv.2502.21202
3. Lorenz, D. A., & Tran-Dinh, Q. (2019). Non-stationary Douglas–Rachford and
   alternating direction method of multipliers: Adaptive step-sizes and convergence.
   Computational Optimization and Applications, 74(1), 67–92. https://doi.org/10.1007/s10589-019-00106-9
"""
@kwdef mutable struct SpectralRadiusApproximationPenalty{R,T,Tmin,Tmax,Teta} <: PenaltySequence
    rho::R = nothing
    tau::T = nothing
    rho_min::Tmin = nothing
    rho_max::Tmax = nothing
    eta::Teta = nothing
    adp_freq::Int = 5
    adp_start_iter::Int = max(3, adp_freq + 1)
    adp_end_iter::Int = typemax(Int)
    current_iter::Int = 0
    function SpectralRadiusApproximationPenalty{R,T,Tmin,Tmax,Teta}(
        rho::R,
        tau::T,
        rho_min::Tmin,
        rho_max::Tmax,
        eta::Teta,
        adp_freq::Int,
        adp_start_iter::Int,
        adp_end_iter::Int,
        current_iter::Int
    ) where {R,T,Tmin,Tmax,Teta}
        @assert adp_start_iter >= 2
        adp_start_iter <= adp_end_iter || throw(
            ArgumentError(
                "adp_end_iter = $adp_end_iter is before the first adaptation at adp_start_iter = $adp_start_iter; " *
                "lower adp_start_iter or adp_freq, or use FixedPenalty for a constant penalty",
            ),
        )
        @assert adp_freq > 0
        @assert current_iter >= 0
        new{R,T,Tmin,Tmax,Teta}(
            isnothing(rho) ? nothing : copy(rho),
            isnothing(tau) ? nothing : copy(tau),
            isnothing(rho_min) ? nothing : copy(rho_min),
            isnothing(rho_max) ? nothing : copy(rho_max),
            isnothing(eta) ? nothing : copy(eta),
            adp_freq,
            adp_start_iter,
            adp_end_iter,
            current_iter
        )
    end
end

# Constructors
function SpectralRadiusApproximationPenalty(
    rho::R, tau::T, rho_min::Tmin, rho_max::Tmax, eta::Teta, args...
) where {R,T,Tmin,Tmax,Teta}
    SpectralRadiusApproximationPenalty{R,T,Tmin,Tmax,Teta}(rho, tau, rho_min, rho_max, eta, args...)
end
function SpectralRadiusApproximationPenalty(rho::Union{AbstractVector,Number}; kwargs...)
    SpectralRadiusApproximationPenalty(; rho=rho, kwargs...)
end

function reinstantiate_penalty_sequence(
    seq::SpectralRadiusApproximationPenalty, ::Type{R}, rho
) where {R}
    final_rho = ensure_correct_value(seq.rho, R, rho)
    n_blocks = length(final_rho)
    default_tau = fill(R(10.0), n_blocks)
    tau_vec = ensure_correct_value(default_tau, R, seq.tau)
    default_rho_min = fill(R(1e-6), n_blocks)
    rho_min_vec = ensure_correct_value(default_rho_min, R, seq.rho_min)
    default_rho_max = fill(R(1e6), n_blocks)
    rho_max_vec = ensure_correct_value(default_rho_max, R, seq.rho_max)
    default_eta = fill(R(20.0), n_blocks)
    eta_vec = ensure_correct_value(default_eta, R, seq.eta)
    T = typeof(final_rho)
    SpectralRadiusApproximationPenalty{T,T,T,T,T}(;
        rho=final_rho,
        tau=tau_vec,
        rho_min=rho_min_vec,
        rho_max=rho_max_vec,
        eta=eta_vec,
        adp_freq=seq.adp_freq,
        adp_start_iter=seq.adp_start_iter,
        adp_end_iter=seq.adp_end_iter,
        current_iter=0
    )
end

function get_next_rho!(
    seq::SpectralRadiusApproximationPenalty, iter::ADMMIteration, state::ADMMState
)
    seq.current_iter += 1
    check_iter(seq) || return seq.rho, false

    changed = false
    n = seq.current_iter - 1 # completed iterations
    for i in eachindex(iter.g)
        ρ, τ, η = seq.rho[i], seq.tau[i], seq.eta[i]

        # Changes over the last iteration alone, whatever `adp_freq` is: only then does their
        # ratio approximate the dominant eigenvector's. The dual update is
        # yᵢ - yᵢ₋₁ = ρ(Bx - z), so its norm is that of the primal residual times ρ.
        Δy_norm = ρ * state.rᵏ_norm[i]
        Δz = state.Bx[i] # scratch space between iterations
        Δz .= state.z[i] .- state.z_old[i]
        Δz_norm = norm(Δz)

        estimate = if iszero(Δy_norm) && iszero(Δz_norm)
            ρ
        elseif iszero(Δy_norm)
            ρ / τ
        elseif iszero(Δz_norm)
            ρ * τ
        else
            Δy_norm / Δz_norm
        end
        estimate = clamp(estimate, seq.rho_min[i], seq.rho_max[i])

        # The weights are summable, and so are the changes of log(ρ) with a bounded estimate.
        ω = exp2(-n / η)
        changed |= update_rho!(seq, state, i, ρ^(1 - ω) * estimate^ω)
    end
    return seq.rho, changed
end
