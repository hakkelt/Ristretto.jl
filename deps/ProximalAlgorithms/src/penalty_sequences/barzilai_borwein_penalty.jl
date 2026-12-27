"""
	BarzilaiBorweinStorage(ρ, state::ADMMState)

Quantities at the last curvature estimate, one array per block, and scratch space for the
differences.

# Fields
- `y`: dual variables `yᵢ = ρᵢuᵢ`
- `ŷ`: intermediate dual variables `ŷᵢ = yᵢᵏ + ρᵢ(Bᵢxᵏ⁺¹ - zᵢᵏ)`
- `Bx`: `Bᵢx`
- `z`: auxiliary variables
- `Δprimal`, `Δdual`: scratch space
"""
struct BarzilaiBorweinStorage{V}
	y::V
	ŷ::V
	Bx::V
	z::V
	Δprimal::V
	Δdual::V
end

function BarzilaiBorweinStorage(ρ, state::ADMMState)
	storage = BarzilaiBorweinStorage(ntuple(_ -> similar.(state.z), 6)...)
	for i in eachindex(ρ)
		store_block!(storage, i, ρ[i], state)
	end
	return storage
end

# After an iteration, `rᵏ = Bx - z` and `u = u_old + rᵏ`, so `Bx = rᵏ + z` and
# `ŷ = ρ(u_old + Bx - z_old) = ρ(u + z - z_old)`.
function store_block!(st::BarzilaiBorweinStorage, i, ρ, state::ADMMState)
	st.y[i] .= ρ .* state.u[i]
	st.ŷ[i] .= ρ .* (state.u[i] .+ state.z[i] .- state.z_old[i])
	st.Bx[i] .= state.rᵏ[i] .+ state.z[i]
	st.z[i] .= state.z[i]
	return st
end

"""
	BarzilaiBorweinSpectralPenalty{R,T}

Adaptive ADMM with spectral penalty parameter selection, following the algorithm from
Xu, Figueiredo, and Goldstein (2017). This method uses quasi-Newton estimates to 
adaptively update penalty parameters based on curvature information from the
augmented Lagrangian. This method was inspired by Barzilai-Borwein step size selection
for gradient descent, but adapted for the ADMM framework.

# Arguments
- `rho::R`: Initial penalty parameters (one per regularizer block)
- `eps_cor::T=0.2`: Correlation threshold to determine if curvature can be estimated
- `adp_freq::Int=2`: Frequency of adaptation (every adp_freq iterations)
- `adp_start_iter::Int=2`: Iteration to start adaptation
- `adp_end_iter::Int=typemax(Int)`: Iteration to end adaptation
- `current_iter::Int=0`: Current iteration counter

# References
1. Xu, Z., Figueiredo, M. A., & Goldstein, T. (2017). "Adaptive ADMM with spectral 
   penalty parameter selection." AISTATS.
2. Z. Xu. (2019.) "Alternating optimization: Constrained problems, adversarial networks,
   and robust models." Ph.D. dissertation, University of Maryland, College Park.
3. Lozenski, L., McCann, M. T., & Wohlberg, B. (2025). "An Adaptive Multiparameter
   Penalty Selection Method for Multiconstraint and Multiblock ADMM (No. arXiv:2502.21202).
   arXiv. https://doi.org/10.48550/arXiv.2502.21202
"""
@kwdef mutable struct BarzilaiBorweinSpectralPenalty{R,T} <: PenaltySequence
	rho::R = nothing
	eps_cor::T = 0.2
	adp_freq::Int = 2
	adp_start_iter::Int = 2
	adp_end_iter::Int = typemax(Int)
	current_iter::Int = 0
	storage::Union{Nothing,BarzilaiBorweinStorage} = nothing
	function BarzilaiBorweinSpectralPenalty{R,T}(
		rho::R,
		eps_cor::T,
		adp_freq::Int,
		adp_start_iter::Int,
		adp_end_iter::Int,
		current_iter::Int,
		storage::Union{Nothing,BarzilaiBorweinStorage},
	) where {R,T}
		@assert adp_start_iter >= 2
		@assert adp_start_iter <= adp_end_iter
		@assert adp_freq > 0
		@assert current_iter >= 0
		new{R,T}(
			isnothing(rho) ? nothing : copy(rho),
			eps_cor,
			adp_freq,
			adp_start_iter,
			adp_end_iter,
			current_iter,
			storage,
		)
	end
end

# Constructors
function BarzilaiBorweinSpectralPenalty(rho::R, eps_cor::T, args...) where {R,T}
	BarzilaiBorweinSpectralPenalty{R,T}(rho, eps_cor, args...)
end
function BarzilaiBorweinSpectralPenalty(rho::Union{AbstractVector,Number}; kwargs...)
	BarzilaiBorweinSpectralPenalty(; rho=rho, kwargs...)
end

function reinstantiate_penalty_sequence(
	seq::BarzilaiBorweinSpectralPenalty, ::Type{R}, rho
) where {R}
	final_rho = ensure_correct_value(seq.rho, R, rho)
	BarzilaiBorweinSpectralPenalty{typeof(final_rho),R}(;
		rho=final_rho,
		eps_cor=R(seq.eps_cor),
		adp_freq=seq.adp_freq,
		adp_start_iter=seq.adp_start_iter,
		adp_end_iter=seq.adp_end_iter,
		current_iter=0,
		storage=nothing,
	)
end

function get_next_rho!(
	seq::BarzilaiBorweinSpectralPenalty, iter::ADMMIteration, state::ADMMState
)
	seq.current_iter += 1

	# The differences need an earlier iterate, stored as soon as one iteration is complete.
	if isnothing(seq.storage)
		if seq.current_iter >= seq.adp_start_iter
			seq.storage = BarzilaiBorweinStorage(seq.rho, state)
		end
		return seq.rho, false
	end
	check_iter(seq) || return seq.rho, false

	changed = false
	for i in eachindex(iter.g)
		ρ = seq.rho[i]
		ρⁿᵉʷ = spectral_penalty(seq.storage, i, ρ, seq.eps_cor, state)
		store_block!(seq.storage, i, ρ, state)
		changed |= update_rho!(seq, state, i, ρⁿᵉʷ)
	end
	return seq.rho, changed
end

# Penalty of block `i` from the curvatures of the two dual terms, or `ρ` if neither is reliable.
function spectral_penalty(st::BarzilaiBorweinStorage, i, ρ, ϵᶜᵒʳ, state::ADMMState)
	Δp, Δd = st.Δprimal[i], st.Δdual[i]

	# x-side: the data term's gradient is -Bᵢᴴŷᵢ, so Bᵢx and -ŷᵢ are positively correlated
	Δp .= state.rᵏ[i] .+ state.z[i] .- st.Bx[i]
	Δd .= st.ŷ[i] .- ρ .* (state.u[i] .+ state.z[i] .- state.z_old[i])
	α̂ = curvature(Δp, Δd, ϵᶜᵒʳ)

	# z-side: yᵢ is a subgradient of gᵢ at zᵢ
	Δp .= state.z[i] .- st.z[i]
	Δd .= ρ .* state.u[i] .- st.y[i]
	β̂ = curvature(Δp, Δd, ϵᶜᵒʳ)

	if !isnothing(α̂) && !isnothing(β̂)
		return sqrt(α̂ * β̂)
	else
		return something(α̂, β̂, ρ)
	end
end

# Spectral estimate of the curvature relating two differences, or `nothing` if their correlation
# is at most `ϵᶜᵒʳ`.
function curvature(Δprimal, Δdual, ϵᶜᵒʳ)
	Δp², Δd² = norm(Δprimal)^2, norm(Δdual)^2
	Δp_Δd = real(dot(Δprimal, Δdual))
	Δp_Δd > ϵᶜᵒʳ * sqrt(Δp² * Δd²) || return nothing
	estimate = curv_adaptive_BB(Δd² / Δp_Δd, Δp_Δd / Δp²)
	return isfinite(estimate) && estimate > 0 ? estimate : nothing
end

"""
	curv_adaptive_BB(alpha_num::R, alpha_den::R) where {R}

Hybrid stepsize rule proposed by Zhou et al. (2006), by the
superlinear behavior of the Barzilai-Borwein (BB) method.

References:
1. J.Barzilai and J.M.Borwein, "Two-point step size gradient methods,"
   IMA J. Numer. Anal., vol. 8, pp. 141–148, 1988.
2. B. Zhou, L. Gao, and Y.-H. Dai. Gradient methods with
   adaptive step-sizes. Computational Optimization and Applications,
   35:69–86, 2006.
"""
function curv_adaptive_BB(steepest_descent::R, minimum_gradient::R) where {R}
	ratio = minimum_gradient / steepest_descent
	if ratio > 0.5
		return minimum_gradient
	else
		return steepest_descent - 0.5 * minimum_gradient
	end
end
