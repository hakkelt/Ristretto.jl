# M. V. Afonso, J. M. Bioucas-Dias and M. A. T. Figueiredo, "An Augmented
# Lagrangian Approach to the Constrained Optimization Formulation of Imaging
# Inverse Problems," in IEEE Transactions on Image Processing, vol. 20, no. 3,
# pp. 681-695, March 2011, doi: 10.1109/TIP.2010.2076294.

struct ADMMIteration{R,Tx,TA,Tb,TAHb,TAHA,Tg,TB,TP,Tyz,Tps}
	x0::Tx
	A::TA
	b::Tb
	AHb::TAHb
	# An already-built `AᴴA`, or `nothing` to build it here. `StructuredOptimization`'s
	# `SqrNormL2WithNormalOp` constructs one eagerly; without this field ADMM would build a
	# second, independent `Compose` chain with its own operator-sized buffers.
	AHA::TAHA
	g::Tg
	B::TB
	P::TP
	P_is_inverse::Bool
	cg_tol::R
	cg_maxit::Int
	y0::Tyz
	z0::Tyz
	penalty_sequence::Tps
	threaded::Bool
end

"""
	ADMMIteration(; <keyword-arguments>)

Iterator implementing the Alternating Direction Method of Multipliers (ADMM) algorithm.

This iterator solves optimization problems of the form

	minimize ½‖Ax - b‖²₂ + ∑ᵢ gᵢ(Bᵢx)

where:
- `A` is a linear operator
- `b` is the measurement vector
- `gᵢ` are proximable functions with associated linear operators `Bᵢ`

See also: [`ADMM`](@ref).

# Arguments
- `x0`: initial point
- `A=nothing`: forward operator. If `A` is not provided, ½‖Ax - b‖²₂ is not computed, and the algorithm will only minimize the regularization terms.
- `b=nothing`: measurement vector. If `A` is provided, `b` must also be provided.
- `AHA=nothing`: the normal operator `AᴴA`, if the caller already holds one. Left `nothing`,
  it is built from `A`; passing one that is not `A' * A` solves a different problem.
- `AHb=nothing`: `Aᴴb`, if the caller already holds it. Left `nothing`, it is computed as
  `A' * b`.
- `g=()`: tuple of proximable regularization functions
- `B=()`: tuple of regularization operators
- `P=nothing`: preconditioner for CG (optional)
- `P_is_inverse=false`: whether `P` is the inverse of the preconditioner
- `eps_abs=0`: absolute tolerance for convergence
- `eps_rel=1`: relative tolerance for convergence
- `cg_tol=1e-6`: relative tolerance of the inner CG solve of the x-update: CG stops once the residual of the
  linear system has fallen to `cg_tol` times its value at the warm start (the previous `x`)
- `cg_maxit=100`: maximum CG iterations
- `y0=nothing`: initial dual variables
- `z0=nothing`: initial auxiliary variables; by default `proxᵢ(Bᵢ x0 + y0ᵢ)` with step `1/ρᵢ`, the
  z-update applied to the start, so a warm start `x0` is kept
- `penalty_sequence=nothing`: penalty sequence for adaptive rho updating. The following options are available:
  - `FixedPenalty(rho)`: fixed penalty sequence with specified rho values
  - `ResidualBalancingPenalty(rho; mu=10.0, tau=2.0)`: adaptive penalty sequence based on residual balancing [2]
  - `SpectralRadiusBoundPenalty(rho; tau=10.0, eta=100.0)`: adaptive penalty sequence based on spectral radius bounds [3]
  - `SpectralRadiusApproximationPenalty(rho; tau=10.0, eta=20.0, adp_freq=5)`: adaptive penalty sequence based on spectral radius approximation [4], damped with the iterations; the default, starting from `rho = 1`
  Note: rho can be specified either as the `rho` parameter or within the penalty sequence constructor, but not both.
- `rho_scale=1`: factor applied to a given `rho` (the parameter or the penalty sequence's own),
  for a caller that states `rho` relative to a scale of the problem, such as the curvature
  `‖A‖²` of the data term, and would otherwise have to rebuild the penalty sequence. The bounds
  `rho_min` and `rho_max` of the penalty sequence are in the same units and are scaled with it. The
  starting `rho` of 1 used when none is given is not scaled, nor are the bounds then.
- `threaded=true`: run the per-regularizer loops (the adjoint accumulation of the x-update and
  the whole z/y-update) over Julia's threads, each block with its share of them
  (`NestedThreading.@budgeted_threads`). Set it to `false` from a caller that is
  already threading at a coarser level — nested threading regions oversubscribe rather than
  speed anything up. With a single regularizer block there is nothing to spread and the loops
  stay serial either way.

The adaptive penalty parameter schemes are implemented through the penalty sequence types, 
following various strategies from the literature. See the individual penalty sequence types 
for their specific update rules and references.

# References
1. Boyd, S., Parikh, N., Chu, E., Peleato, B., & Eckstein, J. (2011). Distributed optimization and statistical learning via the alternating direction method of multipliers. Foundations and Trends in Machine Learning, 3(1), 1-122.
2. He, B. S., Yang, H., & Wang, S. L. (2000). Alternating direction method with self-adaptive penalty parameters for monotone variational inequalities. Journal of Optimization Theory and applications, 106(2), 337-356.
3. Lorenz, D. A., & Tran-Dinh, Q. (2019). Non-stationary Douglas–Rachford and alternating direction method of multipliers: Adaptive step-sizes and convergence. Computational Optimization and Applications, 74(1), 67–92. https://doi.org/10.1007/s10589-019-00106-9
4. Mccann, M. T., & Wohlberg, B. (2024). Robust and Simple ADMM Penalty Parameter Selection. IEEE Open Journal of Signal Processing, 5, 402–420. https://doi.org/10.1109/OJSP.2023.3349115
"""
function ADMMIteration(;
	x0,
	A=nothing,
	b=nothing,
	AHA=nothing,
	AHb=nothing,
	g=(),
	B=nothing,
	rho=nothing,
	P=nothing,
	P_is_inverse=false,
	cg_tol=1e-6,
	cg_maxit=100,
	y0=nothing,
	z0=nothing,
	penalty_sequence=nothing,
	rho_scale=1,
	threaded=true,
)
	if isnothing(A) && !isnothing(b)
		throw(ArgumentError("A must be provided if b is given"))
	end
	if !isnothing(A) && isnothing(b)
		throw(ArgumentError("b must be provided if A is given"))
	end
	g = prepare_g(g)
	B = prepare_B(B, Val(length(g)))

	if !isnothing(rho)
		if rho isa Number
			rho = fill(rho, length(g))
		elseif !all(isreal, rho)
			throw(ArgumentError("rho must be a tuple of real numbers"))
		end
		R = real(eltype(x0))  # Ensure rho is of the same type as x0
		rho = tuple(R.(rho)...) # Ensure rho is of the same type as x0 and is a tuple
		if length(rho) != length(g)
			throw(ArgumentError("rho must have the same length as g"))
		end
	end
	z0_default = isnothing(z0)
	y0, z0 = prepare_initial_duals(Val(length(g)), B, x0, y0, z0)

	if !isnothing(AHb) && isnothing(A)
		throw(ArgumentError("AHb was given without A"))
	end
	AHb = isnothing(A) ? nothing : isnothing(AHb) ? A' * b : AHb
	if !isnothing(AHb) && size(AHb) != size(x0)
		throw(ArgumentError("A'b must have the same size as x0"))
	end

	# Initialize penalty sequence
	R = real(eltype(x0))
	ps = if isnothing(penalty_sequence) && isnothing(rho)
		# No penalty sequence provided, create default SpectralRadiusApproximationPenalty
		# Use default rho if none provided
		reinstantiate_penalty_sequence(SpectralRadiusApproximationPenalty(), R, ones(R, length(g)))
	elseif isnothing(penalty_sequence)
		# Only rho provided, create FixedPenalty
		reinstantiate_penalty_sequence(FixedPenalty(rho), R, collect(R.(rho)) .* R(rho_scale))
	else
		# Check for ambiguous rho specification
		if !isnothing(rho) && !isnothing(penalty_sequence.rho)
			throw(
				ArgumentError(
					"Ambiguous rho specification: rho is provided both as a parameter ($rho) and in the penalty sequence ($(penalty_sequence.rho)). Please specify rho in only one location.",
				),
			)
		end

		# Determine final rho: use penalty_sequence.rho if non-empty, otherwise use constructor rho
		final_rho = if isnothing(penalty_sequence.rho)
			isnothing(rho) ? ones(R, length(g)) : collect(R.(rho)) .* R(rho_scale)
		elseif penalty_sequence.rho isa Number
			fill(R(penalty_sequence.rho) * R(rho_scale), length(g))  # Convert single value to tuple
		else
			collect(R.(penalty_sequence.rho)) .* R(rho_scale)  # Ensure it's a tuple of the right type
		end

		# Convert all non-integer fields to match the precision of x0 and set rho if needed
		rho_given = !isnothing(rho) || !isnothing(penalty_sequence.rho)
		scale_rho_bounds!(
			reinstantiate_penalty_sequence(penalty_sequence, R, final_rho),
			rho_given ? R(rho_scale) : one(R),
		)
	end

	if !isnothing(AHA) && isnothing(A)
		throw(ArgumentError("AHA was given without A"))
	end

	z0_default && prox_initial_split!(z0, g, y0, ps.rho)

	return ADMMIteration(
		x0, A, b, AHb, AHA, g, B, P, P_is_inverse, R(cg_tol), cg_maxit, y0, z0, ps, threaded
	)
end

# The bounds of an adaptive penalty are in units of ρ, so they follow its scale.
function scale_rho_bounds!(seq, scale)
	if hasproperty(seq, :rho_min) && hasproperty(seq, :rho_max)
		seq.rho_min = seq.rho_min .* scale
		seq.rho_max = seq.rho_max .* scale
	end
	return seq
end

# zᵢ ← prox_{gᵢ/ρᵢ}(zᵢ + yᵢ) for zᵢ = Bᵢ x0: the z-update of an iteration, applied to the start.
# Bᵢ x0 itself is a point gᵢ may score poorly (aliasing in the start image is far from sparse
# under a TV or low-rank prior), and the first x-update is pulled towards it.
function prox_initial_split!(z, g, y, rho)
	for i in eachindex(g)
		v = z[i] .+ y[i]
		prox!(z[i], g[i], v, 1 / rho[i])
	end
	return z
end

function prepare_g(g)
	if !(g isa Tuple)
		g = (g,)
	end
	if length(g) == 0
		throw(ArgumentError("g must be a non-empty tuple of proximable functions"))
	end
	return g
end

function prepare_B(B, ::Val{N}) where {N}
	if isnothing(B)
		B = ntuple(_ -> LinearAlgebra.I, N)  # Default to identity operators
	elseif !(B isa Tuple)
		B = (B,)
	end
	if length(B) != N
		throw(ArgumentError("B and g must have the same length"))
	end
	return B
end

function prepare_initial_duals(::Val{N}, B, x0, y0, z0) where {N}
	if !isnothing(y0) && length(y0) != N
		throw(ArgumentError("y0 must have the same length as g"))
	end
	if isnothing(y0)
		y0 = ntuple(i -> allocate_output(B[i], x0), N)
		for y_ in y0
			fill!(y_, 0)
		end
	end
	if !isnothing(z0) && length(z0) != N
		throw(ArgumentError("z0 must have the same length as g"))
	end
	if isnothing(z0)
		# zᵢ = Bᵢ x0 here; the constructor then applies the z-update to it (`prox_initial_split!`).
		# The first x-update so starts near x0 and keeps a warm start (zᵢ = 0 would make it solve
		# (AᴴA + ∑ᵢ ρᵢ BᵢᴴBᵢ) x = Aᴴb and leave x0). The buffer is kept rather than `mul!`'s return
		# value, which an operator need not return, so z0 has the type of y0.
		z0 = ntuple(N) do i
			z = allocate_output(B[i], x0)
			mul!(z, B[i], x0)
			return z
		end
	end
	return y0, z0
end

allocate_output(::UniformScaling, x) = similar(x)
allocate_output(B, x) = similar(x, size(B, 1))

mutable struct ADMMState{R,Tx,NTx,NTBHx,TCGS,TCGO}
	const x::Tx               # primal variable
	const u::NTBHx            # scaled dual variables
	z::NTBHx                  # auxiliary variables
	z_old::NTBHx              # previous auxiliary variables
	const rᵏ::NTBHx           # temporary variables
	const sᵏ::NTx             # temporary variables
	const tempˣ::NTx          # temporary variables
	const Bx::NTBHx           # temporary variables
	Δx_norm::R                # change in primal variable (for convergence checks)
	const rᵏ_norm::Vector{R}  # primal residual norms
	const sᵏ_norm::Vector{R}  # dual residual norms
	const ϵᵖʳⁱ::Vector{R}     # primal residual thresholds
	const ϵᵈᵘᵃ::Vector{R}     # dual residual thresholds
	const cg_state::TCGS      # CG state for x update
	cg_operator::TCGO         # CG operator for x update
	cg_iter::Int              # number of CG iterations in last x update
end

function get_cg_state(iter)
	AHb = isnothing(iter.AHb) ? zero(iter.x0) : iter.AHb
	if isnothing(iter.P)
		return CGState(iter.x0, AHb)
	else
		return PCGState(iter.x0, AHb)
	end
end

"""
	ADMMNormalOp(AᴴA, BᴴB, rho, tmp, sz)

The x-update system operator `AᴴA + ∑ᵢ ρᵢ BᵢᴴBᵢ`, built once and reused for the whole solve.

`AᴴA` (`nothing` when `A` is not given) and each `BᴴB[i] = Bᵢ'Bᵢ` are fixed operators; the
penalty weights `ρᵢ` are read *live* from `rho`, which aliases `iter.penalty_sequence.rho`
(every `PenaltySequence` mutates that vector in place, never reassigns it). So an adaptive
penalty sequence changes `ρ` with no operator rebuild and nothing to write back — which is what
the previous `if rho_changed … rebuild …` branch got wrong (it never stored the rebuilt
operator, so once `ρ` stabilised CG silently reverted to the initial `ρ`).

`tmp` is one x-shaped scratch buffer for accumulating the `BᵢᴴBᵢ` contributions.
"""
struct ADMMNormalOp{TAHA, TBHB <: Tuple, TR, TT}
	AᴴA::TAHA
	BᴴB::TBHB
	rho::TR
	tmp::TT
	sz::Tuple{Int, Int}
end

function LinearAlgebra.mul!(y, op::ADMMNormalOp, x)
	if isnothing(op.AᴴA)
		fill!(y, zero(eltype(y)))
	else
		mul!(y, op.AᴴA, x)
	end
	for i in eachindex(op.BᴴB)
		mul!(op.tmp, op.BᴴB[i], x)
		@. y += op.rho[i] * op.tmp
	end
	return y
end

Base.size(op::ADMMNormalOp) = op.sz
Base.size(op::ADMMNormalOp, i::Integer) = op.sz[i]
Base.eltype(op::ADMMNormalOp) = eltype(op.tmp)
Base.:*(op::ADMMNormalOp, x) = mul!(similar(op.tmp), op, x)

function get_cg_operator(iter)
	# x-update system: AᴴA + ∑ᵢ ρᵢ BᵢᴴBᵢ. Built once; ρ is followed live. See `ADMMNormalOp`.
	AᴴA = if isnothing(iter.A)
		nothing
	elseif isnothing(iter.AHA)
		iter.A' * iter.A
	else
		iter.AHA
	end
	BᴴB = ntuple(i -> iter.B[i]' * iter.B[i], length(iter.g))
	n = length(iter.x0)
	return ADMMNormalOp(AᴴA, BᴴB, iter.penalty_sequence.rho, similar(iter.x0), (n, n))
end

function ADMMState(iter::ADMMIteration{R,Tx}) where {R,Tx}
	n_reg = length(iter.g)

	# Create initial CGState and CG operator
	cg_state = get_cg_state(iter)
	cg_operator = get_cg_operator(iter)

	# Initialize variables and CG state
	x = cg_state.x # CGState's x field can be shared with the ADMMState
	u = copy.(iter.y0)
	z = copy.(iter.z0)
	z_old = similar.(z)

	# Allocate temporary variables
	n_reg = length(iter.g)
	sᵏ = ntuple(_ -> similar(x), n_reg)
	tempˣ = ntuple(_ -> similar(x), n_reg)
	rᵏ = similar.(u)
	Bx = similar.(u)

	# Initialize residuals
	Δx_norm = zero(R)
	rᵏ_norm = Vector{R}(undef, n_reg)
	sᵏ_norm = Vector{R}(undef, n_reg)
	ϵᵖʳⁱ = Vector{R}(undef, n_reg)
	ϵᵈᵘᵃ = Vector{R}(undef, n_reg)

	return ADMMState(x, u, z, z_old, rᵏ, sᵏ, tempˣ, Bx, Δx_norm, rᵏ_norm, sᵏ_norm, ϵᵖʳⁱ, ϵᵈᵘᵃ, cg_state, cg_operator, 0)
end

# Run `body(i)` for every regularizer block, threaded or not as `iter.threaded` says. Both
# per-block loops of one ADMM iteration are independent across blocks, so either is safe to
# thread; a caller that is already threading at a coarser level passes `threaded = false`,
# since nested threading regions oversubscribe rather than speed anything up. The threaded loop
# gives each block its share of the threads, so the threaded libraries a block's operator and
# proximal mapping call run within it. A single block never gets a threading scope, because
# there is nothing to spread; its libraries keep the caller's threads.
function foreach_block(body, iter)
	if length(iter.g) > 1 && iter.threaded
		NestedThreading.@budgeted_threads for i in eachindex(iter.g)
			body(i)
		end
	else
		for i in eachindex(iter.g)
			body(i)
		end
	end
	return nothing
end

"""
	RelativeResidualStop(tol, floor)

Stopping rule of ADMM's inner CG solve: stop once the residual norm has fallen to `tol` times the
residual norm at the starting point, or to `floor` (round-off level of the right-hand side).

The x-update is warm-started at the previous `x`, whose residual shrinks as ADMM converges. A fixed
absolute threshold would accept that starting point unchanged as soon as its residual is below the
threshold, and `x` would stop moving before ADMM has converged. A threshold relative to the starting
residual makes every x-update reduce the residual by the same factor instead.
"""
mutable struct RelativeResidualStop{R<:Real}
	const tol::R
	const floor::R
	threshold::R # set from the starting residual on the first call; negative until then
end
RelativeResidualStop(tol::R, floor) where {R<:Real} = RelativeResidualStop{R}(tol, R(floor), -one(R))

function (stop::RelativeResidualStop)(::AbstractCGIteration, state::AbstractCGState)
	residual = sqrt(state.r²)
	if stop.threshold < 0
		stop.threshold = max(stop.tol * residual, stop.floor)
	end
	return residual <= stop.threshold
end

"""
	Base.iterate(iter::ADMMIteration, state::ADMMState=ADMMState(iter))

Performs a single iteration of the Alternating Direction Method of Multipliers (ADMM) algorithm,
for problems of the form

	minimize ½‖Ax - b‖²₂ + ∑ᵢ gᵢ(Bᵢx)

where `A` is a linear operator, `b` is the measurement vector, and `gᵢ` are proximable functions with associated linear operators `Bᵢ`.

ADMM formulation of this problem:

	minimize ½‖Ax - b‖²₂ + ∑ᵢ gᵢ(zᵢ) s.t. Bᵢx = zᵢ

This function advances the ADMM optimization process by sequentially executing four main stages:

- **1. CG-step (x-update):**  
	Updates the main variable `x` by (approximately) solving the linear system  
	```
	xᵢ ← argminₓ (AᴴA + ∑ᵢ ρᵢ BᵢᴴBᵢ) x = Aᴴb + ∑ᵢ ρᵢ Bᵢᴴ(zᵢ - yᵢ)
	```
	typically using a conjugate gradient (CG) method for efficiency.

- **2. Prox-step (z-update):**  
	Updates each auxiliary variable `zᵢ` by applying the proximal operator of the regularizer `gᵢ`:  
	```
	zᵢ ← prox_{gᵢ, 1/ρᵢ}(Bᵢ⋅x + 1/ρᵢ⋅yᵢ)
	```

- **3. Dual-step (y-update):**  
	Updates each dual variable `yᵢ` to enforce consistency:  
	```
	yᵢ ← yᵢ + ρᵢ⋅(Bᵢ⋅xᵢ - zᵢ)
	```

- **4. Residuals computation:**  
	Computes the primal and dual residuals for convergence checks:  
	```
	rᵢ ← Bᵢ⋅x - zᵢ
	ϵᵖʳⁱ ← √p ϵᵃᵇˢ + ϵʳᵉˡ max{norm(Bᵢ⋅x), norm(zᵢ)}
	sᵢ ← ρᵢ⋅Bᵢᴴ⋅(zᵢ - zᵢ₋₁)
	ϵᵈᵘᵃ ← √n ϵᵃᵇˢ + ϵʳᵉˡ norm(Bᵢᴴ⋅yᵢ₊₁)
	```
	where n and p are the length of the primal and dual variables, respectively,
	and `ϵᵃᵇˢ` and `ϵʳᵉˡ` are the absolute and relative tolerances specified in the ADMM iteration.
	In this implementation `ϵᵃᵇˢ` is set to 0, and the tolerance passed to the algorithm is used as `ϵʳᵉˡ`.
	The iterations continue until the stopping criterion is met, which, by default, is:
	```
	norm(rᵢ) ≤ ϵᵖʳⁱ
	norm(sᵢ) ≤ ϵᵈᵘᵃ
	```
Note: This function implements the scaled ADMM algorithm, where the dual variables `yᵢ`
are scaled by the penalty parameter `ρᵢ`: `uᵢ = 1/ρ ⋅ yᵢ`. This simplifies some of the
formulas.

The function returns the updated state, allowing the ADMM algorithm to proceed iteratively until convergence.
"""
function Base.iterate(iter::ADMMIteration, state=ADMMState(iter))
	# Get current rho values. `rho` aliases `iter.penalty_sequence.rho` and is mutated in place,
	# so `state.cg_operator` (an `ADMMNormalOp` holding that same vector) always sees the current
	# weights — nothing to rebuild.
	rho, _ = get_next_rho!(iter.penalty_sequence, iter, state)

	# Swap z and z_old at start of iteration
	state.z, state.z_old = state.z_old, state.z

	# 1. GC-step (x-update): xᵢ ← argminₓ (AᴴA + ∑ᵢ ρᵢ BᵢᴴBᵢ) x = Aᴴb + ∑ᵢ ρᵢ Bᵢᴴ(zᵢ - yᵢ)
	# Compute the right-hand side: b = Aᴴb + ∑ᵢ ρᵢ Bᵢᴴ(zᵢ - yᵢ)
	rhs = state.sᵏ[1] # reusing the first element of sᵏ for the right-hand side
	if !isnothing(iter.AHb)
		copyto!(rhs, iter.AHb)
	else
		fill!(rhs, 0)
	end
	foreach_block(iter) do i
		temp = state.rᵏ[i] # reusing array of previous iteration's rᵏ as a temporary variable
		temp .= state.z_old[i] .- state.u[i]
		mul!(state.tempˣ[i], adjoint(iter.B[i]), temp)
	end
	for i in eachindex(iter.g)
		rhs .+= rho[i] .* state.tempˣ[i]
	end

	# The CG operator AᴴA + ∑ᵢ ρᵢ BᵢᴴBᵢ follows ρ live (see `ADMMNormalOp`), so it is built once
	# in `ADMMState` and never rebuilt here, even under an adaptive penalty sequence.
	cg_solver = CG(;
		x0=state.x,
		A=state.cg_operator,
		b=rhs,
		P=iter.P,
		P_is_inverse=iter.P_is_inverse,
		state=state.cg_state,
		stop=RelativeResidualStop(iter.cg_tol, eps(typeof(iter.cg_tol)) * norm(rhs)),
		maxit=iter.cg_maxit,
	)
	x_old = state.tempˣ[1] # reusing the first element of tempˣ for the change in x
	x_old .= state.x # Initialize Δx with the current x value
	state.cg_iter = cg_solver()[2]::Int # this works in-place, so state.x is updated directly
	state.tempˣ[1] .= state.x .- x_old # Compute the change in x
	state.Δx_norm = norm(state.tempˣ[1]) # Store the norm of the change in x

	foreach_block(iter) do i
		# 2. Prox-step (z-update): zᵢ ← prox_{gᵢ, 1/ρᵢ}(Bᵢ⋅x + 1/ρᵢ⋅yᵢ)
		mul!(state.Bx[i], iter.B[i], state.x)
		temp = state.rᵏ[i] # reusing array of previous iteration's rᵏ as a temporary variable
		temp .= state.Bx[i] .+ state.u[i] # remember that u[i] = 1/ρᵢ * yᵢ, so we can skip the division
		prox!(state.z[i], iter.g[i], temp, 1/rho[i])

		# 3. Dual-step (y-update): yᵢ ← yᵢ + ρᵢ⋅(Bᵢ⋅xᵢ - zᵢ)
		state.rᵏ[i] .= state.Bx[i] .- state.z[i] # Bᵢ * x - zᵢ -> this is the primal residual
		state.u[i] .+= state.rᵏ[i] # again, we can skip the multiplication by ρᵢ

		# compute normalized residuals
		# Raw primal residual: rᵏ = Bᵢ * x - zᵢ₊₁
		# Normalization factor: ϵᵖʳⁱ = max{norm(Bᵢ * x), norm(zᵢ₊₁))
		# Normalized primal residual: rᵏ_norm[i] = norm(rᵏ) / ϵᵖʳⁱ
		state.rᵏ_norm[i] = norm(state.rᵏ[i]) # We already computed the primal residual in the previous step
		state.ϵᵖʳⁱ[i] = max(norm(state.Bx[i]), norm(state.z[i]))

		# Raw dual residual: sᵏ = ρ * Bᵢᴴ * (zᵢ₊₁ - zᵢ)
		# Normalization factor: ϵᵈᵘᵃ = norm(Bᵢᴴ * yᵢ₊₁) = ρ * norm(Bᵢᴴ * uᵢ₊₁)
		# Normalized dual residual: sᵏ_norm[i] = norm(sᵏ) / ϵᵈᵘᵃ
		Δz = state.Bx[i]  # we don't need Bx anymore, so we can reuse it to store Δz
		Δz .= state.z[i] .- state.z_old[i]
		mul!(state.sᵏ[i], iter.B[i]', Δz) # by definition, we should multiply by ρᵢ, but it is cheaper to multiple the norms later
		state.sᵏ_norm[i] = rho[i] * norm(state.sᵏ[i])
		mul!(state.tempˣ[i], iter.B[i]', state.u[i]) # tempˣ is free: Δx_norm is already stored
		state.ϵᵈᵘᵃ[i] = rho[i] * norm(state.tempˣ[i])
	end

	return state, state
end

function default_stopping_criterion(tol, ::ADMMIteration, state::ADMMState)
	return !isfinite(state.Δx_norm) || (state.Δx_norm <= tol && all(state.rᵏ_norm .<= tol * state.ϵᵖʳⁱ) && all(state.sᵏ_norm .<= tol * state.ϵᵈᵘᵃ))
end
default_solution(::ADMMIteration, state::ADMMState) = state.x
function default_iteration_summary(it, iteration::ADMMIteration, state::ADMMState)
	summary = ("" => it, "Δx_norm" => state.Δx_norm)
	if length(state.rᵏ_norm) == 1
		summary = (summary..., "norm(rᵏ)" => state.rᵏ_norm[1], "norm(sᵏ)" => state.sᵏ_norm[1])
	elseif length(state.rᵏ_norm) <= 5  # Arbitrary threshold to avoid too many entries
		for i in eachindex(state.rᵏ_norm)
			summary = (summary..., "norm(rᵏ_$i)" => state.rᵏ_norm[i], "norm(sᵏ_$i)" => state.sᵏ_norm[i])
		end
	else
		summary = (summary...,
			"min{norm(rᵏ_i)}" => minimum(state.rᵏ_norm),
			"max{norm(rᵏ_i)}" => maximum(state.rᵏ_norm),
			"min{norm(sᵏ_i)}" => minimum(state.sᵏ_norm),
			"max{norm(sᵏ_i)}" => maximum(state.sᵏ_norm))
	end
	if !(iteration.penalty_sequence isa FixedPenalty)
		rho_values = iteration.penalty_sequence.rho
		if length(rho_values) == 1
			summary = (summary..., "ρ" => rho_values[1])
		elseif length(rho_values) <= 5  # Arbitrary threshold to avoid too many entries
			for i in eachindex(rho_values)
				summary = (summary..., "ρ_$i" => rho_values[i])
			end
		else
			summary = (summary...,
				"min{ρ_i}" => minimum(rho_values),
				"max{ρ_i}" => maximum(rho_values))
		end
	end
	return (summary..., "CG iters" => state.cg_iter)
end

"""
	ADMM(; <keyword-arguments>)

Create an instance of the ADMM algorithm.

This algorithm solves optimization problems of the form

	minimize ½‖Ax - b‖²₂ + ∑ᵢ gᵢ(Bᵢx)

where `A` is a linear operator, `b` is the measurement vector, and `gᵢ` are proximable functions with associated linear operators `Bᵢ`.

The returned object has type `IterativeAlgorithm{ADMMIteration}`,
and can called be with the problem's arguments to trigger its solution.

# Arguments
- `maxit::Int=10_000`: maximum number of iterations
- `tol::1e-8`: tolerance for the default stopping criterion
- `stop::Function=(iter, state) -> default_stopping_criterion(tol, iter, state)`: termination condition, `stop(::T, state)` should return `true` when to stop the iteration
- `solution::Function=default_solution`: solution mapping, `solution(::T, state)` should return the identified solution
- `verbose::Bool=false`: whether the algorithm state should be displayed
- `freq::Int=100`: every how many iterations to display the algorithm state. If `freq <= 0`, only the final iteration is displayed.
- `summary::Function=default_iteration_summary`: function to generate iteration summaries, `summary(::Int, iter::T, state)` should return a summary of the iteration state
- `display::Function=default_display`: display function, `display(::Int, ::T, state)` should display a summary of the iteration state
- `kwargs...`: additional keyword arguments passed to `ADMMIteration`

The adaptive penalty parameter schemes are implemented through the penalty sequence types, 
following various strategies from the literature. See the individual penalty sequence types 
for their specific update rules and references.

# References
1. Boyd, S., Parikh, N., Chu, E., Peleato, B., & Eckstein, J. (2011). Distributed optimization and statistical learning via the alternating direction method of multipliers. Foundations and Trends in Machine Learning, 3(1), 1-122.
2. He, B. S., Yang, H., & Wang, S. L. (2000). Alternating direction method with self-adaptive penalty parameters for monotone variational inequalities. Journal of Optimization Theory and applications, 106(2), 337-356.
3. Lorenz, D. A., & Tran-Dinh, Q. (2019). Non-stationary Douglas–Rachford and alternating direction method of multipliers: Adaptive step-sizes and convergence. Computational Optimization and Applications, 74(1), 67–92. https://doi.org/10.1007/s10589-019-00106-9
4. Mccann, M. T., & Wohlberg, B. (2024). Robust and Simple ADMM Penalty Parameter Selection. IEEE Open Journal of Signal Processing, 5, 402–420. https://doi.org/10.1109/OJSP.2023.3349115
"""
function ADMM(;
	maxit=nothing,
	tol=nothing,
	stop=nothing,
	solution=default_solution,
	verbose=false,
	freq=100,
	summary=default_iteration_summary,
	display=default_display,
	cg_tol=min(1e-2, something(tol, 1e-8)*100),
	kwargs...,
)
	IterativeAlgorithm(
		ADMMIteration; termination_parameters(maxit, tol, stop; default_maxit = 10_000, default_tol = 1e-8)..., solution, verbose, freq, summary, display, cg_tol, kwargs...
	)
end

function get_assumptions(::Type{<:ADMMIteration})
	AssumptionGroup(
		LeastSquaresTerm(:A => (is_linear,), :b, :AHA, :AHb),
		RepeatedOperatorTerm(:g => (is_proximable,), :B => (is_linear,)),
	)
end
