# Linear conjugate gradient method for solving Ax = b
# Method of Hestenes and Stiefel, "Methods of conjugate gradients for solving linear systems."
# Journal of Research of the National Bureau of Standards 49.6 (1952).

abstract type AbstractCGIteration end
abstract type AbstractPCGIteration <: AbstractCGIteration end
abstract type AbstractCGState end

mutable struct CGState{Tx,Tb,R<:Real} <: AbstractCGState
	const x::Tx   # current iterate
	const r::Tb   # residual (b - Ax)
	const p::Tx   # search direction
	const Ap::Tb  # A*p
	α::R          # step size
	β::R          # conjugate direction parameter
	r²::R         # squared norm of residual
	p²::R         # squared norm of p
	curvature::R  # largest p'Ap / p² so far
end

function CGState(x0, b)
	return CGState{typeof(x0),typeof(b),real(eltype(x0))}(
		copy(x0), # x
		similar(b), # r
		similar(x0), # p
		similar(b), # Ap
		0, # α
		0, # β
		0, # r²
		0, # p²
		0, # curvature
	)
end

mutable struct PCGState{Tx,Tb,R<:Real} <: AbstractCGState
	const x::Tx	  # current iterate
	const r::Tb	  # residual (b - Ax)
	const p::Tx	  # search direction
	const Ap::Tb  # A*p
	const z::Tx	  # preconditioned residual
	α::R          # step size
	β::R          # conjugate direction parameter
	rz::R         # (r'z)
	r²::R         # squared norm of residual
	p²::R         # squared norm of p in the inner product of the preconditioner
	curvature::R  # largest p'Ap / p² so far
end

function PCGState(x0, b)
	return PCGState{typeof(x0),typeof(b),real(eltype(x0))}(
		copy(x0), # x
		similar(b), # r
		similar(x0), # p
		similar(b), # Ap
		similar(x0), # z
		0, # α
		0, # β
		0, # rz
		0, # r²
		0, # p²
		0, # curvature
	)
end

"""
	CGIteration(; <keyword-arguments>)

Iterator implementing the Conjugate Gradient (CG) algorithm.

This iterator solves linear systems of the form

	argminₓ ‖Ax - b‖₂² + ‖λx‖₂² 

where `A` is a symmetric positive definite linear operator, and `b` is the measurement vector,
and `λ` is the L2 regularization parameter. `λ` might be scalar or an array of the same size
as `x`. If `λ` is zero, the problem reduces to a least-squares problem:

	argminₓ ‖Ax - b‖₂²

The iteration ends early, keeping the current iterate, when the curvature `p'Ap` along a search
direction `p` is not positive to working precision: at an exact solution, or when the matrix of
the linear system is not numerically positive definite.

# Arguments
- `x0`: initial point
- `A`: symmetric positive definite linear operator
- `b`: measurement vector
- `λ=0`: L2 regularization parameter (default: 0)

# References
1. Hestenes, M.R. and Stiefel, E., "Methods of conjugate gradients for solving linear systems."
   Journal of Research of the National Bureau of Standards 49.6 (1952): 409-436.
"""
struct CGIteration{Tx,TA,Tb,R} <: AbstractCGIteration
	x0::Tx
	A::TA
	b::Tb
	λ::Union{Real,AbstractArray}
	state::CGState{Tx,Tb,R}
end

function CGIteration(;
	x0::Tx, A::TA, b::Tb, λ::R=0, state::CGState=CGState(x0, isnothing(b) ? A * x0 : b)
) where {Tx,TA,Tb,R}
	return CGIteration{Tx,TA,Tb,real(eltype(x0))}(x0, A, b, λ, state)
end

"""
	CGNRIteration(; <keyword-arguments>)

Iterator implementing the Conjugate Gradient on the Normal Residuals (CGNR) algorithm.
This iterator solves linear systems of the form

	argminₓ ‖Ax - b‖₂² + ‖λx‖₂² 

where `A` is a (not necessarily square) linear operator, and `b` is the measurement vector,
and `λ` is the L2 regularization parameter. `λ` might be scalar or an array of the same size
as `x`. If `λ` is zero, the problem reduces to a least-squares problem:
	argminₓ ‖Ax - b‖₂²

The CGNR algorithm applies the CG method to the normal equations:

	(A'A + λI)x = A'b

The iteration ends early, keeping the current iterate, when the curvature `p'Ap` along a search
direction `p` is not positive to working precision: at an exact solution, or when the matrix of
the linear system is not numerically positive definite.

# Arguments
- `x0`: initial point
- `A`: linear operator
- `b`: measurement vector
- `AHA=nothing`: the normal operator `AᴴA`, if the caller already holds one. Left `nothing`,
  it is built from `A`; passing one that is not `A' * A` solves a different problem.
- `AHb=nothing`: `Aᴴb`, if the caller already holds it. Left `nothing`, it is computed as
  `A' * b`.
- `λ=0`: L2 regularization parameter (default: 0)

# References
1. Hestenes, M.R. and Stiefel, E., "Methods of conjugate gradients for solving linear systems."
   Journal of Research of the National Bureau of Standards 49.6 (1952): 409-436.
2. S. F. Ashby, T. A. Manteuffel, and P. E. Saylor, “A Taxonomy for Conjugate Gradient Methods,”
	SIAM Journal on Numerical Analysis, vol. 27, no. 6, pp. 1542–1568, 1990.
"""
struct CGNRIteration{Tx,TA,Tb,R} <: AbstractCGIteration
	x0::Tx
	A::TA
	b::Tb
	λ::Union{Real,AbstractArray}
	state::CGState{Tx,Tb,R}
end

function CGNRIteration(;
	x0::Tx, A::TA, b::Tb, AHA=nothing, AHb=nothing, λ::R=0, state::CGState=CGState(x0, x0)
) where {Tx,TA,Tb,R}
	AᴴA = isnothing(AHA) ? A' * A : AHA
	Aᴴb = isnothing(AHb) ? A' * b : AHb
	return CGNRIteration{Tx,typeof(AᴴA),Tx,real(eltype(x0))}(x0, AᴴA, Aᴴb, λ, state)
end

"""
	PCGIteration(; <keyword-arguments>)

Iterator implementing the Preconditioned Conjugate Gradient (PCG) algorithm.

This iterator solves linear systems of the form

	argminₓ ‖Ax - b‖₂² + ‖λx‖₂² 

where `A` is a symmetric positive definite linear operator, and `b` is the measurement vector,
and `λ` is the L2 regularization parameter. `λ` might be scalar or an array of the same size
as `x`. If `λ` is zero, the problem reduces to a least-squares problem:

	argminₓ ‖Ax - b‖₂²

A preconditioner `P` is used to accelerate convergence.

The iteration ends early, keeping the current iterate, when the curvature `p'Ap` along a search
direction `p` is not positive to working precision: at an exact solution, or when the matrix of
the linear system is not numerically positive definite.

# Arguments
- `x0`: initial point
- `A`: symmetric positive definite linear operator
- `b`: measurement vector
- `λ=0`: L2 regularization parameter (default: 0)
- `P`: preconditioner (optional)
- `P_is_inverse`: whether `P` is the inverse of the preconditioner (default: `false`)

# References
1. Hestenes, M.R. and Stiefel, E., "Methods of conjugate gradients for solving linear systems."
   Journal of Research of the National Bureau of Standards 49.6 (1952): 409-436.
"""
struct PCGIteration{Tx,TA,Tb,TP,R} <: AbstractPCGIteration
	x0::Tx
	A::TA
	b::Tb
	P::TP
	P_is_inverse::Bool
	λ::Union{Real,AbstractArray}
	state::PCGState{Tx,Tb,R}
end

function PCGIteration(;
	x0::Tx, A::TA, b::Tb, P::TP, P_is_inverse=false, λ::R=0, state::PCGState=PCGState(x0, isnothing(b) ? A * x0 : b)
) where {Tx,TA,Tb,TP,R}
	return PCGIteration{Tx,TA,Tb,TP,real(eltype(x0))}(x0, A, b, P, P_is_inverse, λ, state)
end

"""
	PCGNRIteration(; <keyword-arguments>)

Iterator implementing the Preconditioned Conjugate Gradient on the Normal Residuals (PCGNR) algorithm.
This iterator solves linear systems of the form 

	argminₓ ‖Ax - b‖₂² + ‖λx‖₂² 

where `A` is a (not necessarily square) linear operator, and `b` is the measurement vector,
and `λ` is the L2 regularization parameter. `λ` might be scalar or an array of the same size
as `x`. If `λ` is zero, the problem reduces to a least-squares problem:
	argminₓ ‖Ax - b‖₂²

The PCGNR algorithm applies the PCG method to the normal equations:
	(A'A + λI)x = A'b

A preconditioner `P` is used to accelerate convergence.

The iteration ends early, keeping the current iterate, when the curvature `p'Ap` along a search
direction `p` is not positive to working precision: at an exact solution, or when the matrix of
the linear system is not numerically positive definite.

# Arguments
- `x0`: initial point
- `A`: linear operator
- `b`: measurement vector
- `AHA=nothing`: the normal operator `AᴴA`, if the caller already holds one. Left `nothing`,
  it is built from `A`; passing one that is not `A' * A` solves a different problem.
- `AHb=nothing`: `Aᴴb`, if the caller already holds it. Left `nothing`, it is computed as
  `A' * b`.
- `λ=0`: L2 regularization parameter (default: 0)
- `P`: preconditioner (optional)
- `P_is_inverse`: whether `P` is the inverse of the preconditioner (default: `false`)

# References
1. Hestenes, M.R. and Stiefel, E., "Methods of conjugate gradients for solving linear systems."
   Journal of Research of the National Bureau of Standards 49.6 (1952): 409-436.
2. S. F. Ashby, T. A. Manteuffel, and P. E. Saylor, “A Taxonomy for Conjugate Gradient Methods,”
	SIAM Journal on Numerical Analysis, vol. 27, no. 6, pp. 1542–1568, 1990.
"""
struct PCGNRIteration{Tx,TA,Tb,TP,R} <: AbstractPCGIteration
	x0::Tx
	A::TA
	b::Tb
	P::TP
	P_is_inverse::Bool
	λ::Union{Real,AbstractArray}
	state::PCGState{Tx,Tb,R}
end

function PCGNRIteration(;
	x0::Tx, A, b::Tb, AHA=nothing, AHb=nothing, P::TP, P_is_inverse=false, λ::R=0, state::PCGState=PCGState(x0, x0)
) where {Tx,Tb,TP,R}
	# `typeof(AᴴA)` and `Tx`, as in `CGNRIteration` above -- not `TA`/`Tb`, which are the types of
	# the *un*-composed `A` and of the measurement `b`. The stored fields are `A'A` and `A'b`, so
	# naming the parameters after the arguments made every operator whose normal form has a
	# different type (any `Compose`, i.e. every MRI encoding operator) fail to `convert`.
	AᴴA = isnothing(AHA) ? A' * A : AHA
	Aᴴb = isnothing(AHb) ? A' * b : AHb
	return PCGNRIteration{Tx,typeof(AᴴA),Tx,TP,real(eltype(x0))}(x0, AᴴA, Aᴴb, P, P_is_inverse, λ, state)
end

# `λ` is a scalar or an array of the size of `x` (a per-element weight); zero means no regularization.
_has_λ(λ::Number) = λ != 0
_has_λ(λ::AbstractArray) = any(!iszero, λ)

_λ_sqnorm(λ::Number, x) = λ * real(dot(vec(x), vec(x)))
_λ_sqnorm(λ::AbstractArray, x) = real(dot(vec(x), vec(λ .* x)))

function Base.iterate(iter::AbstractCGIteration)
	if _has_λ(iter.λ) && size(iter.A, 1) != size(iter.A, 2)
		throw(ArgumentError("Operator A must be square when λ > 0"))
	end

	state = iter.state

	# Reset state. A caller that hands its own iterate in as `x0` (ADMM's x-update) needs no
	# copy, and a device backend may reject a copy onto itself (OpenCL: CL_MEM_COPY_OVERLAP).
	state.x === iter.x0 || copyto!(state.x, iter.x0)

	# Compute residual r = b - Ax - λx
	mul!(state.r, iter.A, state.x)
	if isnothing(iter.b)
		@. state.r = -state.r
	else
		@. state.r = iter.b - state.r
	end
	if _has_λ(iter.λ)
		@. state.r -= iter.λ * state.x
	end

	copyto!(state.p, state.r)

	state.r² = real(dot(vec(state.r), vec(state.r)))
	state.p² = state.r²
	state.curvature = 0

	return state, state
end

function Base.iterate(iter::AbstractPCGIteration)
	if _has_λ(iter.λ) && size(iter.A, 1) != size(iter.A, 2)
		throw(ArgumentError("Operator A must be square when λ > 0"))
	end

	state = iter.state
	# Reset state. A caller that hands its own iterate in as `x0` (ADMM's x-update) needs no
	# copy, and a device backend may reject a copy onto itself (OpenCL: CL_MEM_COPY_OVERLAP).
	state.x === iter.x0 || copyto!(state.x, iter.x0)

	# r = b - Ax
	mul!(state.r, iter.A, state.x)
	if isnothing(iter.b)
		@. state.r = -state.r
	else
		@. state.r = iter.b - state.r
	end
	# The λ term, exactly as in the unpreconditioned `iterate` above; without it a
	# `CG(; P, λ)` / `CGNR(; P, λ)` solve would return the unregularized minimizer.
	if _has_λ(iter.λ)
		@. state.r -= iter.λ * state.x
	end

	# z = P\r or z = P*r
	if iter.P_is_inverse
		mul!(state.z, iter.P, state.r)
	else
		ldiv!(state.z, iter.P, state.r)
	end

	copyto!(state.p, state.z)

	state.rz = real(dot(vec(state.r), vec(state.z)))
	state.r² = real(dot(vec(state.r), vec(state.r)))
	state.p² = state.rz
	state.curvature = 0

	return state, state
end

"""
	CG_BLAS_THREAD_BYTES

Size in bytes of the iterate from which a CG step runs its vector updates (`dot`, `axpy!`)
under a BLAS grant (`NestedThreading.with_thread_grant`), restoring BLAS's threads when a
caller runs the solve at serial BLAS by default (`NestedThreading.with_thread_default`). A
`Ref{Int}`: `0` picks by backend, `typemax(Int)` never asks.

Level-1 BLAS is memory-bound, so threading it pays only for large vectors: measured on an
AMD EPYC 7352 at 8 threads, serial over threaded was 0.76–1.38x at 8 MiB, 1.13–1.35x at
16 MiB and 1.66x at 64 MiB. That is in isolation. Inside a solve, only MKL keeps the gain,
from about 8 MiB, which is its default. OpenBLAS's workers either spin after each update, taking
cores from the operator that runs next, or are parked and re-created on every step. A 16 MiB
CG iterate granted at every step made a whole solve 1.5x slower (AMD EPYC 7763, 8 threads), so
OpenBLAS is never granted by default. Only the vector updates are granted, never
`mul!(Ap, A, p)`: the operator may run on Julia's own threads, which idle BLAS workers would
compete with.
"""
const CG_BLAS_THREAD_BYTES = Ref(0)

const _MIB = 2^20

# Whether a CG step on `x` should run its vector updates under a BLAS grant. The backend is
# looked up only for an iterate that could pass either default, so small solves never pay.
function _grants_level1(x)
	x isa DenseArray{<:LinearAlgebra.BlasFloat} || return false
	bytes = CG_BLAS_THREAD_BYTES[]
	bytes > 0 && return sizeof(x) >= bytes
	sizeof(x) < 8 * _MIB && return false
	return any(lib -> occursin("mkl", lib.libname), BLAS.get_config().loaded_libs)
end

# Run `f()`, a CG step's vector updates, under a BLAS grant when the iterate is large enough
# for threaded level-1 BLAS to pay; the size is checked before any scope opens.
function _with_level1_threads(f::F, x) where {F}
	_grants_level1(x) || return f()
	return NestedThreading.with_thread_grant(f, typemax(Int); only = (:blas, :mkl))
end

# Whether `pAp = p'Ap`, the curvature along the search direction `p`, is distinguishable from zero.
# Rounding perturbs `A` by about `eps` times its largest eigenvalue, of which the largest
# `p'Ap / p'p` met so far is an estimate (of `P⁻¹A`, with a preconditioner `P`). Below that a step
# `r'r / p'Ap` is noise and as large as it is wrong. `A` may also be an approximation with negative
# eigenvalues, such as a normal operator applied as a convolution. `p = 0`, an exact solution, has no
# curvature either.
function _has_curvature!(state::AbstractCGState, pAp)
	curvature = pAp / state.p²
	state.curvature = max(state.curvature, curvature)
	return curvature > eps(typeof(curvature)) * state.curvature
end

# Ends the iteration, leaving `x` as it is, when `p` has no curvature.
function Base.iterate(iter::AbstractCGIteration, state::CGState)
	# Ap = A*p
	mul!(state.Ap, iter.A, state.p) # compute A*p

	advanced = _with_level1_threads(state.x) do
		# Add regularization term if λ > 0
		if _has_λ(iter.λ)
			@. state.Ap += iter.λ * state.p # add regularization term λp
		end

		# α = (r'r)/(p'Ap)
		pAp = real(dot(vec(state.p), vec(state.Ap))) # compute p'Ap
		_has_curvature!(state, pAp) || return false
		state.α = state.r² / pAp # compute step size α

		# x = x + αp
		axpy!(state.α, state.p, state.x) # update solution x

		# r = r - αAp
		axpy!(-state.α, state.Ap, state.r) # update residual r

		# β = (r'r)/(r_old'r_old)
		r²_new = real(dot(vec(state.r), vec(state.r))) # compute new squared norm of residual
		state.β = r²_new / state.r² # compute conjugate direction parameter β
		state.r² = r²_new # update squared norm of residual
		state.p² = r²_new + state.β^2 * state.p² # r is orthogonal to the previous p

		# p = r + βp
		@. state.p = state.r + state.β * state.p # update search direction p
		return true
	end

	return advanced ? (state, state) : nothing
end

function Base.iterate(iter::AbstractPCGIteration, state::PCGState)
	mul!(state.Ap, iter.A, state.p) # Ap = A*p
	if _has_λ(iter.λ)
		@. state.Ap += iter.λ * state.p # add regularization term λp
	end

	advanced = _with_level1_threads(state.x) do
		pAp = real(dot(vec(state.p), vec(state.Ap)))
		_has_curvature!(state, pAp) || return false
		state.α = state.rz / pAp # α = (r'z)/(p'Ap)

		axpy!(state.α, state.p, state.x) # x = x + αp
		axpy!(-state.α, state.Ap, state.r) # r = r - αAp
		return true
	end
	advanced || return nothing

	# z = P\r or z = P*r depending on P_is_inverse
	if iter.P_is_inverse
		mul!(state.z, iter.P, state.r)
	else
		ldiv!(state.z, iter.P, state.r)
	end

	rz_new = real(dot(vec(state.r), vec(state.z)))
	state.β = rz_new / state.rz # β = (r'z)/(r_old'z_old)
	state.rz = rz_new
	state.p² = rz_new + state.β^2 * state.p² # r is orthogonal to the previous p
	state.r² = real(dot(vec(state.r), vec(state.r))) # r² = r'r

	@. state.p = state.z + state.β * state.p # p = z + βp

	return state, state
end

function default_stopping_criterion(tol, ::AbstractCGIteration, state::AbstractCGState)
	sqrt(state.r²) <= tol
end

default_solution(::AbstractCGIteration, state::AbstractCGState) = state.x
default_iteration_summary(it, ::AbstractCGIteration, state::AbstractCGState) =
	("" => it, "‖b - Ax‖" => sqrt(state.r²))
function default_iteration_summary(it, iter::CGNRIteration, state::AbstractCGState)
	if !_has_λ(iter.λ)
		return ("" => it, "‖Aᴴb - AᴴAx‖" => sqrt(state.r²))
	else
		return ("" => it, "‖Aᴴb - (AᴴA + λI)x‖" => sqrt(state.r²), "λ‖x‖²" => _λ_sqnorm(iter.λ, state.x))
	end
end
function default_iteration_summary(it, iter::PCGNRIteration, state::AbstractCGState)
	if !_has_λ(iter.λ)
		return ("" => it, "‖Aᴴb - AᴴAx‖" => sqrt(state.r²))
	else
		return ("" => it, "‖Aᴴb - (AᴴA + λI)x‖" => sqrt(state.r²), "λ‖x‖²" => _λ_sqnorm(iter.λ, state.x))
	end
end

"""
	CG(; <keyword-arguments>)

Constructs the Conjugate Gradient algorithm.

This algorithm solves linear systems of the form

	Ax = b

where `A` is a symmetric positive definite linear operator.

The returned object has type `IterativeAlgorithm{CGIteration}`.

# Arguments
- `maxit::Int=1000`: maximum number of iterations
- `tol::1e-8`: tolerance for the default stopping criterion
- `stop::Function=(iter, state) -> default_stopping_criterion(tol, iter, state)`: termination condition, `stop(::T, state)` should return `true` when to stop the iteration
- `solution::Function=default_solution`: solution mapping, `solution(::T, state)` should return the identified solution
- `verbose::Bool=false`: whether the algorithm state should be displayed
- `freq::Int=100`: every how many iterations to display the algorithm state. If `freq <= 0`, only the final iteration is displayed.
- `summary::Function=default_iteration_summary`: function to generate iteration summaries, `summary(::Int, iter::T, state)` should return a summary of the iteration state
- `display::Function=default_display`: display function, `display(::Int, ::T, state)` should display a summary of the iteration state
- `kwargs...`: additional keyword arguments for CGIteration

# References
1. Hestenes, M.R. and Stiefel, E., "Methods of conjugate gradients for solving linear systems."
   Journal of Research of the National Bureau of Standards 49.6 (1952): 409-436.
"""
function CG(;
	maxit=nothing,
	tol=nothing,
	stop=nothing,
	solution=default_solution,
	verbose=false,
	freq=100,
	summary=default_iteration_summary,
	display=default_display,
	P=nothing,
	P_is_inverse=false,
	kwargs...,
)
	if isnothing(P)
		return IterativeAlgorithm(CGIteration; termination_parameters(maxit, tol, stop; default_maxit = 1000, default_tol = 1e-8)..., solution, verbose, freq, summary, display, kwargs...)
	else
		return IterativeAlgorithm(PCGIteration; termination_parameters(maxit, tol, stop; default_maxit = 1000, default_tol = 1e-8)..., solution, verbose, freq, summary, display, P, P_is_inverse, kwargs...)
	end
end

"""
	CGNR(; <keyword-arguments>)

Constructs the Conjugate Gradient on the Normal Residuals (CGNR) algorithm.
This algorithm solves linear systems of the form

	Ax = b

where `A` is a (not necessarily square) linear operator.

The returned object has type `IterativeAlgorithm{CGNRIteration}`.

# Arguments
- `maxit::Int=1000`: maximum number of iterations
- `tol::1e-8`: tolerance for the default stopping criterion
- `stop::Function=(iter, state) -> default_stopping_criterion(tol, iter, state)`: termination condition, `stop(::T, state)` should return `true` when to stop the iteration
- `solution::Function=default_solution`: solution mapping, `solution(::T, state)` should return the identified solution
- `verbose::Bool=false`: whether the algorithm state should be displayed
- `freq::Int=100`: every how many iterations to display the algorithm state. If `freq <= 0`, only the final iteration is displayed.
- `summary::Function=default_iteration_summary`: function to generate iteration summaries, `summary(::Int, iter::T, state)` should return a summary of the iteration state
- `display::Function=default_display`: display function, `display(::Int, ::T, state)` should display a summary of the iteration state
- `kwargs...`: additional keyword arguments for CGNRIteration

# References
1. Hestenes, M.R. and Stiefel, E., "Methods of conjugate gradients for solving linear systems."
   Journal of Research of the National Bureau of Standards 49.6 (1952): 409-436.
2. S. F. Ashby, T. A. Manteuffel, and P. E. Saylor, “A Taxonomy for Conjugate Gradient Methods,”
	SIAM Journal on Numerical Analysis, vol. 27, no. 6, pp. 1542–1568, 1990.
"""
function CGNR(;
	maxit=nothing,
	tol=nothing,
	stop=nothing,
	solution=default_solution,
	verbose=false,
	freq=100,
	summary=default_iteration_summary,
	display=default_display,
	kwargs...,
)
	is_preconditioned = (:P in keys(kwargs) && kwargs[:P] !== nothing)
	if !is_preconditioned
		iterType = CGNRIteration
		kwargs = filter(kv -> kv[1] !== :P && kv[1] !== :P_is_inverse, kwargs)
	else
		iterType = PCGNRIteration
	end
	IterativeAlgorithm(iterType; termination_parameters(maxit, tol, stop; default_maxit = 1000, default_tol = 1e-8)..., solution, verbose, freq, summary, display, kwargs...)
end

is_square(A) = size(A, 1) == size(A, 2)

function get_assumptions(::Type{<:AbstractCGIteration})
	return AssumptionGroup(SquaredL2Term(:λ), LeastSquaresTerm(:A => (is_linear, is_square), :b))
end
function get_assumptions(::Type{<:CGNRIteration})
	return AssumptionGroup(SquaredL2Term(:λ), LeastSquaresTerm(:A => (is_linear,), :b, :AHA, :AHb))
end
function get_assumptions(::Type{<:PCGNRIteration})
	return AssumptionGroup(SquaredL2Term(:λ), LeastSquaresTerm(:A => (is_linear,), :b, :AHA, :AHb))
end

# Aliases
const ConjugateGradientIteration = CGIteration
const ConjugateGradient = CG

"""
Solve CG system using existing state
"""
function solve!(iter::AbstractCGIteration, alg::IterativeAlgorithm)
	state = iterate(iter)[1]
	alg.verbose && alg.display(0, iter, state)

	it = 1
	for (st, _) in Iterators.drop(iter, 1)
		alg.verbose && it % alg.freq == 0 && alg.display(it, alg, st)
		alg.stop(iter, st) && break
		it += 1
	end

	return iter.x
end
