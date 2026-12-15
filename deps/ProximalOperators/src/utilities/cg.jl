# Conjugate gradients, for the proximal steps that solve a linear system iteratively

"""
    cg!(x, A, b; abstol, reltol, maxiter)

Solve `A * x = b` by conjugate gradients, for a Hermitian positive definite `A` that `mul!`
accepts, starting from the value `x` holds. The iteration stops once the norm of the residual is
at most `max(reltol * norm(b - A * x₀), abstol)`, or after `maxiter` iterations. `x` and `b` may
be arrays of any shape that `A` maps between; norms and inner products are taken over all their
entries.
"""
function cg!(
    x, A, b;
    abstol::Real = zero(real(eltype(b))),
    reltol::Real = sqrt(eps(real(eltype(b)))),
    maxiter::Integer = size(A, 2),
)
    r = similar(x)
    mul!(r, A, x)
    r .= b .- r
    residual = norm(r)
    tolerance = max(reltol * residual, abstol)
    u = zero(x) # search direction
    c = similar(x) # A * u
    ρ_prev = one(residual)
    iteration = 0
    while residual > tolerance && iteration < maxiter
        ρ = residual^2
        β = ρ / ρ_prev
        u .= r .+ β .* u
        mul!(c, A, u)
        α = ρ / dot(u, c)
        x .+= α .* u
        r .-= α .* c
        ρ_prev = ρ
        residual = norm(r)
        iteration += 1
    end
    return x
end

"""
    cg(A, b; kwargs...)

Solve `A * x = b` by conjugate gradients starting from zero; see [`cg!`](@ref).
"""
function cg(A, b; kwargs...)
    T = typeof(one(eltype(b)) / one(eltype(A)))
    x = fill!(similar(b, T), zero(T))
    return cg!(x, A, b; kwargs...)
end
