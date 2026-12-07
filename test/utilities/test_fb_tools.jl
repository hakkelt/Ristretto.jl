using Test
using LinearAlgebra
using Random
using ProximalCore
using ProximalCore: Zero, gradient
using ProximalAlgorithms
using ProximalOperators: Quadratic
import ProximalAlgorithms: value_and_gradient, value_and_gradient!

function value_and_gradient(f::Quadratic, x)
    y, fx = gradient(f, x)
    return fx, y
end

# ½‖Ax - b‖² evaluated as ½xᴴAᴴAx - Re⟨Aᴴb, x⟩ + ½‖b‖²: near the solution its value is a small
# difference of large terms, as for a least-squares term folded into its normal operator.
struct ExpandedLeastSquares{M,V,R}
    AHA::M
    AHb::V
    c::R
end
ProximalCore.is_convex(::Type{<:ExpandedLeastSquares}) = true
ProximalCore.is_smooth(::Type{<:ExpandedLeastSquares}) = true
function value_and_gradient!(grad, f::ExpandedLeastSquares, x)
    mul!(grad, f.AHA, x)
    value = real(dot(x, grad)) / 2 - real(dot(f.AHb, x)) + f.c
    grad .-= f.AHb
    return value
end
function value_and_gradient(f::ExpandedLeastSquares, x)
    grad = similar(x)
    return value_and_gradient!(grad, f, x), grad
end

@testset "Lipschitz constant estimation" for R in [Float32, Float64]

    sv = R[0.01, 1.0, 1.0, 1.0, 100.0]
    n = length(sv)
    U, _ = qr(randn(R, n, n))
    Q = U * Diagonal(sv) * U'
    q = randn(R, n)

    f = Quadratic(Q, q)
    Lf = maximum(sv)
    g = Zero()

    for _ = 1:100
        x = randn(R, n)
        Lest = @inferred ProximalAlgorithms.lower_bound_smoothness_constant(f, I, x)
        @test typeof(Lest) == R
        @test Lest <= Lf
    end

    x = randn(n)
    Lest = @inferred ProximalAlgorithms.lower_bound_smoothness_constant(f, I, x)
    alpha = R(0.5)
    gamma_init = 10 / Lest
    gamma = gamma_init

    for _ = 1:100
        x = randn(n)
        new_gamma, = @inferred ProximalAlgorithms.backtrack_stepsize!(
            gamma,
            f,
            I,
            g,
            x,
            alpha = alpha,
        )
        @test new_gamma <= gamma
        gamma = new_gamma
    end

    @test gamma < gamma_init

end

@testset "Backtracking where values are rounding noise" for T in [ComplexF32, ComplexF64]
    R = real(T)
    rng_state = copy(Random.default_rng())
    Random.seed!(1)
    m, n = 400, 200
    A = randn(ComplexF64, m, n) ./ sqrt(m)
    x_true = zeros(ComplexF64, n)
    x_true[1:20] .= 100 .* randn(ComplexF64, 20)
    b = T.(A * x_true .+ 0.01 .* randn(ComplexF64, m))
    A = T.(A)
    copy!(Random.default_rng(), rng_state)
    f = ExpandedLeastSquares(A' * A, A' * b, real(dot(b, b)) / 2)
    Lf = opnorm(A)^2

    # A step that a test on values rejects for every γ in Float32, from the least-squares solution.
    x = (A' * A) \ (A' * b)
    gamma = R(0.9) / Lf
    new_gamma, = ProximalAlgorithms.backtrack_stepsize!(gamma, f, I, Zero(), x)
    @test new_gamma == gamma

    # FISTA without Lf keeps its stepsize within a factor four of 1/Lf (one halving below the
    # factor two the gradient test may cost on a quadratic) and reaches the solution.
    iter = ProximalAlgorithms.FastForwardBackwardIteration(; x0 = zeros(T, n), f, g = Zero())
    gammas = R[]
    z = nothing
    for (k, state) in enumerate(iter)
        push!(gammas, state.gamma)
        z = state.z
        k == 500 && break
    end
    @test minimum(gammas) >= R(0.25) / Lf
    @test norm(z - x) <= R(1e-3) * norm(x)
end

@testset "Backtracking with values in a wider type than the iterate" begin
    # A Float64 least-squares term on Float32 data: the values come back in Float32, and a step
    # that is exact for the quadratic is accepted as it is.
    Random.seed!(2)
    A = randn(16, 8)
    b = randn(16)
    f = ExpandedLeastSquares(A' * A, A' * b, dot(b, b) / 2)
    x = randn(Float32, 8)
    gamma = Float32(0.9 / opnorm(A)^2)
    result = ProximalAlgorithms.backtrack_stepsize!(gamma, f, I, Zero(), x)
    @test result isa NTuple{4, Float32}
    @test result[1] == gamma
end
