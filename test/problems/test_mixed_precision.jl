using LinearAlgebra
using Random
using Test

using ProximalOperators: ProximalOperators, NormL1, SqrNormL2, PrecomposeDiagonal
using ProximalAlgorithms

# ProximalOperators' functions provide `gradient!`; the algorithms ask for these two.
ProximalAlgorithms.value_and_gradient!(grad, f::PrecomposeDiagonal, x) = ProximalOperators.gradient!(grad, f, x)
function ProximalAlgorithms.value_and_gradient(f::PrecomposeDiagonal, x)
    grad = similar(x)
    return ProximalOperators.gradient!(grad, f, x), grad
end

# A Float64 scale and weight on Float32 data: f and g evaluate in Float64, the iterate stays Float32.
@testset "Float64-valued terms on Float32 data: $name" for (name, alg) in [
        "ForwardBackward" => ProximalAlgorithms.ForwardBackward(maxit = 50),
        "FastForwardBackward" => ProximalAlgorithms.FastForwardBackward(maxit = 50),
        "POGM" => ProximalAlgorithms.POGM(maxit = 50),
        "PANOC" => ProximalAlgorithms.PANOC(maxit = 50),
        "PANOCplus" => ProximalAlgorithms.PANOCplus(maxit = 50),
        "ZeroFPR" => ProximalAlgorithms.ZeroFPR(maxit = 50),
    ]
    rng = Xoshiro(3)
    b = randn(rng, ComplexF32, 8, 8)
    f = PrecomposeDiagonal(SqrNormL2(), 1.0, -b)
    g = NormL1(0.1)
    @test f(b) isa Float64

    for Lf in (1.0, nothing)
        x, _ = alg(x0 = zeros(ComplexF32, 8, 8), f = f, g = g, Lf = Lf)
        @test x isa Matrix{ComplexF32}
        # The solution of ½‖x - b‖² + 0.1‖x‖₁ is the soft threshold of b.
        @test x ≈ b .* max.(0, 1 .- 0.1f0 ./ abs.(b)) rtol = 1.0e-3
    end
end
