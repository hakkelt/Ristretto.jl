using IterativeSolvers: IterativeSolvers
using LinearAlgebra
using Random

@testset "cg" begin
    rng = MersenneTwister(0)
    for T in (Float64, ComplexF64), rhs in ((20,), (20, 3))
        B = randn(rng, T, 20, 20)
        A = B' * B + I
        b = randn(rng, T, rhs...)
        x0 = randn(rng, T, rhs...)

        # The default tolerance bounds the relative residual by sqrt(eps); the error of the
        # solution is at most cond(A) times that.
        @test ProximalOperators.cg(A, b) ≈ A \ b rtol = 1e-5
        # Same stopping rule and default tolerances as `IterativeSolvers.cg!`: with an early
        # `maxiter` and with the defaults, both return the same iterate.
        for kwargs in ((;), (; maxiter = 3), (; reltol = 1e-3), (; abstol = 1e-2, reltol = 0))
            x = ProximalOperators.cg!(copy(x0), A, b; kwargs...)
            x_ref = IterativeSolvers.cg!(copy(x0), A, b; kwargs...)
            @test x ≈ x_ref rtol = 1e-10
        end

        op = ProximalOperators.ScaleShift(T(2), A, T(1 / 3))
        # In floating point, CG needs more than the `maxiter = n` default to converge from `x0`.
        x = ProximalOperators.cg!(copy(x0), op, b; maxiter = 200)
        @test x ≈ (2A + I / 3) \ b rtol = 1e-5
        @test x == IterativeSolvers.cg!(copy(x0), op, b; maxiter = 200)
    end

    # A system that is already solved takes no step.
    A = Matrix(2.0I, 4, 4)
    x = [1.0, 2.0, 3.0, 4.0]
    @test ProximalOperators.cg!(copy(x), A, A * x) == x
end

@testset "Loading does not load SparseArrays" begin
    code = "using ProximalOperators; " *
        "print(any(m -> nameof(m) === :SparseArrays, values(Base.loaded_modules)))"
    cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $code`
    @test read(cmd, String) == "false"
end
