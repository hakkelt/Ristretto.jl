using Test
using LinearAlgebra
using ProximalAlgorithms
using Random

@testset "CG" begin
    @testset "Real inputs" begin
        n = 100
        A = rand(n,n)
        A = A'A + I  # Make SPD
        b = rand(n)
        x0 = zeros(n)
        
        # Test basic CG
        cg = ProximalAlgorithms.CG(x0=x0, A=A, b=b)
        x, it = cg()
        @test norm(A*x - b) < 1e-6
        
        # Test with preconditioner
        P = Diagonal(diag(A))  # Jacobi preconditioner
        pcg = ProximalAlgorithms.CG(x0=x0, A=A, b=b, P=P)
        x, it = pcg()
        @test norm(A*x - b) < 1e-6
    end
    
    # A caller may hand the state's own iterate in as `x0` to warm-start in place, as ADMM's
    # x-update does; the reset then leaves it where it is instead of copying it onto itself.
    @testset "x0 is the state's own iterate" begin
        n = 50
        A = rand(n, n)
        A = A'A + I
        b = rand(n)
        for P in (nothing, Diagonal(diag(A)))
            state = isnothing(P) ? ProximalAlgorithms.CGState(zeros(n), b) : ProximalAlgorithms.PCGState(zeros(n), b)
            state.x .= 1.0
            kw = isnothing(P) ? (;) : (; P)
            x, _ = ProximalAlgorithms.CG(; x0 = state.x, A, b, state, kw...)()
            @test x === state.x
            @test norm(A * x - b) < 1e-6
        end
    end

    @testset "Complex inputs" begin
        n = 100
        A = rand(ComplexF64, n,n)
        A = A'A + I  # Make SPD
        b = rand(ComplexF64, n)
        x0 = zeros(ComplexF64, n)
        
        cg = ProximalAlgorithms.CG(x0=x0, A=A, b=b)
        x, it = cg()
        @test norm(A*x - b) < 1e-6
    end
    
    @testset "Custom operator" begin
        # Define simple operator that implements mul!
        struct DiagonalOperator{T}
            diag::Vector{T}
        end
        
        function LinearAlgebra.mul!(y, A::DiagonalOperator, x)
            y .= A.diag .* x
            return y
        end

        function Base.:*(A::DiagonalOperator, x)
            return A.diag .* x
        end
        
        n = 100
        d = rand(n) .+ 1  # Ensure positive diagonal
        A = DiagonalOperator(d)
        b = rand(n)
        x0 = zeros(n)
        
        cg = ProximalAlgorithms.CG(x0=x0, A=A, b=b)
        x, it = cg()
        @test norm(d .* x - b) < 1e-6
    end
    
    @testset "Ridge regression" begin
        n = 100
        A = rand(n, n)
        A = A'A + I  # Make SPD
        b = rand(n)
        x0 = zeros(n)
        λ = 0.1  # Regularization parameter

        # Test ridge regression with CG
        cg = ProximalAlgorithms.CG(x0=x0, A=A, b=b, λ=λ)
        x, it = cg()
        @test norm(A * x - b)^2 + λ * norm(x)^2 < norm(A * x0 - b)^2 + λ * norm(x0)^2

        # Test ridge regression with complex inputs
        A = rand(ComplexF64, n, n)
        A = A'A + I  # Make SPD
        b = rand(ComplexF64, n)
        x0 = zeros(ComplexF64, n)

        cg = ProximalAlgorithms.CG(x0=x0, A=A, b=b, λ=λ)
        x, it = cg()
        @test norm(A * x - b)^2 + λ * norm(x)^2 < norm(A * x0 - b)^2 + λ * norm(x0)^2
    end

    @testset "Preconditioned ridge regression" begin
        # The preconditioned iteration includes the λ term in both the residual and the
        # matrix-vector product: with and without `P` the solve lands on `(A + λI) \ b`.
        n = 60
        A = rand(n, n)
        A = A'A + I
        b = rand(n)
        x0 = zeros(n)
        λ = 0.7
        expected = (A + λ * I) \ b

        x_plain, _ = ProximalAlgorithms.CG(x0 = x0, A = A, b = b, λ = λ, maxit = 500)()
        @test norm(x_plain - expected) / norm(expected) < 1.0e-6

        P = Diagonal(diag(A) .+ λ)
        x_pre, _ = ProximalAlgorithms.CG(x0 = x0, A = A, b = b, P = P, λ = λ, maxit = 500)()
        @test norm(x_pre - expected) / norm(expected) < 1.0e-6
    end

    @testset "PCGNR with a normal operator of a different type" begin
        # `PCGNRIteration` stores `A'A` and `A'b`, so its type parameters must name those, not
        # the un-composed `A` and the measurement `b`. Naming them after the arguments made
        # every operator whose normal form has a different type fail to `convert`; an
        # `UpperTriangular` is the smallest example (`A'A` is a dense `Matrix`).
        n = 40
        A = UpperTriangular(rand(n, n) + n * I)
        b = rand(n)
        x0 = zeros(n)
        expected = (A'A) \ (A'b)

        x, _ = ProximalAlgorithms.CGNR(x0 = x0, A = A, b = b, P = Diagonal(ones(n)), maxit = 500)()
        @test norm(x - expected) / norm(expected) < 1.0e-6
    end

    @testset "Per-element λ" begin
        # An array λ weights each unknown: CG solves (A + diag(λ)) x = b and CGNR
        # (AᴴA + diag(λ)) x = Aᴴb.
        n = 40
        A = rand(n, n)
        A = A'A + I
        b = rand(n)
        λ = rand(n)
        x, _ = ProximalAlgorithms.CG(x0 = zeros(n), A = A, b = b, λ = λ, maxit = 500)()
        @test x ≈ (A + Diagonal(λ)) \ b rtol = 1.0e-6
        B = rand(ComplexF64, 2n, n)
        c = rand(ComplexF64, 2n)
        x, _ = ProximalAlgorithms.CGNR(x0 = zeros(ComplexF64, n), A = B, b = c, λ = λ, maxit = 500)()
        @test x ≈ (B'B + Diagonal(λ)) \ (B'c) rtol = 1.0e-6
        @test ProximalAlgorithms.CG(x0 = zeros(n), A = A, b = b, λ = zeros(n), maxit = 500)()[1] ≈ A \ b rtol = 1.0e-6
        # The same systems with a Jacobi preconditioner.
        P = Diagonal(diag(A) .+ λ)
        x, _ = ProximalAlgorithms.CG(x0 = zeros(n), A = A, b = b, λ = λ, P = P, maxit = 500)()
        @test x ≈ (A + Diagonal(λ)) \ b rtol = 1.0e-6
        P = Diagonal(real.(diag(B'B)) .+ λ)
        x, _ = ProximalAlgorithms.CGNR(x0 = zeros(ComplexF64, n), A = B, b = c, λ = λ, P = P, maxit = 500)()
        @test x ≈ (B'B + Diagonal(λ)) \ (B'c) rtol = 1.0e-6
    end

    @testset "Directions without positive curvature" begin
        PA = ProximalAlgorithms
        never = (iter, state) -> false
        for P in (nothing, Diagonal([1.0, 2.0, 1.0])), T in (Float64, ComplexF64)
            # b lies in the span of the first two eigenvectors up to a small part along the
            # third, whose eigenvalue is negative or zero to working precision: the solve must
            # not run off along it.
            for λ₃ in (-1.0e-3, 0.0, 1.0e-17)
                A = Diagonal([4.0, 1.0, λ₃])
                b = T[4, 1, 1.0e-6]
                x, it = PA.CG(; x0 = zeros(T, 3), A, b, P, maxit = 1000, stop = never)()
                @test it < 10
                @test norm(x - [1, 1, 0]) < 0.1
            end

            # An ill-conditioned but definite system is still solved.
            A = Diagonal([1.0, 1.0e-6, 1.0e-12])
            b = T[1, 1.0e-6, 1.0e-12]
            x, _ = PA.CG(; x0 = zeros(T, 3), A, b, P, maxit = 1000, stop = never)()
            @test x ≈ ones(3) rtol = 1.0e-3

            # The first direction already has negative curvature: the initial point is returned.
            x, it = PA.CG(; x0 = ones(T, 3), A = -Diagonal(ones(3)), b = zeros(T, 3), P, stop = never)()
            @test x == ones(T, 3)
            @test it == 1

            # Starting at the solution, with a stopping rule that never holds.
            x, _ = PA.CG(; x0 = T[1, 2, 3], A = Diagonal(ones(3)), b = T[1, 2, 3], P, stop = never)()
            @test x == [1, 2, 3]
        end
    end

    @testset "Level-1 BLAS grant" begin
        NT = ProximalAlgorithms.NestedThreading
        PA = ProximalAlgorithms
        n = 100
        A = rand(n, n)
        A = A'A + I
        b = rand(n)
        x0 = zeros(n)
        reference, _ = PA.CG(x0 = x0, A = A, b = b)()

        blas = BLAS.get_num_threads()
        old = PA.CG_BLAS_THREAD_BYTES[]
        try
            # Defaults: nothing this small is granted, non-BLAS storage never is, and a large
            # iterate only on MKL.
            @test !PA._grants_level1(x0)
            @test !PA._grants_level1(zeros(BigFloat, 2^21))
            mkl = any(lib -> occursin("mkl", lib.libname), BLAS.get_config().loaded_libs)
            @test PA._grants_level1(zeros(2^21)) == mkl
            PA.CG_BLAS_THREAD_BYTES[] = sizeof(x0)
            @test PA._grants_level1(x0)
            @test !PA._grants_level1(zeros(n - 1))

            # The grant restores BLAS's own count inside a serial default, and the solve,
            # with and without a preconditioner, computes the same thing through it.
            NT.with_thread_default(1; only = (:blas,)) do
                observed = PA._with_level1_threads(BLAS.get_num_threads, x0)
                @test observed == blas
                x, _ = PA.CG(x0 = x0, A = A, b = b)()
                @test x ≈ reference
                x, _ = PA.CG(x0 = x0, A = A, b = b, P = Diagonal(diag(A)))()
                @test norm(A * x - b) < 1e-6
                @test BLAS.get_num_threads() == 1
            end
            @test BLAS.get_num_threads() == blas
        finally
            PA.CG_BLAS_THREAD_BYTES[] = old
        end
    end

    @testset "CGNR with a caller-supplied AᴴA" begin
        Random.seed!(0)
        A = randn(ComplexF64, 80, 50)
        b = rand(ComplexF64, 80)
        x0 = zeros(ComplexF64, 50)
        AHA = A' * A
        @test ProximalAlgorithms.CGNRIteration(; x0, A, b, AHA).A === AHA

        x, it = ProximalAlgorithms.CGNR(; x0, A, b, maxit = 100, tol = 0.0)()
        x_aha, it_aha = ProximalAlgorithms.CGNR(; x0, A, b, AHA, maxit = 100, tol = 0.0)()
        @test x_aha == x
        @test it_aha == it
        @test norm(A' * (A * x - b)) < 1e-6 * norm(A' * b)

        P = Diagonal(diag(AHA))
        xp, _ = ProximalAlgorithms.CGNR(; x0, A, b, P, maxit = 100, tol = 0.0)()
        xp_aha, _ = ProximalAlgorithms.CGNR(; x0, A, b, AHA, P, maxit = 100, tol = 0.0)()
        @test ProximalAlgorithms.PCGNRIteration(; x0, A, b, AHA, P).A === AHA
        @test xp_aha == xp
        @test xp ≈ x
    end

    @testset "CGNR with a caller-supplied Aᴴb" begin
        Random.seed!(0)
        A = randn(ComplexF64, 80, 50)
        b = rand(ComplexF64, 80)
        x0 = zeros(ComplexF64, 50)
        AHb = A' * b
        @test ProximalAlgorithms.CGNRIteration(; x0, A, b, AHb).b === AHb

        x, it = ProximalAlgorithms.CGNR(; x0, A, b, maxit = 100, tol = 0.0)()
        x_ahb, it_ahb = ProximalAlgorithms.CGNR(; x0, A, b, AHb, maxit = 100, tol = 0.0)()
        @test x_ahb == x
        @test it_ahb == it
        # The supplied vector is the right-hand side actually solved for, not `A' * b`.
        x_zero, _ = ProximalAlgorithms.CGNR(; x0, A, b, AHb = zero(AHb), maxit = 100, tol = 0.0)()
        @test iszero(x_zero)

        P = Diagonal(diag(A' * A))
        xp, _ = ProximalAlgorithms.CGNR(; x0, A, b, P, maxit = 100, tol = 0.0)()
        xp_ahb, _ = ProximalAlgorithms.CGNR(; x0, A, b, AHb, P, maxit = 100, tol = 0.0)()
        @test ProximalAlgorithms.PCGNRIteration(; x0, A, b, AHb, P).b === AHb
        @test xp_ahb == xp
    end
end
