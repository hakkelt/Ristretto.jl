using Test
using LinearAlgebra
using Random
using ProximalAlgorithms
using ProximalAlgorithms: NestedThreading

@testset "Chunked vector updates" begin
    PA = ProximalAlgorithms
    rng = Xoshiro(7)
    threshold = PA.VECTOR_THREADING_LENGTH[]
    try
        # Small vectors that still span several chunks, with a partial last chunk.
        PA.VECTOR_THREADING_LENGTH[] = 1
        n = 3 * PA._VECTOR_CHUNK + 17
        for T in (Float64, ComplexF32)
            x = randn(rng, T, n)
            y = randn(rng, T, n)

            d = PA._real_dot(x, y; threaded = true)
            @test d === PA._real_dot(x, y; threaded = false)
            @test d ≈ real(dot(x, y))
            @test NestedThreading.with_threads_disabled(() -> PA._real_dot(x, y; threaded = true)) === d

            nx = PA._norm2(x; threaded = true)
            @test nx === PA._norm2(x; threaded = false)
            @test nx ≈ norm(x)
            @test PA._norm2(zero(x); threaded = true) == 0
            # A sum of squares that overflows takes the rescaling `norm`.
            big = fill(T(floatmax(real(T)) / 4), n)
            @test PA._norm2(big; threaded = true) ≈ norm(big)

            a = T(0.3)
            y1 = copy(y)
            @test PA._axpy!(a, x, y1; threaded = true) === y1
            @test y1 ≈ y .+ a .* x

            # The output may be one of the inputs.
            p = copy(y)
            PA._map!((r, p) -> r + a * p, p, x, p; threaded = true)
            @test p ≈ x .+ a .* y
            q = similar(y)
            @test PA._map!(-, q, x, y; threaded = false) === q
            @test q == x .- y
        end

        # Matrices are processed as their vectors; mismatched lengths and non-`Array` inputs take
        # the serial forms.
        X = randn(rng, ComplexF32, 300, 200)
        Y = randn(rng, ComplexF32, 300, 200)
        @test PA._real_dot(X, Y; threaded = true) ≈ real(dot(X, Y))
        v = view(randn(rng, 2n), 1:2:2n)
        w = randn(rng, n)
        @test PA._real_dot(v, w; threaded = true) == dot(v, w)
        @test PA._norm2(v; threaded = true) == norm(v)
        # Inputs of different shapes take the broadcast, which rejects them.
        @test_throws DimensionMismatch PA._map!(+, zeros(n), zeros(n), zeros(1, n); threaded = true)
        # A sum of squares in the subnormal range takes the rescaling `norm`.
        tiny = fill(1.0f-22, n)
        @test PA._norm2(tiny; threaded = true) ≈ norm(tiny)
        # Empty inputs, chunked once the threshold is 0, reduce to zero.
        PA.VECTOR_THREADING_LENGTH[] = 0
        @test PA._real_dot(Float64[], Float64[]; threaded = true) == 0
        @test PA._norm2(ComplexF32[]; threaded = true) == 0
        # The chunk loop runs on no more tasks than the enclosing thread budget allows.
        @test NestedThreading.with_threads_disabled(PA._julia_thread_budget) == 1
        @test NestedThreading.with_thread_limit(PA._julia_thread_budget, 2) == min(2, Threads.nthreads())
    finally
        PA.VECTOR_THREADING_LENGTH[] = threshold
    end
end

@testset "CG gives the same iterates with and without threads" begin
    PA = ProximalAlgorithms
    threshold = PA.VECTOR_THREADING_LENGTH[]
    try
        PA.VECTOR_THREADING_LENGTH[] = 1
        rng = Xoshiro(3)
        n = 2 * PA._VECTOR_CHUNK + 5
        A = Diagonal(1 .+ rand(rng, n))
        b = randn(rng, n)
        solve(threaded) = CG(; x0 = zeros(n), A, b, maxit = 20, threaded)()[1]
        x = solve(true)
        @test x == solve(false)
        @test norm(A * x - b) <= 1.0e-6 * norm(b)
        P = Diagonal(collect(diag(A)))
        xp = CG(; x0 = zeros(n), A, b, P, maxit = 5, threaded = true)()[1]
        @test norm(A * xp - b) <= 1.0e-6 * norm(b)
    finally
        PA.VECTOR_THREADING_LENGTH[] = threshold
    end
end
