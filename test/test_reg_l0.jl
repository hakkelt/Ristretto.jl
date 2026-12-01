using TestItems

@testitem "L0Image regularization" tags = [:regularization] setup = [RegTestSetup, ProxOf] begin
    @testset "Constructor" begin
        reg = L0Image(threshold = 0.5)
        @test reg.threshold == 0.5
        @test reg.count === nothing
        @test L0Image(count = 10).count == 10
        @test_throws ArgumentError L0Image()
        @test_throws ArgumentError L0Image(threshold = 0.5, count = 10)
        @test_throws ArgumentError L0Image(threshold = -0.5)
        @test_throws ArgumentError L0Image(count = 0)
    end

    @testset "get_operator" begin
        x = randn(8, 8)
        @test get_operator(L0Image(threshold = 0.5), x; threaded = false) isa Eye
        named = NamedDimsArray{(:x, :y)}(randn(8, 8))
        @test get_operator(L0Image(threshold = 0.5), named; threaded = false) isa Ristretto.NamedDimsOp
    end

    @testset "calculate counts non-zeros (threshold form)" begin
        x = zeros(4, 4)
        x[1, 1] = 1.0
        x[2, 3] = -2.0
        @test Ristretto.calculate(L0Image(threshold = 0.5), x) ≈ 1.0
    end

    @testset "calculate is the indicator of the sparsity ball (count form)" begin
        x = zeros(4, 4)
        x[1:3] .= 1.0
        @test Ristretto.calculate(L0Image(count = 3), x) == 0
        @test Ristretto.calculate(L0Image(count = 2), x) == Inf
    end

    @testset "the prox keeps large coefficients untouched (threshold form)" for λ in (0.05, 0.5)
        x = randn(ComplexF64, 8, 8, 2)
        γ = 0.8
        y, _ = prox_of(L0Image(threshold = λ), x, γ)
        threshold = sqrt(2 * γ * λ)
        kept = abs.(x) .> threshold
        # Hard thresholding, unlike soft thresholding, does not shrink what it keeps.
        @test y[kept] == x[kept]
        @test all(iszero, y[.!kept])
    end

    @testset "the prox keeps the k largest coefficients (count form)" begin
        x = randn(ComplexF64, 8, 8)
        k = 12
        y, _ = prox_of(L0Image(count = k), x)
        @test count(!iszero, y) == k
        kept = findall(!iszero, vec(y))
        @test vec(y)[kept] == vec(x)[kept]
        # everything dropped must be no larger than everything kept
        dropped = setdiff(eachindex(vec(x)), kept)
        @test maximum(abs, vec(x)[dropped]) <= minimum(abs, vec(x)[kept])
    end

    @testset "get_affected_dims" begin
        @test Ristretto.get_affected_dims(L0Image(threshold = 0.5), 1:4) == ()
        @test Ristretto.get_affected_dims(L0Image(count = 4), (:x, :y, :slice)) ==
            (:x, :y, :slice)
    end

    @testset "scale_regularization" begin
        # ‖·‖₀ is homogeneous of degree 0, so λ picks up factor², unlike the ℓ₁ terms.
        reg = Ristretto.scale_regularization(L0Image(threshold = 0.2), 3.0)
        @test reg.threshold ≈ 1.8

        # The same invariant every term must satisfy: on an image scaled by `factor`, the scaled term
        # equals `factor²` times the original term, matching how the data term scales.
        x = randn(6, 6)
        @test Ristretto.calculate(reg, x .* 3.0) ≈
            3.0^2 * Ristretto.calculate(L0Image(threshold = 0.2), x)

        # The count form is scale-invariant: no-op.
        count_reg = L0Image(count = 7)
        @test Ristretto.scale_regularization(count_reg, 3.0) === count_reg
    end
end

@testitem "L0Wavelet regularization" tags = [:regularization, :wavelet] setup = [RegTestSetup, ProxOf] begin
    @testset "Constructor" begin
        @test L0Wavelet(threshold = 0.5; levels = 3, dims = 2).levels == 3
        @test_throws ArgumentError L0Wavelet(; dims = 2)
        @test_throws ArgumentError L0Wavelet(threshold = 0.5, count = 10; dims = 2)
        @test_throws ArgumentError L0Wavelet(; dims = 3)
    end

    @testset "get_operator" begin
        x = randn(8, 8)
        op = get_operator(L0Wavelet(threshold = 0.5; dims = 2), x; threaded = false)
        @test size(op, 2) == size(x)
    end

    @testset "get_affected_dims" begin
        @test Ristretto.get_affected_dims(
            L0Wavelet(threshold = 0.5; dims = 2), (:x, :y, :time)
        ) == (:x, :y)
        @test Ristretto.get_affected_dims(
            L0Wavelet(threshold = 0.5; dims = 3), 1:4
        ) == (1, 2, 3)
        # The count form couples the whole array, regardless of domain, so it blocks task splitting
        # over every dimension, not just the ones the wavelet transform touches.
        @test Ristretto.get_affected_dims(
            L0Wavelet(count = 4; dims = 2), (:x, :y, :time)
        ) == (:x, :y, :time)
    end

    @testset "scale_regularization is a no-op for the count form" begin
        reg = L0Wavelet(count = 7; dims = 2)
        @test Ristretto.scale_regularization(reg, 3.0) === reg
    end

    @testset "scale_regularization scales the threshold by factor² and keeps the transform" begin
        reg = Ristretto.scale_regularization(L0Wavelet(threshold = 0.2; wavelet = WT.haar, levels = 3, dims = 2), 3.0)
        @test reg.threshold ≈ 1.8
        @test reg.count === nothing
        @test (reg.wavelet, reg.levels, reg.dims) == (WT.haar, 3, 2)
    end

    @testset "calculate counts non-zero wavelet coefficients (threshold form)" begin
        # A constant image has no Haar detail coefficients, so at two levels only the 4×4
        # approximation coefficients of a 16×16 image are non-zero.
        x = fill(2.0, 16, 16)
        reg = L0Wavelet(threshold = 0.3; wavelet = WT.haar, levels = 2, dims = 2)
        @test count(!iszero, get_operator(reg, x; threaded = false) * x) == 16
        @test Ristretto.calculate(reg, x) ≈ 0.3 * 16
    end

    @testset "calculate is the indicator of the sparsity ball (count form)" begin
        x = fill(2.0, 16, 16)
        @test Ristretto.calculate(L0Wavelet(count = 16; wavelet = WT.haar, levels = 2, dims = 2), x) == 0
        @test Ristretto.calculate(L0Wavelet(count = 15; wavelet = WT.haar, levels = 2, dims = 2), x) == Inf
    end

    @testset "the prox hard-thresholds the wavelet coefficients (threshold form)" for T in (Float64, ComplexF64)
        x = randn(T, 16, 16)
        λ, γ = 0.3, 0.8
        reg = L0Wavelet(threshold = λ; dims = 2)
        c = get_operator(reg, x; threaded = false) * x
        y, _ = prox_of(reg, c, γ)
        kept = abs.(c) .> sqrt(2 * γ * λ)
        @test any(kept) && !all(kept)
        @test y[kept] == c[kept]
        @test all(iszero, y[.!kept])
    end

    @testset "the prox keeps the k largest wavelet coefficients (count form)" begin
        x = randn(ComplexF64, 16, 16)
        k = 12
        reg = L0Wavelet(count = k; dims = 2)
        C = get_operator(reg, x; threaded = false) * x
        Y, _ = prox_of(reg, C, 1.0)
        c, y = vec(C), vec(Y)
        kept = findall(!iszero, y)
        @test length(kept) == k
        @test y[kept] == c[kept]
        @test maximum(abs, c[setdiff(eachindex(c), kept)]) <= minimum(abs, c[kept])
    end
end
