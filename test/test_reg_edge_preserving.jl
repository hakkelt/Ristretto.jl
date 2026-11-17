using TestItems

@testitem "EdgePreservingRoughness regularization" tags = [:regularization] setup = [RegTestSetup, ProxOf] begin
    using Test
    using LinearAlgebra
    using Ristretto
    using Ristretto: get_operator, calculate, materialize, get_affected_dims, scale_regularization
    using Ristretto.AbstractOperators
    using NamedDims

    huber(t, λ, δ) = abs(t) <= δ ? λ * abs(t)^2 / (2δ) : λ * (abs(t) - δ / 2)

    @testset "Constructor" begin
        reg = EdgePreservingRoughness2D(0.1; δ = 0.05)
        @test reg.λ == 0.1
        @test reg.δ == 0.05
        @test EdgePreservingRoughness2D(0.1).δ == 0.01
        @test_throws ArgumentError EdgePreservingRoughness2D(-0.1)
        @test_throws ArgumentError EdgePreservingRoughness2D(0.1; δ = 0)
        @test_throws ArgumentError EdgePreservingRoughness3D(0.1; δ = -1)
    end

    @testset "get_operator is the gradient operator" for threaded in [false, true]
        x = randn(6, 6)
        @test get_operator(EdgePreservingRoughness2D(0.1), x; threaded) * x ≈
            get_operator(TotalVariation(0.1; dims = 2), x; threaded) * x
        x3 = randn(4, 4, 4)
        @test get_operator(EdgePreservingRoughness3D(0.1), x3; threaded) * x3 ≈
            get_operator(TotalVariation(0.1; dims = 3), x3; threaded) * x3
    end

    @testset "calculate is the Huber potential of every difference" begin
        x = randn(6, 6)
        λ, δ = 0.3, 0.4
        gradient = get_operator(EdgePreservingRoughness2D(λ), x; threaded = false) * x
        expected = sum(t -> huber(t, λ, δ), gradient)
        @test Ristretto.calculate(EdgePreservingRoughness2D(λ; δ), x) ≈ expected
    end

    @testset "δ interpolates between L2Image-like and TV-like behaviour" begin
        x = randn(6, 6)
        λ = 0.5
        gradient = get_operator(EdgePreservingRoughness2D(λ), x; threaded = false) * x

        # δ → 0: λ ∑|∂x| − λδ/2 per element, i.e. anisotropic total variation
        tiny = 1.0e-8
        anisotropic_tv = λ * sum(abs, gradient)
        @test Ristretto.calculate(EdgePreservingRoughness2D(λ; δ = tiny), x) ≈
            anisotropic_tv rtol = 1.0e-6

        # δ → ∞: λ/(2δ) ∑|∂x|², i.e. a quadratic roughness penalty
        huge = 1.0e8
        @test Ristretto.calculate(EdgePreservingRoughness2D(λ; δ = huge), x) ≈
            λ / (2 * huge) * sum(abs2, gradient) rtol = 1.0e-8
    end

    @testset "the term is smooth, so solvers can use its gradient" begin
        x = randn(6, 6)
        f = functions_of(EdgePreservingRoughness2D(0.3; δ = 0.4), x)
        @test PC.is_smooth(f)
        gradient = get_operator(EdgePreservingRoughness2D(0.3), x; threaded = false) * x
        g = similar(gradient)
        value = PC.gradient!(g, f, gradient)
        @test value ≈ f(gradient)
        # finite-difference check on a single coordinate
        h = 1.0e-6
        perturbed = copy(gradient)
        perturbed[3] += h
        @test (f(perturbed) - f(gradient)) / h ≈ g[3] rtol = 1.0e-4
    end

    @testset "complex input" begin
        x = randn(ComplexF64, 6, 6)
        λ, δ = 0.2, 0.3
        gradient = get_operator(EdgePreservingRoughness2D(λ), x; threaded = false) * x
        @test Ristretto.calculate(EdgePreservingRoughness2D(λ; δ), x) ≈
            sum(t -> huber(t, λ, δ), gradient)
    end

    @testset "NamedDimsArray input" begin
        x = NamedDimsArray{(:x, :y)}(randn(6, 6))
        reg = EdgePreservingRoughness2D(0.1; δ = 0.2)
        @test get_operator(reg, x; threaded = false) isa Ristretto.NamedDimsOp
        @test Ristretto.calculate(reg, x; threaded = false) ≈
            Ristretto.calculate(reg, unname(x); threaded = false)
    end

    @testset "get_affected_dims" begin
        ksp = randn(ComplexF32, 8, 8, 4)
        info = AcquisitionInfo(ksp; image_size = (8, 8))
        @test Ristretto.get_affected_dims(EdgePreservingRoughness2D(0.1f0), 1:3) == 1:2
        @test Ristretto.get_affected_dims(
            EdgePreservingRoughness3D(0.1f0), (:x, :y, :z, :time)
        ) == (:x, :y, :z)
    end

    @testset "scale_regularization rescales the intensity threshold too" begin
        # δ is an absolute intensity, not a weight, so scaling the image by `factor` has to scale δ by the
        # same factor for the term to keep its meaning.
        original = EdgePreservingRoughness2D(0.2; δ = 0.1)
        scaled = Ristretto.scale_regularization(original, 2.5)
        @test scaled.λ ≈ 0.5
        @test scaled.δ ≈ 0.25

        # The invariant `scale_regularization` has to satisfy: on an image scaled by `factor`, the scaled
        # term must equal `factor²` times the original term on the original image -- `factor²` being how the
        # least-squares data term itself scales, so the balance between the two is preserved. The ℓ₁-type
        # terms satisfy the same identity.
        x = randn(6, 6)
        @test Ristretto.calculate(scaled, x .* 2.5) ≈
            2.5^2 * Ristretto.calculate(original, x)
        l1_original, l1_scaled = L1Image(0.2), Ristretto.scale_regularization(L1Image(0.2), 2.5)
        @test Ristretto.calculate(l1_scaled, x .* 2.5) ≈
            2.5^2 * Ristretto.calculate(l1_original, x)
    end
end

@testitem "EdgePreservingRoughness with λ = 0 is a no-op" tags = [:regularization] begin
    using Test
    using Ristretto
    using Ristretto: get_operator, calculate, materialize, get_affected_dims, scale_regularization
    using Ristretto.StructuredOptimization

    # Regression: the constructor accepts λ >= 0, but materialize built SeparableHuberLoss(δ, λ/δ),
    # which rejects μ == 0 -- so disabling the term raised an opaque error from inside
    # ProximalOperators. Every other term in the package treats λ = 0 as a disabled no-op.
    x = Variable(rand(ComplexF32, 8, 8))
    for reg in (EdgePreservingRoughness2D(0.0), EdgePreservingRoughness2D(0.0; δ = 0.5))
        term = Ristretto.materialize(reg, x; threaded = false)
        @test term isa StructuredOptimization.Term
        @test Ristretto.calculate(reg, ~x; threaded = false) ≈ 0 atol = 1.0e-12
    end

    x3 = Variable(rand(ComplexF32, 6, 6, 6))
    term3 = Ristretto.materialize(EdgePreservingRoughness3D(0.0), x3; threaded = false)
    @test term3 isa StructuredOptimization.Term

    # A non-zero λ must still build the Huber term.
    nz = Ristretto.materialize(EdgePreservingRoughness2D(0.1), x; threaded = false)
    @test nz.f isa Ristretto.ProximalOperators.SeparableHuberLoss
end

@testitem "EdgePreservingRoughness at the default δ converges" tags = [:regularization, :reconstruction] begin
    using Test
    using LinearAlgebra
    using Ristretto
    using Ristretto.StructuredOptimization

    # Regression: the step size counted only the data term's curvature ‖𝒜‖², while the Huber term
    # adds λ/δ⋅‖∇‖², about twenty times as much at the default δ. The iterates then alternated between
    # two points with a growing objective instead of converging.
    img = zeros(ComplexF32, 16, 16)
    img[4:12, 4:12] .= 1
    img[6:8, 6:8] .= 2
    acq = simulate_acquisition(img, AcquisitionInfo(is3D = false, image_size = (16, 16)); inverse_crime_check = false, keep_sensitivity_maps = true)
    reg = EdgePreservingRoughness2D(0.02f0)
    recon(maxit) = reconstruct(acq, IterativeReconstruction(reg; maxit); verbosity = Silent())
    x30, x31 = recon(30), recon(31)
    @test norm(x31 - x30) / norm(x30) < 1.0e-3
    @test norm(x31 - img) / norm(img) < 0.05

    x = Variable(zeros(ComplexF32, 16, 16))
    λ, δ = 0.02, 0.01
    term = Ristretto.materialize(reg, x; threaded = false)
    ∇ = Ristretto.get_operator(reg, ~x; threaded = false)
    L = Ristretto._term_gradient_lipschitz(term)
    @test L >= λ / δ * opnorm(∇)^2 * (1 - 1.0e-4)
    # `‖∇‖` from above within the margin, so its square within the margin squared.
    @test L <= λ / δ * opnorm(∇)^2 * (1 + Ristretto.OPNORM_REL_MARGIN)^2 * (1 + 1.0e-4)
    @test Ristretto._term_gradient_lipschitz(
        Ristretto.materialize(L1Image(0.02f0), x; threaded = false)
    ) == 0
    @test Ristretto._term_gradient_lipschitz(
        Ristretto.materialize(L2Image(0.1f0), x; threaded = false)
    ) ≈ 2 * 0.1^2 rtol = 1.0e-5
end
