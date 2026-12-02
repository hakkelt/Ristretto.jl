using TestItems

@testitem "build_model: data fidelities of a component model" tags = [:components, :minimizer] begin
    using Test
    using Ristretto
    using Ristretto: calculate
    using Ristretto.AbstractOperators
    using Ristretto.StructuredOptimization
    const SO = Ristretto.StructuredOptimization

    xa, xb = rand(6, 6), rand(6, 6)
    𝒜 = Eye(xa)
    components = (Component(:a, L1Image(0.01)), Component(:b, L2Image(0.01)))
    regs_value = calculate(L1Image(0.01), xa; threaded = false) + calculate(L2Image(0.01), xb; threaded = false)

    function model_value(y, fidelity)
        terms, vars, _ = build_model(𝒜, y, components; threaded = false, x₀s = (xa, xb), fidelity)
        @test length(vars) == 2
        f = SO.weighted_function(terms)
        op = SO.extract_affines(vars, terms)
        return f(op * SO.ArrayPartition(~vars[1], ~vars[2]))
    end

    # HardConsistency is the indicator of 𝒜(x₁ + x₂) = y: zero on the constraint, infinite off it.
    @test model_value(xa .+ xb, HardConsistency()) ≈ regs_value
    @test model_value(xa .+ xb .+ 1, HardConsistency()) == Inf
    # NoFidelity leaves only the regularizations.
    @test model_value(xa .+ xb .+ 1, NoFidelity()) ≈ regs_value
end

@testitem "build_model: several regularizations without a data term" tags = [:minimizer, :regularization] setup = [ModelEval] begin
    using Test
    using Ristretto
    using Ristretto: calculate
    using Ristretto.AbstractOperators

    x = rand(6, 6)
    𝒜 = Eye(x)
    regs = (L1Image(0.1), TotalVariation(0.1; dims = 2), L2Image(0.2))
    terms, _, _ = build_model(𝒜, 𝒜 * x, regs; threaded = false, x₀ = x, fidelity = NoFidelity())
    @test length(terms) == 3
    @test eval_term(terms) ≈ sum(r -> calculate(r, x; threaded = false), regs)

    @test_throws "No terms in optimization problem" build_model(𝒜, 𝒜 * x, (); threaded = false, fidelity = NoFidelity())
end

@testitem "build_model: an unknown data fidelity is rejected" tags = [:minimizer, :components] begin
    using Test
    using Ristretto
    using Ristretto.AbstractOperators

    struct UnknownFidelity <: Ristretto.DataFidelity end

    x = rand(6, 6)
    𝒜 = Eye(x)
    @test_throws "Unsupported data fidelity: UnknownFidelity()" build_model(
        𝒜, 𝒜 * x, L1Image(0.1); threaded = false, fidelity = UnknownFidelity()
    )
    components = (Component(:a, L1Image(0.01)), Component(:b, L2Image(0.01)))
    @test_throws "Unsupported data fidelity: UnknownFidelity()" build_model(
        𝒜, 𝒜 * x, components; threaded = false, x₀s = (x, x), fidelity = UnknownFidelity()
    )
end

@testitem "patch_algorithm_with_default_values: a tuple of algorithms is patched element-wise" tags = [:minimizer] begin
    using Test
    using Ristretto

    patched = Ristretto.patch_algorithm_with_default_values((FISTA(), ADMM()), 2.0)
    @test patched isa Tuple && length(patched) == 2
    @test patched[1].kwargs[:Lf] == 2.0
    @test patched[2].kwargs[:cg_maxit] == 10
end

@testitem "reconstruct: components under HardConsistency" tags = [:components, :reconstruction, :admm] begin
    using Test
    using Ristretto
    using Ristretto: CartesianAcquisitionInfo
    using Random

    Random.seed!(2)
    x = rand(ComplexF32, 8, 8)
    acq = simulate_acquisition(
        x, CartesianAcquisitionInfo(; is3D = false, image_size = (8, 8));
        inverse_crime_check = false, keep_sensitivity_maps = true,
    )
    method = IterativeReconstruction(
        Component(:a, L1Image(0.01)), Component(:b, L2Image(0.01)); fidelity = HardConsistency(), maxit = 5,
    )
    # The default solver for this model is ADMM, whose least-squares target must be an array
    # although the L2Image term has no displacement.
    rec = reconstruct(acq, method; verbosity = Silent())
    @test rec isa ReconImage
    @test keys(components(rec)) == (:a, :b)
    @test all(isfinite, unname(rec))
end
