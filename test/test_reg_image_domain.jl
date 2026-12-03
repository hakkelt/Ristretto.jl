using TestItems

@testitem "L2Image Regularization" tags = [:regularization] setup = [RegTestSetup] begin

    @testset "get_operator" for threaded in [false, true]
        x = rand(10, 10)
        reg = L2Image(0.1)
        op = get_operator(reg, x; threaded)
        @test op isa Eye
        @test size(op) == (size(x), size(x))
        result = op * x
        @test result ≈ x
    end

    @testset "materialize - scalar λ" for threaded in [false, true]
        x = rand(5, 5)
        λ = 0.5
        reg = L2Image(λ)
        result = Ristretto.calculate(reg, x; threaded)
        manual_result = sum(abs2, λ .* x)
        @test result ≈ manual_result
    end

    @testset "materialize - matrix λ" for threaded in [false, true]
        x = ones(3, 3)
        λ_matrix = [0.1 0.2 0.3; 0.4 0.5 0.6; 0.7 0.8 0.9]
        reg = L2Image(λ_matrix)
        result = Ristretto.calculate(reg, x; threaded)
        manual_result = sum(abs2, λ_matrix .* x)
        @test result ≈ manual_result
    end

    @testset "Float32 input gives a Float32 value" begin
        result = Ristretto.calculate(L2Image(0.1f0), randn(Float32, 8, 8); threaded = false)
        @test typeof(result) == Float32
    end

    @testset "zero λ gives a zero value" begin
        @test Ristretto.calculate(L2Image(0.0), rand(5, 5); threaded = false) ≈ 0.0 atol = 1.0e-15
    end
end

@testitem "L1Image Regularization" tags = [:regularization] setup = [RegTestSetup] begin

    @testset "get_operator" for threaded in [false, true]
        x = rand(8, 8)
        reg = L1Image(0.2)
        op = get_operator(reg, x; threaded)
        @test op isa Eye
        @test size(op) == (size(x), size(x))
        result = op * x
        @test result ≈ x
    end

    @testset "materialize" for threaded in [false, true]
        x = rand(6, 6)
        λ = 0.3
        reg = L1Image(λ)
        result = Ristretto.calculate(reg, x; threaded)
        manual_result = λ * norm(x, 1)
        @test result ≈ manual_result
    end

    @testset "materialize - complex data" for threaded in [false, true]
        x = randn(ComplexF64, 4, 4)
        λ = 0.5
        reg = L1Image(λ)
        result = Ristretto.calculate(reg, x; threaded)
        @test result isa Real
        manual_result = λ * norm(x, 1)
        @test result ≈ manual_result
    end
end

@testitem "An array λ covers the whole image" tags = [:regularization, :reconstruction] setup = [RegTestSetup] begin
    using Ristretto: CartesianAcquisitionInfo

    # Terms with an element-wise λ: an array λ has the size of the whole image (of δₜx for the
    # temporal differences), so it keeps the reconstruction from being split into tasks, and a
    # wrong size is reported by the term.
    regs = (
        λ -> L1Image(λ), λ -> L2Image(λ), λ -> L1TemporalFourier(λ; time_dim = 3),
        λ -> TemporalTotalVariation(λ; time_dim = 3), λ -> L1Wavelet(λ; dims = 2),
    )
    for mk in regs
        @test get_affected_dims(mk(0.1), (:x, :y, :time)) != (:x, :y, :time)
        @test get_affected_dims(mk(rand(8, 8, 3)), (:x, :y, :time)) == (:x, :y, :time)
    end
    # ReferencePrior's reference covers the whole image whatever λ is.
    @test get_affected_dims(ReferencePrior(0.1, zeros(8, 8, 3)), (:x, :y, :time)) == (:x, :y, :time)
    x = Variable(ComplexF64, 8, 8, 3)
    @test_throws "L1Image: an array λ must have the size of the image, (8, 8, 3), got (8, 8)" materialize(L1Image(rand(8, 8)), x; threaded = false)
    @test_throws "an array λ must have the size of the image" materialize(L2Image(rand(8, 8)), x; threaded = false)
    @test_throws "an array λ must have the size of the image" materialize(L1TemporalFourier(rand(8, 8); time_dim = 3), x; threaded = false)
    @test_throws "an array λ must have the size of the image" materialize(ReferencePrior(rand(8, 8), zeros(8, 8, 3)), x; threaded = false)
    @test_throws "must have the size of the temporal differences δₜx, (8, 8, 2)" materialize(TemporalTotalVariation(rand(8, 8, 3); time_dim = 3), x; threaded = false)
    λ_δₜ = rand(8, 8, 2)
    xv = Variable(randn(ComplexF64, 8, 8, 3))
    reg_δₜ = TemporalTotalVariation(λ_δₜ; time_dim = 3)
    term_δₜ = materialize(reg_δₜ, xv; threaded = false)
    @test term_δₜ.lambda * term_δₜ.f(get_operator(reg_δₜ, ~xv; threaded = false) * ~xv) ≈
        sum(λ_δₜ .* abs.(diff(~xv; dims = 3)))

    # Multi-slice data: the same answer with and without task splitting.
    ksp = NamedDimsArray{(:kx, :ky, :coil, :slice)}(randn(ComplexF64, 8, 8, 2, 3))
    smaps = NamedDimsArray{(:x, :y, :coil)}(fill(ComplexF64(1 / sqrt(2)), 8, 8, 2))
    acq = AcquisitionInfo(ksp; sensitivity_maps = smaps)
    Γ = 0.01 .* (1 .+ rand(8, 8, 3))
    for reg in (L1Image(Γ), L2Image(Γ), ReferencePrior(Γ, zeros(ComplexF64, 8, 8, 3)))
        method = IterativeReconstruction(reg; maxit = 5)
        split = reconstruct(acq, method; verbosity = Silent())
        whole = reconstruct(acq, method; verbosity = Silent(), disable_task_splitting = true)
        @test parent(split) ≈ parent(whole)
    end
end

# The weights and the reference are host arrays; the term must move them to the device. One term
# per function that receives them: ReferencePrior (an array λ and a reference, both in a
# translated NormL1, which is also L1Image's function), L2Image (an array λ in SqrNormL2) and
# L1Wavelet (an array λ on the wavelet coefficients). L1TemporalFourier and TemporalTotalVariation
# hand their array λ to NormL1 the same way L1Image does.
@testitem "An array λ covers the whole image: device runs" tags = [:regularization, :reconstruction, :gpu, :slow] setup = [RegTestSetup, GpuEnvSetup, GpuHelpers] begin
    ksp = NamedDimsArray{(:kx, :ky, :coil, :slice)}(randn(ComplexF64, 8, 8, 2, 3))
    smaps = NamedDimsArray{(:x, :y, :coil)}(fill(ComplexF64(1 / sqrt(2)), 8, 8, 2))
    acq = AcquisitionInfo(ksp; sensitivity_maps = smaps)
    Γ = 0.01 .* (1 .+ rand(8, 8, 3))
    for reg in (L2Image(Γ), ReferencePrior(Γ, zeros(ComplexF64, 8, 8, 3)))
        method = IterativeReconstruction(reg; maxit = 5)
        test_on_devices(a -> reconstruct(a, method; verbosity = Silent()), acq)
    end
    ksp_t = NamedDimsArray{(:kx, :ky, :coil, :time)}(randn(ComplexF64, 8, 8, 2, 3))
    acq_t = AcquisitionInfo(ksp_t; sensitivity_maps = smaps)
    test_on_devices(a -> reconstruct(a, IterativeReconstruction(L1Wavelet(Γ; dims = 2); maxit = 5); verbosity = Silent()), acq_t)
end
