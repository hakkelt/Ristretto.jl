using TestItems

@testitem "TotalVariation Regularization" tags = [:regularization] setup = [RegTestSetup, FiniteDiff] begin
    @testset "get_operator - 2D input" for threaded in [false, true]
        x = rand(10, 10)
        reg = TotalVariation(0.1; dims = 2)
        op = get_operator(reg, x; threaded)
        # Don't assert exact operator type; validate behavior below

        # Test operator application
        result = op * x
        @test length(result) == 2 * length(x)  # Gradient has 2 components
        @test result == manual_gradient(x, 2)
    end

    @testset "get_operator - 3D input (batched)" for threaded in [false, true]
        x = rand(10, 10, 5)
        reg = TotalVariation(0.1; dims = 2)
        op = get_operator(reg, x; threaded)
        # Don't assert exact batching type; validate batched behavior below

        # Test operator application
        result = op * x
        @test length(result) == 2 * length(x)  # Gradient has 2 components per slice
        @test result == manual_gradient(x, 2)
    end

    @testset "get_operator - dimension check" for threaded in [false, true]
        x = rand(10)  # 1D
        reg = TotalVariation(0.1; dims = 2)
        @test_throws ArgumentError get_operator(reg, x; threaded)
    end

    @testset "materialize" for threaded in [false, true]
        x = rand(8, 8)
        λ = 0.3
        reg = TotalVariation(λ; dims = 2)
        result = Ristretto.calculate(reg, x; threaded)
        @test result isa Real
        @test result ≥ 0  # TV norm is non-negative

        # Compare with manual calculation
        op = get_operator(reg, x; threaded)
        grad = op * x
        # L2,1 mixed norm: L2 across last dim, sum over positions
        manual_result = λ * sum(sqrt.(sum(abs2, grad; dims = 3)))
        @test result ≈ manual_result
    end

    @testset "materialize - constant image" for threaded in [false, true]
        x = ones(Float64, 6, 6)  # Constant image
        reg = TotalVariation(0.5; dims = 2)
        result = Ristretto.calculate(reg, x; threaded)
        # TV of constant image should be zero (or very small due to boundary conditions)
        @test result ≈ 0.0 atol = 1.0e-10
    end

    @testset "materialize - step function" for threaded in [false, true]
        x = zeros(Float64, 8, 8)
        x[1:4, :] .= 1.0  # Step function
        reg = TotalVariation(1.0; dims = 2)
        result = Ristretto.calculate(reg, x; threaded)
        # Should have non-zero TV due to the step
        @test result > 0
    end
end

@testitem "TotalVariation Regularization, 3D" tags = [:regularization] setup = [RegTestSetup, FiniteDiff] begin
    @testset "get_operator - 3D input" for threaded in [false, true]
        x = rand(8, 8, 8)
        reg = TotalVariation(0.1; dims = 3)
        op = get_operator(reg, x; threaded)
        # Don't assert exact operator type; validate behavior below

        # Test operator application
        result = op * x
        @test length(result) == 3 * length(x)  # Gradient has 3 components
        @test result == manual_gradient(x, 3)
    end

    @testset "get_operator - 4D input (batched)" for threaded in [false, true]
        x = rand(8, 8, 8, 3)
        reg = TotalVariation(0.1; dims = 3)
        op = get_operator(reg, x; threaded)
        # Don't assert exact batching type; validate batched behavior below

        # Test operator application
        result = op * x
        @test length(result) == 3 * length(x)  # Gradient has 3 components per volume
        @test result == manual_gradient(x, 3)
    end

    @testset "get_operator - dimension check" for threaded in [false, true]
        x = rand(10, 10)  # 2D
        reg = TotalVariation(0.1; dims = 3)
        @test_throws ArgumentError get_operator(reg, x; threaded)
    end

    @testset "materialize" for threaded in [false, true]
        x = rand(6, 6, 6)
        λ = 0.4
        reg = TotalVariation(λ; dims = 3)
        result = Ristretto.calculate(reg, x; threaded)
        @test result isa Real
        @test result ≥ 0  # TV norm is non-negative

        # Compare with manual calculation
        op = get_operator(reg, x; threaded)
        grad = op * x
        manual_result = λ * sum(sqrt.(sum(abs2, grad; dims = 4)))
        @test result ≈ manual_result
    end

    @testset "materialize - constant volume" for threaded in [false, true]
        x = ones(Float64, 4, 4, 4)  # Constant volume
        reg = TotalVariation(0.7; dims = 3)
        result = Ristretto.calculate(reg, x; threaded)
        # TV of constant volume should be zero (or very small due to boundary conditions)
        @test result ≈ 0.0 atol = 1.0e-10
    end
end


@testitem "TemporalTotalVariation regularization" tags = [:regularization] setup = [RegTestSetup] begin
    using LinearAlgebra

    @testset "Constructor" begin
        reg = TemporalTotalVariation(0.1)
        @test reg.λ == 0.1
        @test isnothing(reg.time_dim)
        @test TemporalTotalVariation(0.2; time_dim = 3).time_dim == 3
        @test TemporalTotalVariation(0.3; time_dim = :time).time_dim == :time
        @test_throws ArgumentError TemporalTotalVariation(0.1; time_dim = -1)
    end

    @testset "get_operator" for threaded in [false, true]
        x = randn(Float32, 6, 6, 5)
        reg = TemporalTotalVariation(0.1f0; time_dim = 3)
        op = get_operator(reg, x; threaded)
        @test size(op, 2) == size(x)
        @test size(op, 1) == (6, 6, 4)
        @test op * x ≈ diff(x; dims = 3)
    end

    @testset "materialize" for threaded in [false, true]
        x = randn(6, 6, 5)
        λ = 0.4
        result = Ristretto.calculate(TemporalTotalVariation(λ; time_dim = 3), x; threaded)
        @test result ≈ λ * sum(abs, diff(x; dims = 3))
    end

    @testset "complex data" begin
        x = randn(ComplexF64, 4, 4, 3)
        λ = 0.25
        result = Ristretto.calculate(TemporalTotalVariation(λ; time_dim = 3), x; threaded = false)
        @test result ≈ λ * sum(abs, diff(x; dims = 3))
    end

    @testset "NamedDimsArray input" begin
        x = NamedDimsArray{(:x, :y, :time)}(randn(4, 4, 3))
        reg = TemporalTotalVariation(0.1; time_dim = :time)
        op = get_operator(reg, x; threaded = false)
        @test op isa Ristretto.NamedDimsOp
        @test Ristretto.calculate(reg, x; threaded = false) ≈
            0.1 * sum(abs, diff(unname(x); dims = 3))
    end

    @testset "get_affected_dims" begin
        ksp = randn(ComplexF32, 8, 8, 10)
        info = AcquisitionInfo(ksp; image_size = (8, 8))
        reg = TemporalTotalVariation(0.1f0; time_dim = 3)
        @test Ristretto.get_affected_dims(reg, 1:3) == (3,)
        reg_named = TemporalTotalVariation(0.1f0; time_dim = :time)
        @test Ristretto.get_affected_dims(reg_named, (:x, :y, :time)) == (:time,)
    end

    @testset "scale_regularization" begin
        reg = Ristretto.scale_regularization(TemporalTotalVariation(0.2; time_dim = 3), 2.5)
        @test reg.λ ≈ 0.5
        @test reg.time_dim == 3
    end
end


@testitem "Second-order TotalVariation regularization" tags = [:regularization] setup = [RegTestSetup] begin
    using LinearAlgebra

    @testset "get_operator applies the gradient twice" for threaded in [false, true]
        x = randn(6, 6)
        op = get_operator(SecondOrderTotalVariation(1.0; dims = 2), x; threaded)
        @test size(op, 2) == size(x)
        @test size(op, 1) == (6, 6, 2, 2)

        # The two trailing axes are (first-derivative direction, second-derivative direction), so slice
        # (:, :, d, :) must be the gradient of the d-th component of the gradient of x.
        Δ = get_operator(TotalVariation(1.0; dims = 2), x; threaded = false)
        gradient = Δ * x
        result = op * x
        for d in 1:2
            @test result[:, :, d, :] ≈ Δ * reshape(gradient[:, :, d], 6, 6)
        end
    end

    @testset "the operator is a correct adjoint pair" for reg in
        (SecondOrderTotalVariation(1.0; dims = 2), SecondOrderTotalVariation(1.0; dims = 3))
        n = reg.dims == 2 ? (5, 5) : (4, 4, 4)
        op = get_operator(reg, randn(n...); threaded = false)
        u = randn(n...)
        w = randn(size(op, 1)...)
        @test dot(op * u, w) ≈ dot(u, op' * w)
    end

    @testset "a linear ramp is free, unlike for first-order TV" begin
        ramp2 = [2.0i + 3.0j for i in 1:6, j in 1:6]
        @test Ristretto.calculate(SecondOrderTotalVariation(1.0; dims = 2), ramp2) ≈ 0 atol = 1.0e-12
        @test Ristretto.calculate(TotalVariation(1.0; dims = 2), ramp2) > 1

        ramp3 = [i + 2.0j + 3.0k for i in 1:5, j in 1:5, k in 1:5]
        @test Ristretto.calculate(SecondOrderTotalVariation(1.0; dims = 3), ramp3) ≈ 0 atol = 1.0e-12
        @test Ristretto.calculate(TotalVariation(1.0; dims = 3), ramp3) > 1
    end

    @testset "calculate is the voxelwise ℓ₂ norm of all second derivatives" begin
        x = randn(6, 6)
        λ = 0.3
        op = get_operator(SecondOrderTotalVariation(λ; dims = 2), x; threaded = false)
        d2 = reshape(op * x, length(x), 4)
        expected = λ * sum(sqrt.(sum(abs2, d2; dims = 2)))
        @test Ristretto.calculate(SecondOrderTotalVariation(λ; dims = 2), x) ≈ expected
    end

    @testset "dimensions beyond the spatial ones are batch dimensions" begin
        x = randn(6, 6, 3)
        λ = 0.2
        expected = sum(
            Ristretto.calculate(SecondOrderTotalVariation(λ; dims = 2), x[:, :, k]) for k in 1:3
        )
        @test Ristretto.calculate(SecondOrderTotalVariation(λ; dims = 2), x) ≈ expected
    end

    @testset "complex input" begin
        x = randn(ComplexF64, 6, 6)
        @test Ristretto.calculate(SecondOrderTotalVariation(0.1; dims = 2), x) > 0
    end

    @testset "NamedDimsArray input" begin
        x = NamedDimsArray{(:x, :y, :time)}(randn(6, 6, 2))
        reg = SecondOrderTotalVariation(0.1; dims = 2)
        op = get_operator(reg, x; threaded = false)
        @test op isa Ristretto.NamedDimsOp
        @test Ristretto.calculate(reg, x; threaded = false) ≈
            Ristretto.calculate(reg, unname(x); threaded = false)
    end

    @testset "too few dimensions" begin
        @test_throws ArgumentError get_operator(SecondOrderTotalVariation(0.1; dims = 2), randn(6); threaded = false)
        @test_throws ArgumentError get_operator(SecondOrderTotalVariation(0.1; dims = 3), randn(6, 6); threaded = false)
    end

    @testset "get_affected_dims" begin
        ksp = randn(ComplexF32, 8, 8, 4)
        info = AcquisitionInfo(ksp; image_size = (8, 8))
        @test Ristretto.get_affected_dims(SecondOrderTotalVariation(0.1f0; dims = 2), 1:3) == 1:2
        @test Ristretto.get_affected_dims(
            SecondOrderTotalVariation(0.1f0; dims = 3), (:x, :y, :z, :time)
        ) == (:x, :y, :z)
    end

    @testset "scale_regularization" begin
        @test Ristretto.scale_regularization(SecondOrderTotalVariation(0.2; dims = 2), 2.5).λ ≈ 0.5
        @test Ristretto.scale_regularization(SecondOrderTotalVariation(0.2; dims = 3), 2.5).λ ≈ 0.5
    end
end

@testitem "TotalVariation output_dimnames match the real codomain layout" tags = [:regularization] setup = [RegTestSetup] begin

    # The BatchOp codomain mask is (:_, :b..., :_), so the direction axis comes last, after the batch
    # axes. NamedDims does not check names against sizes, so a wrong order would mislabel a dynamic
    # image silently.
    x2 = NamedDimsArray{(:x, :y, :t)}(rand(ComplexF32, 8, 8, 4))
    out2 = Ristretto.get_operator(TotalVariation(0.1; dims = 2), x2; threaded = false) * x2
    @test size(out2) == (8, 8, 4, 2)
    @test dimnames(out2) == (:x, :y, :t, :direction)

    x3 = NamedDimsArray{(:x, :y, :z, :t)}(rand(ComplexF32, 6, 6, 6, 3))
    out3 = Ristretto.get_operator(TotalVariation(0.1; dims = 3), x3; threaded = false) * x3
    @test size(out3) == (6, 6, 6, 3, 3)
    @test dimnames(out3) == (:x, :y, :z, :t, :direction)

    # Without batch dims the direction axis is last either way, which is why this went unnoticed.
    xs = NamedDimsArray{(:x, :y)}(rand(ComplexF32, 8, 8))
    outs = Ristretto.get_operator(TotalVariation(0.1; dims = 2), xs; threaded = false) * xs
    @test dimnames(outs) == (:x, :y, :direction)
end

@testitem "AnisotropicTotalVariation" tags = [:regularization] setup = [RegTestSetup, FiniteDiff] begin
    using LinearAlgebra

    @testset "operator matches the isotropic term's" for threaded in [false, true]
        x = rand(10, 10)
        aniso = Ristretto.get_operator(AnisotropicTotalVariation(0.1; dims = 2), x; threaded)
        iso = Ristretto.get_operator(TotalVariation(0.1; dims = 2), x; threaded)
        @test aniso * x == iso * x
        @test aniso * x == manual_gradient(x, 2)
    end

    @testset "value is the ℓ₁ norm of the differences, not the ℓ₂,₁ norm" for threaded in [false, true]
        x = rand(8, 8)
        λ = 0.3
        grad = Ristretto.get_operator(AnisotropicTotalVariation(λ; dims = 2), x; threaded) * x
        value = Ristretto.calculate(AnisotropicTotalVariation(λ; dims = 2), x; threaded)
        @test value ≈ λ * sum(abs, grad)
        # The two norms coincide only when one direction is zero everywhere, so on a generic image
        # the anisotropic value is the strictly larger of the two.
        @test value > Ristretto.calculate(TotalVariation(λ; dims = 2), x; threaded)
    end

    @testset "3D" for threaded in [false, true]
        x = rand(6, 6, 6)
        λ = 0.2
        grad = Ristretto.get_operator(AnisotropicTotalVariation(λ; dims = 3), x; threaded) * x
        @test grad == manual_gradient(x, 3)
        @test Ristretto.calculate(AnisotropicTotalVariation(λ; dims = 3), x; threaded) ≈ λ * sum(abs, grad)
    end

    @testset "constant image has zero variation" begin
        @test Ristretto.calculate(AnisotropicTotalVariation(0.5; dims = 2), ones(6, 6); threaded = false) ≈ 0.0 atol = 1.0e-10
    end

    @testset "dimension checks" begin
        @test_throws ArgumentError Ristretto.get_operator(AnisotropicTotalVariation(0.1; dims = 2), rand(10); threaded = false)
        @test_throws ArgumentError Ristretto.get_operator(AnisotropicTotalVariation(0.1; dims = 3), rand(10, 10); threaded = false)
    end

    @testset "scale_regularization scales λ linearly" begin
        @test Ristretto.scale_regularization(AnisotropicTotalVariation(0.1; dims = 2), 2).λ ≈ 0.2
        @test Ristretto.scale_regularization(AnisotropicTotalVariation(0.1; dims = 3), 2).λ ≈ 0.2
    end

    @testset "reconstructs an undersampled acquisition" begin
        nx, ny, nc = 32, 32, 4
        img = zeros(ComplexF32, nx, ny)
        img[9:24, 9:24] .= 1.0f0                 # piecewise constant: the ideal case for TV
        data = simulate_acquisition(
            img,
            AcquisitionInfo(;
                is3D = false, image_size = (nx, ny),
                sensitivity_maps = coil_sensitivities((nx, ny), nc),
                subsampling = create_sampling_pattern(RegularLatticeSampling(2; center_fraction = 0.2), (nx, ny)),
            ); inverse_crime_check = false, keep_sensitivity_maps = true
        )
        x̂ = reconstruct(data, IterativeReconstruction(AnisotropicTotalVariation(1.0f-3; dims = 2); maxit = 40); verbosity = Silent())
        x_direct = reconstruct(data; verbosity = Silent())
        @test size(x̂) == (nx, ny)
        @test norm(x̂ - img) / norm(img) < norm(x_direct - img) / norm(img)
    end
end

@testitem "spatial dims of the total-variation regularizers" tags = [:regularization, :reconstruction] setup = [RegTestSetup] begin
    families = (TotalVariation, AnisotropicTotalVariation, SecondOrderTotalVariation)
    multislice = (:x, :y, :slice)
    volume = (:x, :y, :z, :time)

    @testset "$F" for F in families
        @test F(0.1).dims === nothing
        @test_throws "`dims` must be 2 or 3" F(0.1; dims = 1)
        @test get_affected_dims(F(0.1), multislice) == (:x, :y)
        @test get_affected_dims(F(0.1; dims = 3), volume) == (:x, :y, :z)
        @test_throws "an image with a `:z` dimension does not tell a 2D from a 3D transform" get_affected_dims(F(0.1), volume)
        @test get_affected_dims(F(0.1; dims = (:x, :y)), volume) == (:x, :y)
        @test get_affected_dims(F(0.1; dims = (:x, :y, :slice)), multislice) == multislice
        @test get_affected_dims(F(0.1; dims = 3), 1:4) == 1:3
        @test bind_dimensions(F(0.1; dims = (:x, :y, :z)), volume).dims == 3
        @test bind_dimensions(F(0.1), multislice).dims == 2
        @test scale_regularization(F(0.1; dims = 3), 2.0).dims == 3
        @test Ristretto.default_spatial_dims(F(0.1), 3).dims == 3
        @test Ristretto.default_spatial_dims(F(0.1; dims = 2), 3).dims == 2
        @test_throws "unnamed dimensions does not tell a 2D from a 3D transform" get_operator(F(0.1), rand(8, 8, 4))
        @test_throws "must list the leading dimensions of the image in order" get_affected_dims(F(0.1; dims = (:x, :z)), volume)

        # A 2D term on a volume is the 2D term of each slice.
        x = rand(8, 8, 3)
        per_slice = F(0.1; dims = 2)
        for k in axes(x, 3)
            @test calculate(per_slice, x[:, :, k]; threaded = false) ≈
                calculate(per_slice, cat(x[:, :, k], zeros(8, 8, 2); dims = 3); threaded = false)
        end
        @test calculate(per_slice, x; threaded = false) ≈
            sum(calculate(per_slice, x[:, :, k]; threaded = false) for k in axes(x, 3))
        @test !(calculate(F(0.1; dims = 3), x; threaded = false) ≈ calculate(per_slice, x; threaded = false))
    end

    @testset "the default follows the acquisition" begin
        x = rand(ComplexF32, 16, 16, 4)
        acq2 = simulate_acquisition(x, AcquisitionInfo(; is3D = false, image_size = (16, 16)); inverse_crime_check = false)
        acq3 = simulate_acquisition(x, AcquisitionInfo(; is3D = true, image_size = (16, 16, 4)); inverse_crime_check = false)
        with_dims(dims) = IterativeReconstruction(AnisotropicTotalVariation(1.0f-2; dims); maxit = 5)
        @test unname(reconstruct(acq2, with_dims(nothing))) ≈ unname(reconstruct(acq2, with_dims(2)))
        @test unname(reconstruct(acq3, with_dims(nothing))) ≈ unname(reconstruct(acq3, with_dims(3)))
        config = ReconstructionConfig()
        @test Ristretto.get_task_splitting_plan(acq2, with_dims(nothing), config) !== nothing
        @test Ristretto.get_task_splitting_plan(acq2, with_dims(3), config) === nothing
    end
end

@testitem "TotalVariation term shows the isotropic norm" tags = [:regularization] begin
    using Ristretto.StructuredOptimization
    term = Ristretto.materialize(TotalVariation(0.5; dims = 2), Variable(randn(4, 4)); threaded = false)
    @test occursin("‖∇", term.repr)
end

@testitem "TotalVariation stays finite where the sensitivity maps are zero" tags = [:regularization, :reconstruction] begin
    # Zero sensitivity outside a disk leaves the background unobserved: TV drives its
    # gradients to exact zeros and subnormals, whose `γλ / norm` must be `Inf` (shrinkage
    # factor 0), not NaN. 192² is large enough for the threaded `NormL21` prox when the
    # worker has more than one thread.
    using GeometricMedicalPhantoms
    using Random
    n, nc = 192, 4
    img = create_shepp_logan_phantom(n, n, :axial; ti = MRISheppLoganIntensities(), eltype = ComplexF32)
    smaps = coil_sensitivities((n, n), nc)
    c = (n + 1) / 2
    for j in 1:n, i in 1:n
        hypot(i - c, j - c) > 0.35 * n && (smaps[i, j, :] .= 0)
    end
    pdf = VariableDensitySampling(PolynomialDistribution(3), 3.0; center_fraction = 0.1)
    acq = AcquisitionInfo(; is3D = false, sensitivity_maps = smaps, subsampling = create_sampling_pattern(pdf, (n, n); rng = Xoshiro(0)))
    data = simulate_acquisition(img, acq; inverse_crime_check = false, keep_sensitivity_maps = true)
    for reg in (TotalVariation(6.0f-3), TotalGeneralizedVariation(6.0f-3))
        rec = reconstruct(data, IterativeReconstruction(reg; maxit = 6); verbosity = Silent())
        @test all(isfinite, rec)
    end
end
