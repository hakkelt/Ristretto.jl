using TestItems

@testitem "L1MSTransform Regularization" tags = [:regularization, :extension, :threading] setup = [RegTestSetup] begin
    using LinearAlgebra: dot
    using Contourlets: Contourlets, CT, NSCT, STICT, TICT
    using Surfacelets: NSSurfacelet, Surfacelet
    using Shearlets: BandlimitedShearlets, NSSTShearlets
    using Ristretto.MultiscaleTransformOperators: MSTransformOp

    nsct = NSCT(scales = 2)

    @testset "constructor" begin
        reg = L1MSTransform(0.1, nsct)
        @test reg.λ == 0.1
        @test reg.transform == nsct
        @test_throws "must be an AbstractMultiscaleTransforms.AbstractMultiscaleTransform" L1MSTransform(0.1, :nsct)
        @test_throws "λ must be non-negative" L1MSTransform(-0.1, nsct)
        @test_throws "requires a scalar λ" L1MSTransform(ones(4, 4), nsct)
        @test_throws ArgumentError L1MSTransform(0.1, nsct; dims = 4)
    end

    @testset "dims default to the dimensions the transform takes" begin
        @test L1MSTransform(0.1, nsct).dims == 2
        @test L1MSTransform(0.1, CT(scales = 2)).dims == 2
        @test L1MSTransform(0.1, NSSurfacelet(scales = 2)).dims == 3
        @test L1MSTransform(0.1, NSSTShearlets()).dims == 2
        # Shearlet systems take images and volumes: the acquisition decides.
        reg = L1MSTransform(0.1, BandlimitedShearlets(scales = 2))
        @test reg.dims === nothing
        @test Ristretto.default_spatial_dims(reg, 3).dims == 3
        @test Ristretto.default_spatial_dims(reg, 2).dims == 2
        @test Ristretto.default_spatial_dims(L1MSTransform(0.1, nsct), 3).dims == 2
        @test L1MSTransform(0.1, BandlimitedShearlets(scales = 2); dims = (:x, :y)).dims == (:x, :y)
        @test get_affected_dims(L1MSTransform(0.1, nsct), (:x, :y, :time)) == (:x, :y)
        @test get_affected_dims(L1MSTransform(0.1, NSSurfacelet(scales = 2)), (:x, :y, :z, :time)) == (:x, :y, :z)
        @test Ristretto.transform_ndims(BandlimitedShearlets(scales = 2)) === nothing
    end

    @testset "get_operator - 2D" for threaded in [false, true]
        x = rand(32, 32)
        op = get_operator(L1MSTransform(0.1, nsct), x; threaded)
        @test op isa MSTransformOp
        result = op * x
        @test size(result) == (32, 32, Contourlets.nsubbands(nsct, (32, 32)))
        @test result ≈ Contourlets.analyze(nsct, x)
        # The synthesis inverts the analysis.
        @test op' * result ≈ x
    end

    @testset "get_operator - batched over the other dimensions" for threaded in [false, true]
        x = rand(32, 32, 3)
        op = get_operator(L1MSTransform(0.1, nsct), x; threaded)
        @test op isa BatchOp
        result = op * x
        @test size(result) == (32, 32, Contourlets.nsubbands(nsct, (32, 32)), 3)
        @test result[:, :, :, 2] ≈ Contourlets.analyze(nsct, x[:, :, 2])
        @test op' * result ≈ x
    end

    @testset "get_operator - subbands of different sizes" for t in (CT(scales = 2), STICT(scales = 2))
        # Each slice is a view into the stack, which the transform's workspace must accept.
        x = rand(32, 32, 3)
        op = get_operator(L1MSTransform(0.1, t), x)
        result = op * x
        @test size(result) == (length(Contourlets.analyze(t, x[:, :, 1])), 3)
        @test result[:, 3] ≈ parent(Contourlets.analyze(t, x[:, :, 3]))
        @test op' * result ≈ x
    end

    @testset "get_operator - TICT" begin
        x = rand(32, 32)
        op = get_operator(L1MSTransform(0.1, TICT(scales = 2)), x)
        @test op' * (op * x) ≈ x
    end

    @testset "get_operator - surfacelets" begin
        x = rand(32, 32, 32, 2)
        op = get_operator(L1MSTransform(0.1, NSSurfacelet(scales = 2)), x)
        result = op * x
        @test size(result)[[1, 2, 3, 5]] == (32, 32, 32, 2)
        @test op' * result ≈ x
        # A Parseval frame: the synthesis is the adjoint.
        y = randn(size(result))
        @test dot(result, y) ≈ dot(x, op' * y)
        xd = rand(48, 48, 48)
        opd = get_operator(L1MSTransform(0.1, Surfacelet(scales = 2)), xd)
        @test opd' * (opd * xd) ≈ xd
    end

    @testset "get_operator - shearlets in 2D and 3D" begin
        t = BandlimitedShearlets(scales = 2)
        x2 = rand(ComplexF32, 32, 32, 2)
        op2 = get_operator(L1MSTransform(0.1, t; dims = 2), x2)
        @test eltype(op2 * x2) == ComplexF32
        @test op2' * (op2 * x2) ≈ x2
        y = randn(ComplexF32, size(op2, 1))
        @test dot(op2 * x2, y) ≈ dot(x2, op2' * y)
        x3 = rand(32, 32, 32)
        op3 = get_operator(L1MSTransform(0.1, t; dims = 3), x3)
        @test op3' * (op3 * x3) ≈ x3
        nsst = get_operator(L1MSTransform(0.1, NSSTShearlets()), rand(32, 32))
        @test nsst' * (nsst * rand(32, 32)) isa Matrix{Float64}
    end

    @testset "get_operator - element types" for T in [Float32, Float64, ComplexF32, ComplexF64]
        x = rand(T, 32, 32)
        op = get_operator(L1MSTransform(0.1, nsct), x)
        @test domain_type(op) == T
        @test codomain_type(op) == T
        @test op' * (op * x) ≈ x
    end

    @testset "get_operator - dimension checks" begin
        @test_throws ArgumentError get_operator(L1MSTransform(0.1, nsct), rand(32))
        @test_throws "the contourlet transforms take images" get_operator(L1MSTransform(0.1, nsct; dims = 3), rand(32, 32, 32))
        @test_throws "does not tell a 2D from a 3D transform" get_operator(L1MSTransform(0.1, BandlimitedShearlets(scales = 2)), rand(32, 32, 3))
    end

    @testset "NamedDims" begin
        x = NamedDimsArray(rand(32, 32, 2), (:x, :y, :time))
        @test dimnames(get_operator(L1MSTransform(0.1, nsct), x) * x) == (:x, :y, :subband, :time)
        @test dimnames(get_operator(L1MSTransform(0.1, CT(scales = 2)), x) * x) == (:coefficient, :time)
        @test Ristretto._ms_coefficient_dimnames((:x, :y), 2) == (:x, :y)
        @test_throws "have no dimension names" Ristretto._ms_coefficient_dimnames((:x, :y), 4)
        @test Ristretto.calculate(L1MSTransform(0.1, nsct), x; threaded = false) ≈
            Ristretto.calculate(L1MSTransform(0.1, nsct), parent(x); threaded = false)
    end

    @testset "materialize" for threaded in [false, true]
        x = rand(32, 32)
        λ = 0.2
        reg = L1MSTransform(λ, nsct)
        result = Ristretto.calculate(reg, x; threaded)
        @test result isa Real
        @test result ≈ λ * sum(abs, get_operator(reg, x; threaded = false) * x)
    end

    @testset "scale_regularization" begin
        reg = Ristretto.scale_regularization(L1MSTransform(0.1, nsct; dims = (:x, :y)), 3)
        @test reg.λ ≈ 0.3
        @test reg.transform == nsct
        @test reg.dims == (:x, :y)
    end

    @testset "show" begin
        @test repr(L1MSTransform(0.1, nsct)) == "L1MSTransform(0.1, $(repr(nsct)))"
        t = BandlimitedShearlets(scales = 2)
        @test repr(L1MSTransform(0.1, t; dims = 3)) == "L1MSTransform(0.1, $(repr(t)); dims = 3)"
    end
end

@testitem "L1MSTransform in reconstruction" tags = [:regularization, :reconstruction, :integration, :extension] setup = [TestHelpers] begin
    using Test
    using Ristretto
    using LinearAlgebra: norm
    using GeometricMedicalPhantoms
    using Random
    using Contourlets: CT, NSCT
    using Surfacelets: NSSurfacelet
    using Shearlets: BandlimitedShearlets

    @testset "2D" begin
        # A fixed draw of the sampling pattern, so the bound tests the reconstruction.
        Random.seed!(20260829)
        nx, ny, nc = 32, 32, 4
        img_true = create_shepp_logan_phantom(nx, ny, :axial; ti = MRISheppLoganIntensities(), eltype = ComplexF32)
        pattern = create_sampling_pattern(UniformRandomSampling(3.0; center_fraction = 0.1), (nx, ny))
        acq = AcquisitionInfo(is3D = false, sensitivity_maps = coil_sensitivities((nx, ny), nc), subsampling = pattern)
        acq = simulate_acquisition(img_true, acq; inverse_crime_check = false, keep_sensitivity_maps = true)
        relerr(x) = norm(x - img_true) / norm(img_true)

        unregularized = relerr(reconstruct(acq, IterativeReconstruction(; maxit = 50); verbosity = Silent()))
        for reg in (L1MSTransform(1.0e-3, NSCT(scales = 2)), L1MSTransform(1.0e-3, BandlimitedShearlets(scales = 2)))
            img = test_type_stable(Matrix{ComplexF32}, reconstruct(acq, IterativeReconstruction(reg; maxit = 50); verbosity = Silent()))
            @test relerr(img) < 0.75 * unregularized  # measured: NSCT 0.16, shearlets 0.25, unregularized 0.37
        end
    end

    @testset "multi-slice, split into slices" begin
        nx, ny, nz = 32, 32, 2
        img_true = create_shepp_logan_phantom(nx, ny, nz; ti = MRISheppLoganIntensities(), eltype = ComplexF32)
        acq = AcquisitionInfo(is3D = false, sensitivity_maps = coil_sensitivities((nx, ny), 4))
        acq = simulate_acquisition(img_true, acq; inverse_crime_check = false, keep_sensitivity_maps = true)
        img = reconstruct(acq, IterativeReconstruction(L1MSTransform(1.0e-4, CT(scales = 2)); maxit = 20); verbosity = Silent())
        @test size(img) == size(img_true)
        @test norm(img - img_true) / norm(img_true) < 0.1
    end

    @testset "3D" begin
        nx, ny, nz = 32, 32, 32
        img_true = create_shepp_logan_phantom(nx, ny, nz; ti = MRISheppLoganIntensities(), eltype = ComplexF32)
        acq = AcquisitionInfo(is3D = true, image_size = (nx, ny, nz))
        acq = simulate_acquisition(img_true, acq; inverse_crime_check = false)
        for reg in (L1MSTransform(1.0e-4, NSSurfacelet(scales = 2)), L1MSTransform(1.0e-4, BandlimitedShearlets(scales = 2)))
            img = reconstruct(acq, IterativeReconstruction(reg; maxit = 10); verbosity = Silent())
            @test size(img) == size(img_true)
            @test norm(img - img_true) / norm(img_true) < 0.1
        end
    end
end

@testitem "L1Contourlets, L1Shearlets, L1Surfacelets" tags = [:regularization, :reconstruction, :extension] setup = [RegTestSetup] begin
    using Contourlets: NSCT
    using Shearlets: BandlimitedShearlets, NSSTShearlets
    using Surfacelets: NSSurfacelet
    using LinearAlgebra: norm
    using GeometricMedicalPhantoms

    @testset "constructors and dims" begin
        @test L1Contourlets(0.1).dims == 2
        @test L1Contourlets(0.1; dims = (:x, :y)).dims == (:x, :y)
        @test L1Surfacelets(0.1).dims == 3
        @test L1Shearlets(0.1).dims === nothing
        @test L1Shearlets(0.1; system = :nsst).dims == 2
        @test L1Shearlets(0.1; dims = 3).dims == 3
        @test Ristretto.default_spatial_dims(L1Shearlets(0.1), 3).dims == 3
        @test Ristretto.default_spatial_dims(L1Contourlets(0.1), 3).dims == 2
        @test get_affected_dims(L1Surfacelets(0.1), (:x, :y, :z, :time)) == (:x, :y, :z)
        @test_throws "the transform acts on 2 dimensions, got `dims = 3`" L1Contourlets(0.1; dims = 3)
        @test_throws "the transform acts on 3 dimensions" L1Surfacelets(0.1; dims = 2)
        @test_throws "the transform acts on 2 dimensions" L1Shearlets(0.1; system = :nsst, dims = 3)
        @test_throws "must be :bandlimited or :nsst" L1Shearlets(0.1; system = :compact)
        @test_throws "`scales` applies only to system = :bandlimited" L1Shearlets(0.1; system = :nsst, scales = 2)
        @test_throws "`direction_levels` applies only to system = :nsst" L1Shearlets(0.1; direction_levels = [2, 2])
        @test_throws "λ must be non-negative" L1Contourlets(-0.1)
        @test_throws "requires a scalar λ" L1Surfacelets(ones(4, 4, 4))
    end

    @testset "the transform package must be loaded" begin
        # The fallback the extensions override.
        fallback(reg) = invoke(Ristretto._ms_transform, Tuple{Ristretto.NamedMSTransform}, reg)
        @test_throws "L1Contourlets needs Contourlets.jl, which defines its transform: run `using Contourlets` first" fallback(L1Contourlets(0.1))
        @test_throws "run `using Shearlets` first" fallback(L1Shearlets(0.1))
        @test_throws "run `using Surfacelets` first" fallback(L1Surfacelets(0.1))
    end

    @testset "same operator as L1MSTransform" begin
        x2 = rand(ComplexF32, 32, 32, 2)
        for (named, transform) in (
                (L1Contourlets(0.1; scales = 2), NSCT(scales = 2)),
                (L1Shearlets(0.1; scales = 2, dims = 2), BandlimitedShearlets(scales = 2)),
                (L1Shearlets(0.1; system = :nsst, direction_levels = [2, 2]), NSSTShearlets(direction_levels = [2, 2])),
            )
            @test get_operator(named, x2) * x2 ≈ get_operator(L1MSTransform(0.1, transform; dims = 2), x2) * x2
        end
        x3 = rand(Float32, 32, 32, 32)
        @test get_operator(L1Surfacelets(0.1; scales = 2), x3) * x3 ≈ get_operator(L1MSTransform(0.1, NSSurfacelet(scales = 2)), x3) * x3
    end

    @testset "scaling and printing" begin
        reg = scale_regularization(L1Shearlets(0.1; system = :nsst, direction_levels = [2, 2]), 2)
        @test reg isa L1Shearlets
        @test reg.λ ≈ 0.2
        @test reg.direction_levels == [2, 2]
        @test repr(L1Contourlets(0.1)) == "L1Contourlets(0.1)"
        @test repr(L1Contourlets(0.1; scales = 4)) == "L1Contourlets(0.1; scales = 4)"
        @test repr(L1Shearlets(0.1; system = :nsst)) == "L1Shearlets(0.1; system = :nsst, dims = 2)"
    end

    @testset "reconstruct" begin
        nx, ny, nc = 32, 32, 4
        img_true = create_shepp_logan_phantom(nx, ny, :axial; ti = MRISheppLoganIntensities(), eltype = ComplexF32)
        acq = AcquisitionInfo(is3D = false, sensitivity_maps = coil_sensitivities((nx, ny), nc))
        acq = simulate_acquisition(img_true, acq; inverse_crime_check = false, keep_sensitivity_maps = true)
        img = reconstruct(acq, IterativeReconstruction(L1Contourlets(1.0e-4; scales = 2); maxit = 20); verbosity = Silent())
        @test norm(img - img_true) / norm(img_true) < 0.1
    end
end

@testitem "L1MSTransform: device runs" tags = [:regularization, :gpu, :extension] setup = [GpuEnvSetup, GpuHelpers] begin
    using Ristretto: get_operator
    using Contourlets: CT, NSCT
    using Shearlets: BandlimitedShearlets
    using Surfacelets: NSSurfacelet

    analysis(reg) = x -> get_operator(reg, x; threaded = false) * x
    roundtrip(reg) = x -> (op = get_operator(reg, x; threaded = false); op' * (op * x))
    x2 = rand(Float32, 32, 32, 2)
    # Every one of these transforms needs an FFT on the device.
    for t in (NSCT(scales = 2), CT(scales = 2))
        reg = L1MSTransform(0.1, t)
        test_on_devices(analysis(reg), x2)
        test_on_devices(roundtrip(reg), x2)
    end
    test_on_devices(roundtrip(L1MSTransform(0.1, BandlimitedShearlets(scales = 2); dims = 2)), x2)
    test_on_devices(roundtrip(L1MSTransform(0.1, NSSurfacelet(scales = 2))), rand(Float32, 32, 32, 32))
end
