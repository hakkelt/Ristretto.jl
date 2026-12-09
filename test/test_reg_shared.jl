using TestItems

@testitem "NamedDimsArray inputs" tags = [:regularization] setup = [RegTestSetup] begin
    @testset "L2Image NamedDims" for threaded in [false, true]
        x = rand(5, 5)
        x_named = NamedDimsArray(x, (:x, :y))
        λ = 0.3
        reg = L2Image(λ)
        op = get_operator(reg, x_named; threaded)
        result = op * x_named
        @test Array(result) ≈ x
        res_calc = Ristretto.calculate(reg, x_named; threaded)
        @test res_calc ≈ sum(abs2, λ .* x)
    end

    @testset "L1Image NamedDims" for threaded in [false, true]
        x = rand(6, 6)
        x_named = NamedDimsArray(x, (:x, :y))
        λ = 0.2
        reg = L1Image(λ)
        op = get_operator(reg, x_named; threaded)
        result = op * x_named
        @test Array(result) ≈ x
        res_calc = Ristretto.calculate(reg, x_named; threaded)
        @test res_calc ≈ λ * norm(x, 1)
    end

    @testset "L1Wavelet NamedDims" for threaded in [false, true]
        x = rand(16, 16)
        x_named = NamedDimsArray(x, (:x, :y))
        λ = 0.1
        reg = L1Wavelet(λ; levels = 2, dims = 2)
        op = get_operator(reg, x_named; threaded)
        coeffs = op * x_named
        manual = dwt(x, wavelet(WT.db2), 2)
        @test Array(coeffs) == manual
        res_calc = Ristretto.calculate(reg, x_named; threaded)
        @test res_calc ≈ λ * sum(abs, manual)
    end

    @testset "L1Wavelet NamedDims" for threaded in [false, true]
        x = rand(8, 8, 8)
        x_named = NamedDimsArray(x, (:x, :y, :z))
        λ = 0.25
        reg = L1Wavelet(λ; levels = 1, dims = 3)
        op = get_operator(reg, x_named; threaded)
        coeffs = op * x_named
        x_rec = op' * coeffs
        @test Array(x_rec) ≈ x rtol = 1.0e-10
        res_calc = Ristretto.calculate(reg, x_named; threaded)
        @test res_calc ≈ λ * sum(abs, Array(coeffs))
    end

    @testset "TotalVariation NamedDims" for threaded in [false, true]
        x = rand(8, 8)
        x_named = NamedDimsArray(x, (:x, :y))
        λ = 0.3
        reg = TotalVariation(λ; dims = 2)
        op = get_operator(reg, x_named; threaded)
        g = op * x_named
        manual = similar(Array(g))
        for i in axes(x, 1), j in axes(x, 2)
            manual[i, j, 1] = (i == first(axes(x, 1))) ? x[i + 1, j] - x[i, j] : x[i, j] - x[i - 1, j]
            manual[i, j, 2] = (j == first(axes(x, 2))) ? x[i, j + 1] - x[i, j] : x[i, j] - x[i, j - 1]
        end
        @test Array(g) == manual
        res_calc = Ristretto.calculate(reg, x_named; threaded)
        @test res_calc ≈ λ * sum(sqrt.(sum(abs2, manual; dims = 3)))
    end

    @testset "TotalVariation NamedDims" for threaded in [false, true]
        x = rand(6, 6, 6)
        x_named = NamedDimsArray(x, (:x, :y, :z))
        λ = 0.4
        reg = TotalVariation(λ; dims = 3)
        op = get_operator(reg, x_named; threaded)
        g = op * x_named
        manual = similar(Array(g))
        for i in axes(x, 1), j in axes(x, 2), k in axes(x, 3)
            manual[i, j, k, 1] = (i == first(axes(x, 1))) ? x[i + 1, j, k] - x[i, j, k] : x[i, j, k] - x[i - 1, j, k]
            manual[i, j, k, 2] = (j == first(axes(x, 2))) ? x[i, j + 1, k] - x[i, j, k] : x[i, j, k] - x[i, j - 1, k]
            manual[i, j, k, 3] = (k == first(axes(x, 3))) ? x[i, j, k + 1] - x[i, j, k] : x[i, j, k] - x[i, j, k - 1]
        end
        @test Array(g) == manual
        res_calc = Ristretto.calculate(reg, x_named; threaded)
        @test res_calc ≈ λ * sum(sqrt.(sum(abs2, manual; dims = 4)))
    end
end

@testitem "scale_regularization" tags = [:regularization] setup = [RegTestSetup] begin
    # L1-homogeneous terms: λ scales linearly with the factor (used by regularized problem
    # task splitting to compensate for solving all slices with one shared data scale).
    @testset "L1-type terms scale λ linearly" begin
        factor = 3.5
        @test Ristretto.scale_regularization(L1Image(0.1), factor).λ ≈ 0.1 * factor
        @test Ristretto.scale_regularization(TotalVariation(0.2; dims = 2), factor).λ ≈ 0.2 * factor
        @test Ristretto.scale_regularization(TotalVariation(0.2; dims = 3), factor).λ ≈ 0.2 * factor
        @test Ristretto.scale_regularization(L1TemporalFourier(0.3), factor).λ ≈ 0.3 * factor
        @test Ristretto.scale_regularization(LowRank(0.4), factor).λ ≈ 0.4 * factor
        @test Ristretto.scale_regularization(L1Wavelet(0.5; dims = 2), factor).λ ≈ 0.5 * factor
        @test Ristretto.scale_regularization(L1Wavelet(0.5; dims = 3), factor).λ ≈ 0.5 * factor

        # array-valued λ is scaled elementwise
        λ_arr = rand(4, 4)
        @test Ristretto.scale_regularization(L1Image(λ_arr), factor).λ ≈ λ_arr .* factor
    end

    # Quadratic penalty (λ²‖x‖²) and rank constraints are already scale-consistent: the data
    # term and the regularization term scale identically with x, so no correction is needed.
    @testset "Quadratic/rank-constraint terms need no correction" begin
        factor = 3.5
        @test Ristretto.scale_regularization(L2Image(0.1), factor).λ == 0.1
        @test Ristretto.scale_regularization(LowRank(; max_rank = 4), factor).max_rank == 4
    end

    @testset "auxiliary fields are preserved" begin
        reg = L1Wavelet(0.5; levels = 3, dims = 2)
        scaled = Ristretto.scale_regularization(reg, 2.0)
        @test scaled.wavelet == reg.wavelet
        @test scaled.levels == reg.levels

        reg_lr = LowRank(0.4; column_dim = 3)
        scaled_lr = Ristretto.scale_regularization(reg_lr, 2.0)
        @test scaled_lr.column_dim == 3
    end
end

@testitem "image-unit quantities follow the data scale" tags = [:regularization, :reconstruction, :task_splitting] begin
    using Ristretto: scale_regularization, _to_solver_units
    using LinearAlgebra, Random

    @testset "conversion" begin
        x_ref = rand(4, 4)
        @test _to_solver_units(ReferencePrior(0.1, x_ref), 4.0).reference ≈ x_ref ./ 4
        @test scale_regularization(ReferencePrior(0.1, x_ref), 2.0).reference == x_ref
        box = _to_solver_units(BoxConstraint(1.0, 2.0), 4.0)
        @test (box.lower, box.upper) == (0.25, 0.5)
        @test scale_regularization(BoxConstraint(1.0, 2.0), 3.0).upper == 2.0
        @test _to_solver_units(EdgePreservingRoughness(0.1; δ = 2.0), 4.0).δ == 0.5
        @test scale_regularization(EdgePreservingRoughness(0.1; δ = 2.0), 3.0).δ == 2.0
        @test _to_solver_units(L1Image(0.1), 4.0).λ == 0.1
        c = _to_solver_units(Component(:a, ReferencePrior(0.1, x_ref)), 2.0)
        @test only(c.regularizations).reference ≈ x_ref ./ 2
    end

    Random.seed!(1)
    n, nc = 16, 3
    smaps = randn(ComplexF64, n, n, nc)
    config = ReconstructionConfig(; scaling = QuantileScaling(), verbosity = Silent())

    @testset "ReferencePrior" begin
        acq = AcquisitionInfo(randn(ComplexF64, n, n, nc); sensitivity_maps = smaps, is3D = false)
        x_ref = 1.0e3 .* randn(ComplexF64, n, n)
        method = IterativeReconstruction(ReferencePrior(1.0e6, x_ref); algorithm = ADMM(), maxit = 30)
        @test Array(reconstruct(acq, method; config)) ≈ x_ref rtol = 1.0e-6
    end

    @testset "BoxConstraint, split = $split" for split in (false, true)
        ksp = NamedDimsArray{(:kx, :ky, :coil, :slice)}(randn(ComplexF64, n, n, nc, 2))
        maps = NamedDimsArray{(:x, :y, :coil)}(smaps)
        acq = AcquisitionInfo(ksp; sensitivity_maps = maps)
        method = IterativeReconstruction(
            BoxConstraint(0.0, 0.01; complex_handling = :real), L1Image(1.0e-3); algorithm = ADMM(), maxit = 20,
        )
        img = reconstruct(acq, method; config = ReconstructionConfig(config; disable_task_splitting = !split))
        @test maximum(real, Array(img)) ≈ 0.01 rtol = 1.0e-3
    end
end

@testitem "Low-rank operator on a named image with batch dimensions" tags = [:regularization, :low_rank] setup = [RegTestSetup] begin
    x = NamedDimsArray{(:x, :y, :time, :echo)}(rand(ComplexF32, 4, 4, 5, 2))
    op = get_operator(LowRank(0.1; column_dim = :time), x; threaded = false)
    @test op isa Ristretto.NamedDimsOp
    @test dimnames(op) == ((:space, :time, :echo), (:x, :y, :time, :echo))
    y = op * x
    @test dimnames(y) == (:space, :time, :echo)
    # One Casorati matrix (space × time) per echo.
    for e in 1:2
        @test unname(y)[:, :, e] == reshape(unname(x)[:, :, :, e], 16, 5)
    end
end

@testitem "The SPIRiT consistency operator is copied with its own buffers" tags = [:regularization, :operators, :parallel_imaging] begin
    using Test
    using Ristretto
    using Ristretto.AbstractOperators

    op = Ristretto.SPIRiTConsistencyOp(rand(ComplexF32, 8, 8, 2, 2), 8, 8; threaded = false)
    copied = AbstractOperators.copy_operator(op; threaded = false)
    @test typeof(copied) == typeof(op)
    @test copied.G_fft == op.G_fft && copied.G_fft !== op.G_fft
    @test copied.acc !== op.acc
    x = rand(ComplexF32, 8, 8, 2)
    @test copied * x ≈ op * x
    @test copied' * x ≈ op' * x
end
