using TestItems

@testsnippet RegReconCine begin
    using Test
    using Ristretto
    using NamedDims
    using Random

    Random.seed!(42)
    nx, ny, nt = 16, 16, 6
    img = zeros(ComplexF32, nx, ny, nt)
    for t in 1:nt
        img[4:12, 4:12, t] .= 1 + 0.2f0 * t
        img[6:8, 6:8, t] .= 2
    end

    ksp = zeros(ComplexF32, nx, ny, nt)
    for t in 1:nt
        acq_t = AcquisitionInfo(is3D = false, image_size = (nx, ny))
        ksp[:, :, t] = simulate_acquisition(img[:, :, t], acq_t; inverse_crime_check = false, keep_sensitivity_maps = true).kspace_data
    end
    acq = AcquisitionInfo(NamedDimsArray{(:kx, :ky, :time)}(ksp); is3D = false)

    # Unsplit on both sides: the host would otherwise split a spatial term over the frames,
    # and each frame's own scale changes the problem it solves.
    device_reconstruct(a, reg) =
        reconstruct(a, IterativeReconstruction(reg; maxit = 10); disable_task_splitting = true, verbosity = Silent())
end

@testitem "Regularization terms in reconstruction" tags = [:regularization, :integration] setup = [TestHelpers, RegReconCine] begin
    using LinearAlgebra
    using Ristretto: Regularization
    using Ristretto.AbstractOperators

    relerr(x) = relative_error(Array(x), img)

    @testset "LocallyLowRank" begin
        @test relerr(
            reconstruct(
                acq, IterativeReconstruction(LocallyLowRank(0.02f0; block_size = 4, column_dim = 3), maxit = 60); verbosity = Silent()
            )
        ) < 0.1
    end

    @testset "TemporalTotalVariation" begin
        @test relerr(
            reconstruct(
                acq, IterativeReconstruction(TemporalTotalVariation(0.02f0; time_dim = 3), maxit = 100); verbosity = Silent()
            )
        ) < 0.1
    end

    @testset "L+S with LocallyLowRank and TemporalTotalVariation components" begin
        components = (
            Component(:lowrank, LocallyLowRank(0.02f0; block_size = 4, column_dim = 3)),
            Component(:sparse, TemporalTotalVariation(0.02f0; time_dim = 3)),
        )
        img_recon = reconstruct(acq, IterativeReconstruction(components...; maxit = 100); verbosity = Silent())
        @test img_recon isa ReconImage
        @test relerr(img_recon) < 0.2
    end

    @testset "L+S with LowRank and L1Image components" begin
        components = (
            Component(:lowrank, LowRank(0.02f0; column_dim = 3)),
            Component(:sparse, L1Image(0.02f0)),
        )
        img_recon = reconstruct(acq, IterativeReconstruction(components...; maxit = 100); verbosity = Silent())
        @test img_recon isa ReconImage
        @test relerr(img_recon) < 0.2
    end

    # Two components whose operators are both non-tight (here `LowRank`'s reshape and the finite
    # difference of temporal TV) must prepare for an algorithm: an operator claims
    # `is_AAc_diagonal == true` only when it has a `diag_AAc` method to back the claim.
    @testset "LowRank + TemporalTotalVariation components" begin
        components = (
            Component(:lowrank, LowRank(0.02f0; column_dim = 3)),
            Component(:sparse, TemporalTotalVariation(0.02f0; time_dim = 3)),
        )
        img_recon = reconstruct(acq, IterativeReconstruction(components...; maxit = 100); verbosity = Silent())
        @test img_recon isa ReconImage
        @test relerr(img_recon) < 0.2
    end
end

# The device runs take one regularizer per distinct device code path (operator and proximal
# function). Terms whose operator and function both appear here are left out:
# AnisotropicTotalVariation (the TotalVariation gradient with the NormL1 of TemporalTotalVariation),
# SecondOrderTotalVariation (the batched gradient of TotalGeneralizedVariation), L0Wavelet (the
# wavelet of L1Wavelet with the hard threshold of L0Image) and MultiScaleLowRank (the block nuclear
# norm of LocallyLowRank, averaged by the ProximalAverage that the ALOHA-weighted StructuredLowRank
# device run covers).
@testitem "Regularization terms in reconstruction: device runs, low rank" tags = [:regularization, :integration, :gpu, :low_rank, :slow] setup = [RegReconCine, GpuEnvSetup, GpuHelpers] begin
    @testset "on a device: $(nameof(typeof(reg)))" for reg in (
            LocallyLowRank(0.02f0; block_size = 4, column_dim = 3),
            LowRank(0.02f0; column_dim = 3),
        )
        test_on_devices(a -> device_reconstruct(a, reg), acq; rtol = 1.0e-3)
    end
    # A rank projection of a nearly degenerate spectrum is not continuous in its input, so the
    # device's full SVD and the host's truncated one part ways by more than rounding.
    @testset "on a device: LowRank(; max_rank)" begin
        test_on_devices(a -> device_reconstruct(a, LowRank(; max_rank = 3, column_dim = 3)), acq; rtol = 5.0e-2)
    end
end

@testitem "Regularization terms in reconstruction: device runs, temporal and pointwise" tags = [:regularization, :integration, :gpu, :slow] setup = [RegReconCine, GpuEnvSetup, GpuHelpers] begin
    @testset "on a device: $(nameof(typeof(reg)))" for reg in (
            TemporalTotalVariation(0.02f0; time_dim = 3),
            L1TemporalFourier(0.02f0; time_dim = 3),
            JointSparsity(0.02f0; group_dim = 3),
            L0Image(; threshold = 1.0e-3),
            NonNegative(; complex_handling = :real),
        )
        test_on_devices(a -> device_reconstruct(a, reg), acq; rtol = 1.0e-3)
    end
end

# EdgePreservingRoughness is the one smooth term: its Huber potential takes the gradient path of
# the solver rather than a proximal step.
@testitem "Regularization terms in reconstruction: device runs, spatial" tags = [:regularization, :integration, :gpu, :total_variation, :wavelet, :slow] setup = [RegReconCine, GpuEnvSetup, GpuHelpers] begin
    @testset "on a device: $(nameof(typeof(reg)))" for reg in (
            TotalVariation(0.02f0; dims = 2),
            TotalGeneralizedVariation(0.02f0; dims = 2),
            EdgePreservingRoughness(0.02f0; dims = 2),
            L1Wavelet(0.02f0; dims = 2),
        )
        test_on_devices(a -> device_reconstruct(a, reg), acq; rtol = 1.0e-3)
    end
end
