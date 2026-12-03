@testsnippet ScalingRulesCase begin
    using Ristretto
    using Ristretto: get_encoding_operator, _measurement
    using Random
    using GeometricMedicalPhantoms

    nx, ny, nc = 32, 32, 4
    img_true = create_shepp_logan_phantom(nx, ny, :axial; ti = MRISheppLoganIntensities(), eltype = ComplexF32)
    smaps = coil_sensitivities((nx, ny), nc)
    pattern = create_sampling_pattern(UniformRandomSampling(3.0; center_fraction = 0.1), (nx, ny))
    acq = simulate_acquisition(img_true, AcquisitionInfo(is3D = false, sensitivity_maps = smaps, subsampling = pattern); inverse_crime_check = false, keep_sensitivity_maps = true)
    A = get_encoding_operator(acq; threaded = false)
    x̂ = A' * _measurement(acq.kspace_data)

    # Noisy data: on noiseless data the noise level is the FFT's rounding, which differs by library.
    noisy = AcquisitionInfo(acq; kspace_data = acq.kspace_data .+ 0.05f0 .* randn(Xoshiro(2), ComplexF32, size(acq.kspace_data)))
    noisy_x̂ = A' * _measurement(noisy.kspace_data)
end

@testitem "Scaling rules" tags = [:reconstruction] setup = [TestHelpers, ScalingRulesCase] begin
    using Ristretto
    using Ristretto: get_scale, get_encoding_operator, _measurement, _quantile_select!
    using LinearAlgebra, Random, Statistics

    @testset "the default is QuantileScaling" begin
        @test ReconstructionConfig().scaling == QuantileScaling()
        @test QuantileScaling().p == 0.99
        @test_throws ArgumentError QuantileScaling(0.0)
        @test_throws ArgumentError QuantileScaling(1.5)
        @test_throws ArgumentError KSpaceNormScaling(0)
    end

    @testset "every data-dependent scale is degree-1 homogeneous in the data" begin
        # A power of two scales every Float32 exactly, so no rounding separates the two sides.
        c = 4.0f0
        acq_c = AcquisitionInfo(acq; kspace_data = c .* acq.kspace_data)
        x̂_c = A' * _measurement(acq_c.kspace_data)
        for s in (
                QuantileScaling(), QuantileScaling(0.9), BartScaling(), MaxScaling(), StdScaling(),
                NoiseLevelScaling(), MeasurementBasedScaling(), KSpaceNormScaling(),
            )
            @test get_scale(s, acq_c, x̂_c, A) ≈ c * get_scale(s, acq, x̂, A) rtol = 1.0e-5
        end
        # The system-matrix rule reads the operator only.
        @test get_scale(SystemMatrixBasedScaling(), acq_c, x̂_c, A) == get_scale(SystemMatrixBasedScaling(), acq, x̂, A)
    end

    @testset "each rule computes what it names" begin
        a = abs.(vec(x̂))
        @test get_scale(QuantileScaling(), acq, x̂, A) == quantile(a, 0.99)
        @test get_scale(MaxScaling(), acq, x̂, A) == maximum(a)
        @test get_scale(StdScaling(), acq, x̂, A) ≈ std(vec(x̂)) rtol = 1.0e-5
        @test get_scale(KSpaceNormScaling(), acq, x̂, A) ≈ norm(acq.kspace_data) / 100 rtol = 1.0e-6
        # A unitary operator has trace(𝒜ᴴ𝒜)/N = 1, whatever the probes.
        @test get_scale(SystemMatrixBasedScaling(), acq, x̂, Ristretto.AbstractOperators.Eye(ComplexF32, size(x̂))) ≈ 1
        # The noise level of pure noise is its (complex) standard deviation.
        σ = 0.3f0
        noise = σ .* randn(Xoshiro(1), ComplexF32, 256, 256)
        @test get_scale(NoiseLevelScaling(), acq, noise, nothing) ≈ σ rtol = 0.03
    end

    @testset "the subsampled quantile tracks the exact one, and ignores a few hot voxels" begin
        v = abs.(randn(Xoshiro(2), ComplexF32, 128, 64, 64))
        q = get_scale(QuantileScaling(), acq, v, nothing)
        @test q ≈ quantile(vec(v), 0.99) rtol = 0.01
        hot = copy(v)
        hot[randperm(Xoshiro(3), length(v))[1:(length(v) ÷ 1000)]] .= 100 * maximum(v)
        @test get_scale(QuantileScaling(), acq, hot, nothing) ≈ q rtol = 0.02
        @test get_scale(MaxScaling(), acq, hot, nothing) > 50 * q
        stride(k, n) = Ristretto._coprime_prime_stride(k, n)
        @test stride.(0:12, 1) == [3, 3, 3, 3, 5, 5, 7, 7, 11, 11, 11, 11, 13]
        # Never a factor of the length, so it never aliases with an axis: 192 = 2⁶·3, 385 = 5·7·11.
        @test stride(2, 192 * 192 * 8) == 5
        @test stride(5, 385) == 13
        @test get_scale(QuantileScaling(1), acq, hot, nothing) == maximum(hot)
    end

    @testset "reconstruction is equivariant to the data's intensity under the default" begin
        method = IterativeReconstruction(L1Image(0.01); maxit = 10, reltol = 0.0)
        x1 = reconstruct(acq, method; verbosity = Silent(), threaded = false)
        c = 250.0f0
        x2 = reconstruct(AcquisitionInfo(acq; kspace_data = c .* acq.kspace_data), method; verbosity = Silent(), threaded = false)
        @test x2 ≈ c .* x1 rtol = 1.0e-5
    end
end

@testitem "Scaling rules: device runs" tags = [:reconstruction, :gpu] setup = [ScalingRulesCase, GpuEnvSetup, GpuHelpers] begin
    using Ristretto
    using Ristretto: get_scale, get_encoding_operator, _measurement

    isempty(fft_backends()) && @test_skip "no device backend"
    @testset "a device acquisition gets the host's scale: $(backend.name)" for backend in fft_backends()
        dacq = to_device(backend, noisy)
        dA = get_encoding_operator(dacq; threaded = false)
        dx̂ = dA' * _measurement(dacq.kspace_data)
        for s in (
                QuantileScaling(), BartScaling(), MaxScaling(), StdScaling(), NoiseLevelScaling(),
                MeasurementBasedScaling(), KSpaceNormScaling(), SystemMatrixBasedScaling(),
            )
            @test get_scale(s, dacq, dx̂, dA) ≈ get_scale(s, noisy, noisy_x̂, A) rtol = 1.0e-4
        end
    end
end
@testitem "a custom Scaling implements get_scale" tags = [:reconstruction] begin
    using Ristretto
    using Statistics: median

    struct MedianScaling <: Ristretto.Scaling end
    Ristretto.get_scale(::MedianScaling, acq_data, x₀, 𝒜) = median(abs, unname(x₀))

    nx, ny = 32, 32
    img = ComplexF32.([exp(-((x - 16)^2 + (y - 16)^2) / 60) for x in 1:nx, y in 1:ny])
    acq = simulate_acquisition(
        img, AcquisitionInfo(; is3D = false, image_size = (nx, ny)); inverse_crime_check = false
    )
    method = IterativeReconstruction(L1Image(1.0f-2); maxit = 5)
    x_custom = reconstruct(acq, method; scaling = MedianScaling())
    x_fixed = reconstruct(acq, method; scaling = FixedScaling(median(abs, unname(reconstruct(acq)))))
    @test unname(x_custom) ≈ unname(x_fixed)

    for name in (
            :get_scale, :get_subsampled_fourier_operator, :model_encoding_operator,
            :BlockNuclearNorm, :DenoiserProx,
        )
        @test Base.ispublic(Ristretto, name)
        @test Docs.hasdoc(Ristretto, name)
    end
end
