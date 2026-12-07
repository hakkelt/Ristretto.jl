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

    @testset "the default is KSpaceNoiseScaling" begin
        @test ReconstructionConfig().scaling == KSpaceNoiseScaling()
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
        # Medians of device-computed images: rounding moves which value is the median.
        @test get_scale(KSpaceNoiseScaling(), dacq, dx̂, dA) ≈ get_scale(KSpaceNoiseScaling(), noisy, noisy_x̂, A) rtol = 1.0e-3
    end
    @testset "one mask per frame: $(backend.name)" for backend in fft_backends()
        rng = Xoshiro(5)
        n, nc, nt, ns = 32, 4, 3, 12
        mask() = (m = falses(n); m[randperm(rng, n)[1:ns]] .= true; m)
        cine = Ristretto.CartesianAcquisitionInfo(
            randn(rng, ComplexF32, n, ns, nc, nt); is3D = false, image_size = (n, n),
            subsampling = [(:, mask()) for _ in 1:nt], sensitivity_maps = randn(rng, ComplexF32, n, n, nc)
        )
        cA = get_encoding_operator(cine; threaded = false)
        dcine = to_device(backend, cine)
        dcA = get_encoding_operator(dcine; threaded = false)
        @test get_scale(KSpaceNoiseScaling(), dcine, nothing, dcA) ≈ get_scale(KSpaceNoiseScaling(), cine, nothing, cA) rtol = 1.0e-3
    end
end
@testitem "KSpaceNoiseScaling" tags = [:reconstruction, :sensitivity_maps, :nfft] begin
    using Ristretto
    using Ristretto: get_scale, get_encoding_operator, _measurement, unname, NonCartesianAcquisitionInfo, parts, GAUSSIAN_MAD
    using GeometricMedicalPhantoms, NamedDims
    using LinearAlgebra, Random, Statistics

    nx, ny, nc = 64, 64, 6
    img = create_shepp_logan_phantom(nx, ny, :axial; ti = MRISheppLoganIntensities(), eltype = ComplexF32)
    smaps = coil_sensitivities((nx, ny), nc)
    pattern = create_sampling_pattern(UniformRandomSampling(3.0; center_fraction = 0.1), (nx, ny))
    cart = simulate_acquisition(img, AcquisitionInfo(is3D = false, sensitivity_maps = smaps, subsampling = pattern); inverse_crime_check = false, keep_sensitivity_maps = true)
    nsamp, nspokes = 128, 64
    traj = zeros(Float32, 2, nsamp, nspokes)
    for s in 1:nspokes, q in 1:nsamp
        θ = (s - 1) * π / nspokes
        r = (q - 1 - nsamp / 2) / nsamp
        traj[:, q, s] .= r .* (cos(θ), sin(θ))
    end
    radial = simulate_acquisition(img, NonCartesianAcquisitionInfo(trajectory = traj, image_size = (nx, ny), sensitivity_maps = smaps); keep_sensitivity_maps = true, inverse_crime_check = false)
    single = simulate_acquisition(img, AcquisitionInfo(is3D = false, image_size = (nx, ny), subsampling = pattern); inverse_crime_check = false)

    # MAD standard deviation of the nonzero real and imaginary parts.
    part_std(v) = median(abs.(filter(!iszero, vcat(real.(v), imag.(v))))) / GAUSSIAN_MAD
    adjoint_std(A, k) = part_std(vec(unname(A' * _measurement(k))))
    with_kspace(acq, f) = AcquisitionInfo(acq; kspace_data = (z = copy(acq.kspace_data); unname(z) .= f(unname(z)); z))

    # White noise strong enough to dominate the phantom's outer k-space, the rule's premise, on the
    # measured samples only. Returns the noisy acquisition, its operator and the noise's own adjoint
    # standard deviation.
    function with_noise(acq)
        k = unname(acq.kspace_data)
        n = randn(Xoshiro(9), ComplexF32, size(k)) .* (0.3f0 * maximum(abs, k)) .* .!iszero.(k)
        noisy = with_kspace(acq, z -> z .+ n)
        A = get_encoding_operator(noisy; threaded = false)
        return noisy, A, adjoint_std(A, with_kspace(acq, _ -> n).kspace_data)
    end

    @testset "the factor is the noise standard deviation of the adjoint image: $name" for (name, acq) in (
            "Cartesian SENSE" => cart, "Cartesian coil images" => AcquisitionInfo(cart; sensitivity_maps = nothing),
            "radial SENSE" => radial, "single coil" => single,
        )
        noisy, A, truth = with_noise(acq)
        @test get_scale(KSpaceNoiseScaling(), noisy, nothing, A) ≈ truth rtol = 0.1
    end

    @testset "k-space rounded to integers, noise about one unit" begin
        # The k-space an integer ADC stores: the plain MAD of such samples is an integer itself.
        coil = AcquisitionInfo(cart; sensitivity_maps = nothing)
        k = unname(coil.kspace_data)
        mask = .!iszero.(k)
        σ = 0.8
        noisy = k .* (2 / maximum(abs, k)) .+ randn(Xoshiro(3), ComplexF64, size(k)) .* σ
        acq = with_kspace(coil, _ -> ComplexF32.(round.(real.(noisy)) .+ im .* round.(imag.(noisy))) .* mask)
        A = get_encoding_operator(acq; threaded = false)
        unit = with_kspace(coil, _ -> randn(Xoshiro(4), ComplexF32, size(k)) .* sqrt(2.0f0) .* mask)
        # The estimate is of the noise before rounding, each part of variance σ²/2. About a third of
        # the measured samples are 0 in both parts.
        expected = σ / sqrt(2) * adjoint_std(A, unit.kspace_data)
        @test get_scale(KSpaceNoiseScaling(), acq, nothing, A) ≈ expected rtol = 0.1

        # Noise below the rounding step leaves most parts zero, which the fit cannot resolve.
        faint = with_kspace(coil, _ -> ComplexF32.(round.(0.2 .* randn(Xoshiro(5), ComplexF64, size(k)))) .* mask)
        Af = get_encoding_operator(faint; threaded = false)
        x̂f = Af' * _measurement(faint.kspace_data)
        @test (@test_logs (:warn, r"below one unit") get_scale(KSpaceNoiseScaling(), faint, x̂f, Af)) == get_scale(QuantileScaling(0.99), faint, x̂f, Af)

        # Large integer parts cost no more than small ones, and match the plain MAD there.
        big = abs.(round.(1.0e8 .* randn(Xoshiro(6), 10_000)))
        @test Ristretto._gaussian_std_from_integers(copy(big)) ≈ Ristretto._gaussian_std_from_mad(copy(big)) rtol = 1.0e-3
    end

    @testset "per-frame partitioned k-space" begin
        counts = [40, 48, 40, 48]
        nt, ns = length(counts), 128
        golden = Float32(π * (3 - sqrt(5)))
        r = (-(ns ÷ 2):(ns - ns ÷ 2 - 1)) ./ ns
        spokes(m, f) = Float32.(stack(vcat((r .* cos(golden * k))', (r .* sin(golden * k))') for k in f:(f + m - 1)))
        first_spoke = cumsum([0; counts[1:(end - 1)]])
        tparts = [NamedDimsArray{(:coord, :sample, :spoke)}(spokes(counts[t], first_spoke[t])) for t in 1:nt]
        ptraj = PartitionedArray(tparts; ragged_dim = 3, dimnames = (:coord, :sample, :spoke, :time))
        frames = NamedDimsArray{(:x, :y, :time)}(stack(fill(img, nt)))
        template = NonCartesianAcquisitionInfo(; trajectory = ptraj, sensitivity_maps = NamedDimsArray{(:x, :y, :coil)}(smaps), image_size = (nx, ny))
        pacq = simulate_acquisition(frames, template; inverse_crime_check = false, keep_sensitivity_maps = true)
        k = pacq.kspace_data
        σ = 0.3f0 * maximum(p -> maximum(abs, unname(p)), parts(k))
        noise = [randn(Xoshiro(t), ComplexF32, size(p)) .* σ for (t, p) in enumerate(parts(k))]
        partitioned(f) = PartitionedArray([NamedDimsArray{dimnames(p)}(f(unname(p), n)) for (p, n) in zip(parts(k), noise)]; ragged_dim = k.ragged_dim, dimnames = k.dimnames)
        noisy = AcquisitionInfo(pacq; kspace_data = partitioned(+))
        A = get_encoding_operator(noisy; threaded = false)
        @test get_scale(KSpaceNoiseScaling(), noisy, nothing, A) ≈ adjoint_std(A, partitioned((_, n) -> n)) rtol = 0.1
    end

    @testset "degree-1 homogeneous in the data" begin
        noisy, A, _ = with_noise(cart)
        c = 4.0f0
        scaled = AcquisitionInfo(noisy; kspace_data = c .* noisy.kspace_data)
        @test get_scale(KSpaceNoiseScaling(), scaled, nothing, A) ≈ c * get_scale(KSpaceNoiseScaling(), noisy, nothing, A) rtol = 1.0e-5
    end

    @testset "falls back to QuantileScaling(0.99) when the outer k-space holds no noise" begin
        A = get_encoding_operator(cart; threaded = false)
        zero_data = AcquisitionInfo(cart; kspace_data = zero(cart.kspace_data))
        x̂ = A' * _measurement(zero_data.kspace_data)
        @test (@test_logs (:warn, r"every k-space sample at \|k\| ≥ 0.4 is zero") get_scale(KSpaceNoiseScaling(), zero_data, x̂, A)) == get_scale(QuantileScaling(0.99), zero_data, x̂, A)
        inner = NonCartesianAcquisitionInfo(radial.kspace_data; trajectory = 0.5f0 .* traj, image_size = (nx, ny), sensitivity_maps = smaps)
        Ai = get_encoding_operator(inner; threaded = false)
        x̂i = Ai' * _measurement(inner.kspace_data)
        @test (@test_logs (:warn, r"no k-space sample lies at \|k\| ≥ 0.4") get_scale(KSpaceNoiseScaling(), inner, x̂i, Ai)) == get_scale(QuantileScaling(0.99), inner, x̂i, Ai)
        @test_throws "rmin must lie in (0, 0.5)" KSpaceNoiseScaling(rmin = 0.5)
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
