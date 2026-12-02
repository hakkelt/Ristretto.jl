@testitem "Density compensation on Cartesian errors" tags = [:acquisition, :density_compensation] begin
    using Ristretto: CartesianAcquisitionInfo
    using Test
    using Ristretto
    using Ristretto: get_encoding_operator

    nx, ny = 16, 16
    ksp = zeros(ComplexF32, nx, ny)
    acq = CartesianAcquisitionInfo(ksp; is3D = false)
    @test_throws ArgumentError density_compensation(acq)
    @test_throws ArgumentError density_compensation(acq; method = VoronoiDCF())
end

@testitem "PipeMenonDCF density compensation" tags = [:acquisition, :nfft, :density_compensation] begin
    using Test
    using Ristretto
    using Ristretto: get_encoding_operator, NonCartesianAcquisitionInfo
    using NamedDims

    nsamp, nspokes = 32, 16
    traj = zeros(Float32, 2, nsamp, nspokes)
    for s in 1:nspokes
        θ = Float32((s - 1) * π / nspokes)
        for k in 1:nsamp
            r = Float32((k - 1 - nsamp / 2) / nsamp * 0.99)
            traj[1, k, s] = r * cos(θ)
            traj[2, k, s] = r * sin(θ)
        end
    end

    acq = NonCartesianAcquisitionInfo(
        trajectory = traj,
        image_size = (32, 32),
    )
    @test isnothing(acq.dcf)

    acq_dcf = density_compensation(acq; method = PipeMenonDCF(maxit = 15))
    @test !isnothing(acq_dcf.dcf)
    @test size(acq_dcf.dcf) == (nsamp, nspokes)
    @test eltype(acq_dcf.dcf) === Float32
    @test all(acq_dcf.dcf .> 0)

    # NamedDims preservation
    traj_named = NamedDimsArray{(:coord, :kx, :ky)}(traj)
    acq_named = NonCartesianAcquisitionInfo(
        trajectory = traj_named,
        image_size = (32, 32),
    )
    acq_named_dcf = density_compensation(acq_named)
    @test acq_named_dcf.dcf isa NamedDimsArray
    @test dimnames(acq_named_dcf.dcf) == (:kx, :ky)
end

@testitem "Warm-start curvature is the Rayleigh quotient with and without a dcf" tags = [:reconstruction, :nfft, :density_compensation, :opnorm] begin
    using Ristretto: NonCartesianAcquisitionInfo, get_encoding_operator, ReconstructionConfig,
        _adjoint_measurement, _warm_start_scale_proxy
    using LinearAlgebra: dot
    using Random: Xoshiro

    nsamp, nspokes = 32, 16
    traj = zeros(Float32, 2, nsamp, nspokes)
    for s in 1:nspokes, k in 1:nsamp
        θ = Float32((s - 1) * π / nspokes)
        r = Float32((k - 1 - nsamp / 2) / nsamp * 0.99)
        traj[1, k, s] = r * cos(θ)
        traj[2, k, s] = r * sin(θ)
    end
    ksp = randn(Xoshiro(4), ComplexF32, nsamp, nspokes)
    acq = NonCartesianAcquisitionInfo(ksp; trajectory = traj, image_size = (32, 32))
    config = ReconstructionConfig()
    for a in (acq, density_compensation(acq))
        𝒜 = get_encoding_operator(a; threaded = false)
        x̂ = 𝒜' * a.kspace_data
        rayleigh = real(dot(x̂, 𝒜' * (𝒜 * x̂))) / real(dot(x̂, x̂))
        @test _warm_start_scale_proxy(𝒜, x̂, config, _adjoint_measurement(a)) ≈ rayleigh rtol = 1.0e-3
    end
    # With a dcf, `𝒜'` is not a multiple of the adjoint, so the one-application form is not used.
    @test isnothing(_adjoint_measurement(density_compensation(acq)))
end

@testitem "VoronoiDCF density compensation" tags = [:acquisition, :density_compensation] begin
    using Test
    using Ristretto
    using Ristretto: get_encoding_operator, NonCartesianAcquisitionInfo
    using NamedDims

    nsamp, nspokes = 32, 16
    traj = zeros(Float32, 2, nsamp, nspokes)
    for s in 1:nspokes
        θ = Float32((s - 1) * π / nspokes)
        for k in 1:nsamp
            r = Float32((k - 1 - nsamp / 2) / nsamp * 0.99)
            traj[1, k, s] = r * cos(θ)
            traj[2, k, s] = r * sin(θ)
        end
    end

    acq = NonCartesianAcquisitionInfo(
        trajectory = traj,
        image_size = (32, 32),
    )
    acq_vor = density_compensation(acq; method = VoronoiDCF())
    @test !isnothing(acq_vor.dcf)
    @test size(acq_vor.dcf) == (nsamp, nspokes)
    @test eltype(acq_vor.dcf) === Float32
    @test all(acq_vor.dcf .> 0)

    # The k = 0 sample of every spoke sits at the same point (as +0.0 and -0.0). Those samples share
    # one Voronoi cell and split it, so the cells still tile the bounds exactly and the shared
    # sample weighs less than its neighbors along the spoke.
    raw = Ristretto.density_compensation(VoronoiDCF(; edge_correction = false), traj, (32, 32))
    k0 = nsamp ÷ 2 + 1
    @test all(iszero, traj[:, k0, :])
    @test sum(Float64, raw) ≈ 1 rtol = 1.0e-5
    @test all(raw[k0, :] .≈ raw[k0, 1])
    @test all(raw[k0, :] .< raw[k0 + 1, :])

    # 3D trajectory with VoronoiDCF throws ArgCheck error
    traj_3d = zeros(Float32, 3, nsamp, nspokes)
    acq_3d = NonCartesianAcquisitionInfo(
        trajectory = traj_3d,
        image_size = (32, 32, 32),
    )
    @test_throws ArgumentError density_compensation(acq_3d; method = VoronoiDCF())
end

@testmodule RadialDCFCase begin
    using Ristretto
    using Ristretto: get_encoding_operator, NonCartesianAcquisitionInfo
    using GeometricMedicalPhantoms: create_shepp_logan_phantom, MRISheppLoganIntensities

    export radial_dcf_case

    # A 32×32 Shepp-Logan phantom sampled on 32 radial spokes of 64 samples, evenly spaced in angle.
    function radial_dcf_case()
        nx, ny = 32, 32
        img_true = create_shepp_logan_phantom(nx, ny, :axial; ti = MRISheppLoganIntensities(), eltype = ComplexF32)

        nsamp, nspokes = 64, 32
        traj = zeros(Float32, 2, nsamp, nspokes)
        for s in 1:nspokes
            θ = Float32((s - 1) * π / nspokes)
            for k in 1:nsamp
                r = Float32((k - 1 - nsamp / 2) / nsamp * 0.99)
                traj[1, k, s] = r * cos(θ)
                traj[2, k, s] = r * sin(θ)
            end
        end

        acq_dummy = NonCartesianAcquisitionInfo(
            zeros(ComplexF32, nsamp, nspokes);
            trajectory = traj,
            image_size = (nx, ny),
        )
        𝒜 = get_encoding_operator(acq_dummy)
        ksp = 𝒜 * img_true

        acq = NonCartesianAcquisitionInfo(
            ksp;
            trajectory = traj,
            image_size = (nx, ny),
        )
        return img_true, acq
    end
end

@testitem "DCF radial reconstruction accuracy" tags = [:reconstruction, :nfft, :quality, :density_compensation] setup = [RadialDCFCase] begin
    using Test
    using Ristretto
    using LinearAlgebra

    nx, ny = 32, 32
    img_true, acq = radial_dcf_case()

    acq_pm = density_compensation(acq; method = PipeMenonDCF(maxit = 20))
    @test !isnothing(acq_pm.dcf)
    rec_pm = reconstruct(acq_pm, DirectReconstruction(); verbosity = Silent())
    @test size(rec_pm) == (nx, ny)

    acq_vor = density_compensation(acq; method = VoronoiDCF())
    @test !isnothing(acq_vor.dcf)
    rec_vor = reconstruct(acq_vor, DirectReconstruction(); verbosity = Silent())
    @test size(rec_vor) == (nx, ny)

    # Both DCF reconstructions should correlate highly with ground truth
    corr_pm = abs(dot(vec(rec_pm), vec(img_true))) / (norm(rec_pm) * norm(img_true))
    corr_vor = abs(dot(vec(rec_vor), vec(img_true))) / (norm(rec_vor) * norm(img_true))
    @test corr_pm > 0.85
    @test corr_vor > 0.85
end

@testitem "DCF radial reconstruction accuracy: device runs" tags = [:reconstruction, :nfft, :quality, :gpu, :density_compensation] setup = [RadialDCFCase, GpuEnvSetup, GpuHelpers] begin
    using Test
    using Ristretto

    _, acq = radial_dcf_case()
    acq_pm = density_compensation(acq; method = PipeMenonDCF(maxit = 20))
    acq_vor = density_compensation(acq; method = VoronoiDCF())
    rec_pm = reconstruct(acq_pm; verbosity = Silent())

    # On a device, PipeMenonDCF iterates on the device's NFFT and VoronoiDCF is computed on the
    # host; either way the weights land in the k-space's storage, and the gridding and the
    # iterative solve run on the device's NFFT.
    for backend in fft_backends()
        @testset "$(backend.name) weights" begin
            acq_d = to_device(backend, acq)
            for (method, host) in ((PipeMenonDCF(maxit = 20), acq_pm), (VoronoiDCF(), acq_vor))
                dev = density_compensation(acq_d; method)
                @test _is_device(dev.dcf)
                @test dev.kspace_data === acq_d.kspace_data
                @test _relerr(_values(dev.dcf), _values(host.dcf)) < 1.0e-3
                if method isa PipeMenonDCF
                    rec = reconstruct(dev; verbosity = Silent())
                    @test _is_device(rec)
                    @test _relerr(_values(rec), _values(rec_pm)) < 1.0e-4
                end
            end
        end
    end
    test_on_devices(acq; rtol = 1.0e-3) do a
        reconstruct(a, IterativeReconstruction(TotalVariation(1.0e-3; dims = 2); maxit = 5); verbosity = Silent())
    end
end

@testitem "DCF edge correction" tags = [:acquisition, :nfft, :density_compensation] begin
    using Test
    using Ristretto
    using NamedDims

    traj = radial_trajectory(128, 64; ordering = GoldenAngle())
    unnamed(a) = a isa NamedDimsArray ? parent(a) : a

    # How far the outermost weight of each spoke sits from the ramp the interior is on, as a
    # fraction of it: a smooth continuation gives ≈ 0.
    function edge_deviation(w)
        return [
            let predicted = 2 * Float64(w[6, s]) - Float64(w[7, s])
                abs(Float64(w[1, s]) - predicted) / abs(predicted)
            end for s in axes(w, 2)
        ]
    end

    @testset "the jump at the end of each readout is removed" begin
        # Voronoi's unbounded outer cell is the extreme case (tens of times the right weight);
        # Pipe-Menon's one-sided neighbourhood is milder but still well off the ramp.
        for (method, raw_deviation) in ((VoronoiDCF, 0.4), (PipeMenonDCF, 0.15))
            raw = unnamed(Ristretto.density_compensation(method(; edge_correction = false), traj, (128, 128)))
            fixed = unnamed(Ristretto.density_compensation(method(), traj, (128, 128)))

            @test maximum(edge_deviation(raw)) > raw_deviation
            @test maximum(edge_deviation(fixed)) < 0.1
            @test all(>=(0), fixed)
        end
    end

    @testset "only the ends of a readout are touched" begin
        raw = unnamed(Ristretto.density_compensation(VoronoiDCF(; edge_correction = false), traj, (128, 128)))
        fixed = unnamed(Ristretto.density_compensation(VoronoiDCF(), traj, (128, 128)))
        @test fixed[4:(end - 3), :] == raw[4:(end - 3), :]
    end

    @testset "correct_dcf_edges extrapolates the trend and leaves a short readout alone" begin
        ramp = repeat(Float64.(1:20), 1, 3)
        ramp[1, :] .= 99.0
        ramp[end, :] .= -5.0
        fixed = correct_dcf_edges(ramp; edge_samples = 1, fit_samples = 5)
        @test fixed[1, :] ≈ fill(1.0, 3)
        @test fixed[end, :] ≈ fill(20.0, 3)
        @test fixed[2:(end - 1), :] == ramp[2:(end - 1), :]

        short = Float64.(1:8)
        @test correct_dcf_edges(short; edge_samples = 3, fit_samples = 8) === short
    end
end
