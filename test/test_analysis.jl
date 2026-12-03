@testitem "Pseudo-replica analysis and g-factor maps" tags = [:reconstruction, :acquisition, :analysis] begin
    using Ristretto: CartesianAcquisitionInfo
    using Test
    using Ristretto
    using LinearAlgebra
    using NamedDims
    using Random

    Nx, Ny = 16, 16
    img = NamedDimsArray{(:x, :y)}(ones(ComplexF32, Nx, Ny))
    acq = CartesianAcquisitionInfo(
        NamedDimsArray{(:kx, :ky)}(zeros(ComplexF32, Nx, Ny));
        is3D = false,
    )
    acq_sim = simulate_acquisition(img, acq; inverse_crime_check = false, keep_sensitivity_maps = true)

    # 1. Validation tests
    @test_throws ArgumentError pseudo_replica(acq_sim; replicas = 1)
    @test_throws ArgumentError pseudo_replica(acq_sim; replicas = 10, scaling = BartScaling())

    # 2. Fully sampled single-coil Cartesian: g-factor must be approximately 1.0 everywhere
    rng = Random.MersenneTwister(42)
    res = pseudo_replica(acq_sim; replicas = 100, noise_std = 1.0, rng)
    @test haskey(res, :mean)
    @test haskey(res, :std)
    @test haskey(res, :g_factor)
    for m in (res.mean, res.std, res.g_factor)
        @test m isa NamedDimsArray
        @test dimnames(m) == (:x, :y)
    end
    @test size(res.g_factor) == (Nx, Ny)

    # Theoretical noise std in image space for 16x16 with 1/sqrt(256)=1/16 scaling is 0.0625
    @test isapprox(unname(res.g_factor), ones(Float32, Nx, Ny); rtol = 0.15)
end

@testitem "Subspace reconstruction: T2 decay simulation with TemporalBasis" tags = [:reconstruction, :simulation, :signal_model, :analysis] begin
    using Ristretto: CartesianAcquisitionInfo
    using Test
    using Ristretto
    using LinearAlgebra
    using NamedDims

    Nx, Ny, Nt = 16, 16, 12
    K = 3

    # Generate synthetic T2-decay dynamic image series: img(x, y, t) = rho(x, y) * exp(-t / T2(x, y))
    rho = zeros(Float32, Nx, Ny)
    rho[4:12, 4:12] .= 1.0f0
    T2_map = fill(5.0f0, Nx, Ny) # T2 = 5 frames

    img_series = NamedDimsArray{(:x, :y, :time)}(zeros(ComplexF32, Nx, Ny, Nt))
    for t in 1:Nt
        img_series[:, :, t] = rho .* exp.(-(t - 1) ./ T2_map)
    end

    # Build low-dimensional temporal subspace basis from exponential decay dictionary
    T2_candidates = range(1.0f0, 20.0f0, length = 50)
    dict = zeros(Float32, Nt, length(T2_candidates))
    for (i, t2) in enumerate(T2_candidates)
        dict[:, i] = exp.(-(0:(Nt - 1)) ./ t2)
    end
    F_svd = svd(dict)
    Φ = Matrix{ComplexF32}(F_svd.U[:, 1:K]) # (Nt, K)

    # Simulate acquisition
    acq = CartesianAcquisitionInfo(
        NamedDimsArray{(:kx, :ky, :time)}(zeros(ComplexF32, Nx, Ny, Nt));
        is3D = false,
    )
    acq_sim = simulate_acquisition(img_series, acq; inverse_crime_check = false, keep_sensitivity_maps = true)

    # Reconstruct with subspace model
    method_subspace = IterativeReconstruction(;
        algorithm = CGNR(maxit = 20, tol = 1.0e-5),
        signal_model = TemporalBasis(Φ; time_dim = :time),
    )
    rec = reconstruct(acq_sim, method_subspace; verbosity = Silent())

    @test parent(rec) isa NamedDimsArray
    @test dimnames(rec) == (:x, :y, :time)
    @test size(rec) == (Nx, Ny, Nt)

    # Subspace model should reconstruct the series accurately
    mask = abs.(unname(img_series)) .> 0.1
    @test isapprox(unname(rec)[mask], unname(img_series)[mask]; rtol = 0.05)
end

@testitem "Pseudo-replica: non-Cartesian acquisition" tags = [:analysis, :nfft] begin
    using Test
    using Ristretto
    using Ristretto: NonCartesianAcquisitionInfo

    Nsamples, Nspokes, Nc = 48, 21, 4
    angles = range(0, π, length = Nspokes + 1)[1:Nspokes]
    r = range(-0.49, 0.49, length = Nsamples)
    traj = zeros(2, Nsamples, Nspokes)
    for s in 1:Nspokes
        traj[1, :, s] = r .* cos(angles[s])
        traj[2, :, s] = r .* sin(angles[s])
    end
    ksp = randn(ComplexF64, Nsamples, Nspokes, Nc) .* 0.01
    acq = NonCartesianAcquisitionInfo(ksp; trajectory = traj, image_size = (24, 24))

    # No fully sampled reference exists, so there is no g-factor; the noise maps are per coil
    # (no coil combination without sensitivity maps).
    out = pseudo_replica(acq; replicas = 4, noise_std = 1.0, scaling = NoScaling())
    @test isnothing(out.g_factor)
    @test size(out.std) == (24, 24, Nc)
    @test all(isfinite, out.std) && all(>(0), out.std)
end

@testitem "Pseudo-replica: acceleration from sample counts, SNR" tags = [:reconstruction, :acquisition, :analysis] begin
    using Test
    using Ristretto
    using NamedDims
    using Random

    # A zero-filled adjoint of R-fold subsampled data has noise σ₀/√R per voxel, so g = 1/R.
    nx, ny, nt = 16, 16, 2
    m1 = falses(ny); m1[1:2:end] .= true
    m2 = circshift(m1, 1)
    ksp = NamedDimsArray{(:kx, :ky, :time)}(zeros(ComplexF32, nx, count(m1), nt))
    acq = AcquisitionInfo(ksp; is3D = false, subsampling = [(:, m1), (:, m2)])
    res = pseudo_replica(acq; replicas = 200, rng = Random.Xoshiro(1))
    @test size(res.g_factor) == (nx, ny, nt)
    @test sum(res.g_factor) / length(res.g_factor) ≈ 0.5 rtol = 0.05
    @test res.snr ≈ abs.(res.mean) ./ res.std

    # 3D, one selector per axis: R = 4.
    k3 = NamedDimsArray{(:kx, :ky, :kz)}(zeros(ComplexF32, 8, 4, 4))
    acq3 = AcquisitionInfo(k3; is3D = true, subsampling = (:, 1:2:8, 1:2:8), image_size = (8, 8, 8))
    res3 = pseudo_replica(acq3; replicas = 100, rng = Random.Xoshiro(2))
    @test sum(res3.g_factor) / length(res3.g_factor) ≈ 0.25 rtol = 0.05
end

@testitem "Pseudo-replica: acceleration from sample counts, SNR: fully sampled reference" tags = [:reconstruction, :acquisition, :analysis] begin
    using Test
    using Ristretto
    using NamedDims
    using Random

    # With a fully sampled reference the g-factor needs no assumption on the maps: an adjoint coil
    # combination of R-fold data has g = 1/R, whatever the maps' scale. The analytic reference
    # assumes Σ|S|² = 1 and is off by the factor 2 of these maps.
    nx, ny = 16, 16
    m1 = falses(ny); m1[1:2:end] .= true
    nc = 3
    smaps = NamedDimsArray{(:x, :y, :coil)}(fill(ComplexF32(2 / sqrt(nc)), nx, ny, nc))
    full_c = AcquisitionInfo(NamedDimsArray{(:kx, :ky, :coil)}(zeros(ComplexF32, nx, ny, nc)); is3D = false, sensitivity_maps = smaps)
    sub_c = AcquisitionInfo(NamedDimsArray{(:kx, :ky, :coil)}(zeros(ComplexF32, nx, count(m1), nc)); is3D = false, subsampling = (:, m1), sensitivity_maps = smaps)
    g_ref = pseudo_replica(sub_c; replicas = 200, rng = Random.Xoshiro(4), reference = full_c).g_factor
    @test sum(g_ref) / length(g_ref) ≈ 0.5 rtol = 0.05
    g_analytic = pseudo_replica(sub_c; replicas = 200, rng = Random.Xoshiro(4)).g_factor
    @test sum(g_analytic) / length(g_analytic) ≈ 1.0 rtol = 0.05
    @test_throws "image_size" pseudo_replica(sub_c; replicas = 2, reference = AcquisitionInfo(zeros(ComplexF32, 8, 8, nc); is3D = false))
    @test_throws "fully sampled" pseudo_replica(sub_c; replicas = 2, reference = sub_c)

    # Non-Cartesian with a reference: half the spokes of the adjoint give g = 1/2.
    angles = range(0, π; length = 33)[1:32]
    radial(θs) = NamedDimsArray{(:coord, :sample, :spoke)}(Float32[k * (c == 1 ? cos(θ) : sin(θ)) for c in 1:2, k in range(-0.5, 0.48; length = 24), θ in θs])
    nc_acq(θs) = AcquisitionInfo(NamedDimsArray{(:sample, :spoke)}(zeros(ComplexF32, 24, length(θs))); trajectory = radial(θs), image_size = (12, 12))
    g_nc = pseudo_replica(nc_acq(angles[1:2:end]); replicas = 200, rng = Random.Xoshiro(5), reference = nc_acq(angles)).g_factor
    @test size(g_nc) == (12, 12)
    @test sum(g_nc) / length(g_nc) ≈ 0.5 rtol = 0.05
end

@testitem "Pseudo-replica: acceleration from sample counts, SNR: device runs" tags = [:reconstruction, :acquisition, :gpu, :analysis] setup = [GpuEnvSetup, GpuHelpers] begin
    using Test
    using Ristretto
    using NamedDims
    using Random

    # The noise is drawn on the host: a seeded rng gives the same replicas on a device.
    full = AcquisitionInfo(NamedDimsArray{(:kx, :ky)}(ones(ComplexF32, 8, 8)); is3D = false)
    test_on_devices(a -> pseudo_replica(a; replicas = 3, rng = Random.Xoshiro(3)).std, full; rtol = 1.0e-3)
end
