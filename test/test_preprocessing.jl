@testitem "Prewhitening and noise covariance estimation" tags = [:acquisition, :encoding, :gpu, :coil_compression] setup = [GpuEnvSetup, GpuHelpers] begin
    using Ristretto: CartesianAcquisitionInfo
    using Test
    using Ristretto
    using LinearAlgebra
    using NamedDims

    Nc = 4
    Nx, Ny = 16, 16
    # Synthesize non-trivial positive definite noise covariance
    A = randn(ComplexF32, Nc, Nc)
    Ψ_true = A * A' + 0.2f0 * I

    L_true = cholesky(Hermitian(Ψ_true)).L
    Nsamples = 10000
    noise_raw = L_true * randn(ComplexF32, Nc, Nsamples)
    noise_named = NamedDimsArray{(:kx, :ky, :coil)}(
        reshape(permutedims(reshape(noise_raw, Nc, Nx, :), (2, 3, 1)), Nx, :, Nc)
    )

    # Estimate covariance
    Ψ_est = estimate_noise_covariance(noise_named)
    @test size(Ψ_est) == (Nc, Nc)
    @test isapprox(Ψ_est, Ψ_true; rtol = 0.1)

    # Prewhiten acquisition
    img = NamedDimsArray{(:x, :y)}(randn(ComplexF32, Nx, Ny))
    sens = NamedDimsArray{(:x, :y, :coil)}(randn(ComplexF32, Nx, Ny, Nc))
    acq = CartesianAcquisitionInfo(
        NamedDimsArray{(:kx, :ky, :coil)}(zeros(ComplexF32, Nx, Ny, Nc));
        is3D = false,
        sensitivity_maps = sens,
    )
    acq_sim = simulate_acquisition(img, acq; inverse_crime_check = false, keep_sensitivity_maps = true)
    # Add correlated noise to k-space
    ksp_flat = reshape(permutedims(unname(acq_sim.kspace_data), (3, 1, 2)), Nc, :)
    ksp_noisy_flat = ksp_flat + L_true * randn(ComplexF32, Nc, size(ksp_flat, 2))
    ksp_noisy = NamedDimsArray{(:kx, :ky, :coil)}(
        permutedims(reshape(ksp_noisy_flat, Nc, Nx, Ny), (2, 3, 1))
    )
    acq_noisy = CartesianAcquisitionInfo(acq_sim; kspace_data = ksp_noisy)

    acq_white = prewhiten(acq_noisy, Ψ_est)
    @test acq_white isa CartesianAcquisitionInfo
    @test acq_white.kspace_data isa NamedDimsArray
    @test dimnames(acq_white.kspace_data) == (:kx, :ky, :coil)
    @test acq_white.sensitivity_maps isa NamedDimsArray
    @test dimnames(acq_white.sensitivity_maps) == (:x, :y, :coil)

    test_on_devices(a -> prewhiten(a, Ψ_est), acq_noisy; backends = all_backends())
end

@testsnippet CoilCompressionSetup begin
    using Ristretto: CartesianAcquisitionInfo
    using Test
    using Ristretto
    using NamedDims

    # A random image through eight coils, fully sampled.
    Nc = 8
    Nv = 4
    Nx, Ny = 16, 16
    img = NamedDimsArray{(:x, :y)}(randn(ComplexF32, Nx, Ny))

    sens = NamedDimsArray{(:x, :y, :coil)}(synthetic_sensitivities(ComplexF32, Nx, Ny, Nc))

    acq = CartesianAcquisitionInfo(
        NamedDimsArray{(:kx, :ky, :coil)}(zeros(ComplexF32, Nx, Ny, Nc));
        is3D = false,
        sensitivity_maps = sens,
    )
    acq_sim = simulate_acquisition(img, acq; inverse_crime_check = false, keep_sensitivity_maps = true)
end

@testitem "Coil compression with SVDCompression" tags = [:acquisition, :encoding, :coil_compression] setup = [SyntheticCoils, CoilCompressionSetup] begin
    using LinearAlgebra

    acq_comp = compress_coils(acq_sim, Nv; method = SVDCompression())
    @test acq_comp isa CartesianAcquisitionInfo
    C = coil_compression_matrix(acq_sim, Nv; method = SVDCompression())
    @test size(C) == (Nv, Nc)
    @test C * C' ≈ I
    @test coil_compression_matrix(acq_sim.kspace_data, Nv) == C
    @test compress_coils(acq_sim, C).kspace_data == acq_comp.kspace_data
    @test compress_coils(acq_sim, C).sensitivity_maps == acq_comp.sensitivity_maps
    @test compress_coils(acq_sim.kspace_data, Nv) == acq_comp.kspace_data
    @test size(acq_comp.kspace_data, :coil) == Nv
    @test size(acq_comp.sensitivity_maps, :coil) == Nv
    @test dimnames(acq_comp.kspace_data) == (:kx, :ky, :coil)
    @test dimnames(acq_comp.sensitivity_maps) == (:x, :y, :coil)

    # Direct reconstruction from compressed data
    rec_orig = reconstruct(acq_sim, DirectReconstruction(); verbosity = Silent())
    rec_comp = reconstruct(acq_comp, DirectReconstruction(); verbosity = Silent())
    @test isapprox(rec_comp, rec_orig; rtol = 0.05)

    # GeometricCompression
    acq_geom = compress_coils(acq_sim, Nv; method = GeometricCompression())
    C_geom = coil_compression_matrix(acq_sim, Nv; method = GeometricCompression())
    @test size(C_geom) == (Nv, Nc, Nx)
    @test compress_coils(acq_sim, C_geom).kspace_data == acq_geom.kspace_data
    # Unnamed data does not say whether it is k-space or image space, which a per-readout matrix
    # treats differently: it must be told.
    raw_ksp, raw_sens = parent(acq_sim.kspace_data), parent(acq_sim.sensitivity_maps)
    @test_throws "pass `image_space = true` (sensitivity maps) or `image_space = false` (k-space)" compress_coils(raw_ksp, C_geom)
    @test compress_coils(raw_ksp, C_geom; image_space = false) == parent(acq_geom.kspace_data)
    @test compress_coils(raw_sens, C_geom; image_space = true) == parent(acq_geom.sensitivity_maps)
    @test compress_coils(raw_ksp, Nv; method = GeometricCompression()) == parent(acq_geom.kspace_data)
    @test compress_coils(raw_ksp, C; image_space = true) == compress_coils(raw_ksp, C)
    @test size(acq_geom.kspace_data, :coil) == Nv
    @test size(acq_geom.sensitivity_maps, :coil) == Nv
    rec_geom = reconstruct(acq_geom, DirectReconstruction(); verbosity = Silent())
    @test isapprox(rec_geom, rec_orig; rtol = 0.05)

    # Preprocessing steps compose: each returns the acquisition alone.
    @test compress_coils(prewhiten(acq_sim, Matrix{ComplexF32}(I, Nc, Nc)), Nv) isa CartesianAcquisitionInfo
    @test_throws "n_virtual (9) must be between 1 and coil count (8)" compress_coils(acq_sim, Nc + 1)
    @test_throws "must match coil count" compress_coils(acq_sim, C[:, 1:(Nc - 1)])
    @test_throws "the compression matrix must have 2 dimensions" compress_coils(acq_sim.kspace_data, zeros(ComplexF32, Nv, Nc, Nx, 2))
end

@testitem "Coil compression with SVDCompression: device runs" tags = [:acquisition, :encoding, :gpu, :coil_compression] setup = [SyntheticCoils, CoilCompressionSetup, GpuEnvSetup, GpuHelpers] begin
    C = coil_compression_matrix(acq_sim, Nv; method = SVDCompression())
    C_geom = coil_compression_matrix(acq_sim, Nv; method = GeometricCompression())
    # `compress_coils(a, Nv; method)` runs on the CPU backends too; the calls that pass a
    # compression matrix, whether computed from the device data or given, run on a real device only.
    for method in (SVDCompression(), GeometricCompression())
        test_on_devices(a -> compress_coils(a, Nv; method), acq_sim; backends = all_backends())
    end
    for method in (SVDCompression(), GeometricCompression())
        test_on_devices(a -> compress_coils(a, coil_compression_matrix(a, Nv; method)), acq_sim)
    end
    test_on_devices(k -> compress_coils(k, C), acq_sim.kspace_data)
    # A bare device array carries no names, so the k-space must be stated.
    test_on_devices(k -> compress_coils(k, C_geom; image_space = false), acq_sim.kspace_data)
end

@testitem "Sensitivity map estimation: SelfCalibrating, AdaptiveCombine, ESPIRiT" tags = [:acquisition, :encoding, :simulation, :gpu, :sensitivity_maps] setup = [SyntheticCoils, GpuEnvSetup, GpuHelpers] begin
    using Ristretto: CartesianAcquisitionInfo
    using Test
    using Ristretto
    using LinearAlgebra
    using NamedDims

    Nx, Ny, Nc = 32, 32, 4
    img = NamedDimsArray{(:x, :y)}(zeros(ComplexF32, Nx, Ny))
    img[8:24, 8:24] .= 1.0f0

    sens_true = NamedDimsArray{(:x, :y, :coil)}(synthetic_sensitivities(ComplexF32, Nx, Ny, Nc))

    acq = CartesianAcquisitionInfo(
        NamedDimsArray{(:kx, :ky, :coil)}(zeros(ComplexF32, Nx, Ny, Nc));
        is3D = false,
        sensitivity_maps = sens_true,
    )
    acq_sim = simulate_acquisition(img, acq; inverse_crime_check = false, keep_sensitivity_maps = true)

    # 1. SelfCalibrating
    acq_selfcal = estimate_sensitivities(acq_sim; method = SelfCalibrating(calib_size = 16))
    @test !isnothing(acq_selfcal.sensitivity_maps)
    @test size(acq_selfcal.sensitivity_maps) == (Nx, Ny, Nc)
    @test dimnames(acq_selfcal.sensitivity_maps) == (:x, :y, :coil)

    # 2. AdaptiveCombine
    acq_adaptive = estimate_sensitivities(acq_sim; method = AdaptiveCombine(kernel_size = 5))
    @test !isnothing(acq_adaptive.sensitivity_maps)
    @test size(acq_adaptive.sensitivity_maps) == (Nx, Ny, Nc)
    @test dimnames(acq_adaptive.sensitivity_maps) == (:x, :y, :coil)

    # 3. ESPIRiT
    acq_espirit = estimate_sensitivities(acq_sim; method = ESPIRiT(calib_size = 16, kernel_size = 6))
    @test !isnothing(acq_espirit.sensitivity_maps)
    @test size(acq_espirit.sensitivity_maps) == (Nx, Ny, Nc)
    @test dimnames(acq_espirit.sensitivity_maps) == (:x, :y, :coil)

    # Verify phase-aligned sensitivity map accuracy in object support
    mask = abs.(unname(img)) .> 0.5
    for sens_est in (acq_selfcal.sensitivity_maps, acq_adaptive.sensitivity_maps, acq_espirit.sensitivity_maps)
        dot_prod = sum(unname(sens_est) .* conj(unname(sens_true)), dims = 3)
        phase_diff = cis.(-angle.(dot_prod))
        aligned = unname(sens_est) .* phase_diff
        rel_err = norm(aligned[mask, :] - unname(sens_true)[mask, :]) / norm(unname(sens_true)[mask, :])
        @test rel_err < 0.05
    end

    # Verify direct reconstruction magnitude with estimated maps
    rec_selfcal = reconstruct(acq_selfcal, DirectReconstruction(); verbosity = Silent())
    rec_adaptive = reconstruct(acq_adaptive, DirectReconstruction(); verbosity = Silent())
    rec_espirit = reconstruct(acq_espirit, DirectReconstruction(); verbosity = Silent())

    @test isapprox(abs.(unname(rec_selfcal))[mask], abs.(unname(img))[mask]; rtol = 0.15)
    @test isapprox(abs.(unname(rec_adaptive))[mask], abs.(unname(img))[mask]; rtol = 0.15)
    @test isapprox(abs.(unname(rec_espirit))[mask], abs.(unname(img))[mask]; rtol = 0.15)

    # Estimation runs on a host copy of a device acquisition; the maps come back on the device.
    for method in (SelfCalibrating(calib_size = 16), ESPIRiT(calib_size = 16, kernel_size = 6))
        test_on_devices(a -> estimate_sensitivities(a; method), acq_sim; backends = all_backends())
    end
end

@testitem "Sensitivity estimation: batch dimensions get their own maps" tags = [:preprocessing, :acquisition, :simulation, :sensitivity_maps] setup = [SyntheticCoils] begin
    using Test
    using Ristretto
    using Ristretto: CartesianAcquisitionInfo
    using LinearAlgebra: norm
    using NamedDims

    # Every real multi-slice or cine acquisition arrives with a batch dimension after the coil
    # one; coil sensitivities differ from slice to slice, so each slab is estimated separately
    # and the maps come back in the same layout as the k-space.
    Nx, Ny, Nc, Nz = 32, 32, 4, 3
    sens_true = NamedDimsArray{(:x, :y, :coil)}(synthetic_sensitivities(ComplexF32, Nx, Ny, Nc))

    slabs = map(1:Nz) do z
        img = NamedDimsArray{(:x, :y)}(zeros(ComplexF32, Nx, Ny))
        img[(6 + z):(22 + z), 8:24] .= 1.0f0
        acq = CartesianAcquisitionInfo(
            NamedDimsArray{(:kx, :ky, :coil)}(zeros(ComplexF32, Nx, Ny, Nc));
            is3D = false, sensitivity_maps = sens_true,
        )
        return simulate_acquisition(img, acq; inverse_crime_check = false, keep_sensitivity_maps = true)
    end

    ksp = NamedDimsArray{(:kx, :ky, :coil, :z)}(
        cat((unname(s.kspace_data) for s in slabs)...; dims = 4)
    )
    acq_ms = CartesianAcquisitionInfo(ksp; is3D = false)

    acq_est = estimate_sensitivities(acq_ms; method = SelfCalibrating(calib_size = 16))
    maps = acq_est.sensitivity_maps
    @test dimnames(maps) == (:x, :y, :coil, :z)
    @test size(maps) == (Nx, Ny, Nc, Nz)

    # Each slab's maps must equal what estimating that slab on its own gives.
    for z in 1:Nz
        alone = estimate_sensitivities(
            slabs[z].kspace_data; method = SelfCalibrating(calib_size = 16),
            image_size = (Nx, Ny),
        )
        @test unname(maps)[:, :, :, z] == unname(alone)
    end

    # And they reconstruct: one coil-combined image per slab, close to the object.
    rec = reconstruct(acq_est, DirectReconstruction(); verbosity = Silent())
    @test dimnames(rec) == (:x, :y, :z)
    for z in 1:Nz
        img = zeros(ComplexF32, Nx, Ny)
        img[(6 + z):(22 + z), 8:24] .= 1.0f0
        mask = abs.(img) .> 0.5
        @test isapprox(abs.(unname(rec)[:, :, z])[mask], abs.(img)[mask]; rtol = 0.15)
    end
end

@testitem "Sensitivity estimation: non-Cartesian data calibrates through gridding" tags = [:preprocessing, :acquisition, :nfft, :gpu, :sensitivity_maps] setup = [RadialCalibration, GpuEnvSetup, GpuHelpers] begin
    using Test
    using Ristretto
    using Ristretto: NonCartesianAcquisitionInfo
    using NamedDims

    case = radial_case()
    acq = NonCartesianAcquisitionInfo(
        case.kspace; trajectory = case.traj, image_size = (case.N, case.N)
    )

    for method in (ESPIRiT(calib_size = 24, kernel_size = 6), SelfCalibrating(calib_size = 24))
        maps = estimate_sensitivities(acq; method).sensitivity_maps
        @test maps isa NamedDimsArray
        @test dimnames(maps) == (:x, :y, :coil)
        @test size(maps) == (case.N, case.N, case.ncoil)
        # The maps must sit on the same (centered) image grid the NFFT adjoint reconstructs onto,
        # which is what makes them agree with the simulated ones pixel by pixel.
        @test map_alignment(maps, case.smaps, case.mask) > 0.99
    end

    # ... and the maps are good enough to reconstruct with: a SENSE reconstruction of a flat
    # object is flat inside it and dark outside.
    acq_maps = estimate_sensitivities(acq; method = ESPIRiT(calib_size = 24, kernel_size = 6))
    rec = abs.(unname(reconstruct(density_compensation(acq_maps))))
    inside = rec[case.mask]
    @test maximum(abs.(inside ./ (sum(inside) / length(inside)) .- 1)) < 0.25
    @test (sum(rec[.!case.mask]) / count(.!case.mask)) < 0.1 * (sum(inside) / length(inside))

    # Unnamed k-space grids through the plain-array operator and returns plain maps.
    acq_unnamed = NonCartesianAcquisitionInfo(
        unname(case.kspace); trajectory = unname(case.traj), image_size = (case.N, case.N)
    )
    maps_unnamed = estimate_sensitivities(
        acq_unnamed; method = ESPIRiT(calib_size = 24, kernel_size = 6)
    ).sensitivity_maps
    @test !(maps_unnamed isa NamedDimsArray)
    @test size(maps_unnamed) == (case.N, case.N, case.ncoil)
    @test map_alignment(maps_unnamed, case.smaps, case.mask) > 0.99

    # Calibrated on a host copy, then a SENSE reconstruction on the device's NFFT with those maps.
    test_on_devices(a -> estimate_sensitivities(a; method = ESPIRiT(calib_size = 24, kernel_size = 6)), acq; backends = all_backends())
    test_on_devices(a -> reconstruct(density_compensation(a); verbosity = Silent()), acq_maps)
end

@testitem "Sensitivity estimation: non-Cartesian batch dimensions and average_dims" tags = [:preprocessing, :acquisition, :nfft, :sensitivity_maps] setup = [RadialCalibration] begin
    using Test
    using Ristretto
    using Ristretto: NonCartesianAcquisitionInfo
    using NamedDims

    case = radial_case()
    nframes = 3
    ksp_t = NamedDimsArray{(:sample, :spoke, :coil, :time)}(
        repeat(unname(case.kspace), 1, 1, 1, nframes)
    )
    acq = NonCartesianAcquisitionInfo(
        ksp_t; trajectory = case.traj, image_size = (case.N, case.N)
    )
    method = ESPIRiT(calib_size = 24, kernel_size = 6)

    # `:time` is averaged over by default, so one set of maps comes back for the whole series.
    averaged = estimate_sensitivities(acq; method).sensitivity_maps
    @test dimnames(averaged) == (:x, :y, :coil)
    @test map_alignment(averaged, case.smaps, case.mask) > 0.99

    # `average_dims = ()` estimates every frame on its own, in the k-space's own layout.
    per_frame = estimate_sensitivities(acq; method, average_dims = ()).sensitivity_maps
    @test dimnames(per_frame) == (:x, :y, :coil, :time)
    @test size(per_frame, 4) == nframes
    for t in 1:nframes
        @test map_alignment(unname(per_frame)[:, :, :, t], case.smaps, case.mask) > 0.99
    end

    # A spatial or coil axis is not a batch dimension, and density compensation is not optional.
    @test_throws ArgumentError estimate_sensitivities(acq; method, average_dims = (:x,))
    @test_throws ArgumentError estimate_sensitivities(acq; method, dcf = nothing)
end

@testitem "Sensitivity estimation: ESPIRiT maps are phase-referenced to the first coil" tags = [:preprocessing, :acquisition, :sensitivity_maps] begin
    using Test
    using Ristretto
    using NamedDims
    using FFTW: fft, fftshift, ifftshift

    # An eigenvector is defined only up to a phase, and LAPACK's choice varies from pixel to
    # pixel, so without a gauge the maps — and the phase of every image reconstructed with them —
    # would be arbitrary.
    N, ncoil = 32, 4
    img = zeros(ComplexF32, N, N)
    img[8:24, 10:22] .= 1
    smaps = ComplexF32.(coil_sensitivities((N, N), ncoil))
    coil_imgs = img .* smaps
    ksp = NamedDimsArray{(:kx, :ky, :coil)}(
        ComplexF32.(fftshift(fft(ifftshift(coil_imgs, (1, 2)), (1, 2)), (1, 2)))
    )

    maps = estimate_sensitivities(
        AcquisitionInfo(ksp; is3D = false);
        method = ESPIRiT(calib_size = 16, kernel_size = 6),
    ).sensitivity_maps
    first_coil = unname(maps)[:, :, 1]
    nonzero = abs.(first_coil) .> 1.0f-3
    @test any(nonzero)
    @test maximum(abs.(angle.(first_coil[nonzero]))) < 1.0f-4
end

@testitem "Sensitivity estimation: all-zero maps are reported, not returned silently" tags = [:preprocessing, :acquisition, :sensitivity_maps] begin
    using Test
    using Ristretto
    using NamedDims

    # K-space whose signal sits away from the center of the encoded matrix — a file whose
    # `center_sample`/encoding limits do not match where the echo actually is (CMRxRecon-300's
    # test set, for one) — leaves the calibration window empty. The maps then come out all zero,
    # which reconstructs to an all-zero image and, through an iterative solver, to NaNs.
    Nx, Ny, Nc = 64, 64, 2
    ksp = zeros(ComplexF32, Nx, Ny, Nc)
    ksp[5:12, 5:12, :] .= 1.0f0     # signal in a corner, nothing in the center
    named = NamedDimsArray{(:kx, :ky, :coil)}(ksp)

    maps = @test_logs (:warn, r"all-zero maps") match_mode = :any estimate_sensitivities(
        named; method = SelfCalibrating(calib_size = 16)
    )
    @test iszero(unname(maps))

    # Signal in the center: estimated normally, no warning.
    centered = zeros(ComplexF32, Nx, Ny, Nc)
    centered[29:36, 29:36, :] .= 1.0f0
    quiet = @test_logs estimate_sensitivities(
        NamedDimsArray{(:kx, :ky, :coil)}(centered); method = SelfCalibrating(calib_size = 16)
    )
    @test !iszero(unname(quiet))
end

@testitem "Sensitivity estimation: measured k-space smaller than image_size is zero-padded" tags = [:preprocessing, :acquisition, :sensitivity_maps] setup = [SyntheticCoils] begin
    using Ristretto: CartesianAcquisitionInfo
    using Test
    using Ristretto
    using NamedDims

    Nx, Ny, Nc, measured = 64, 64, 4, 41
    img = NamedDimsArray{(:x, :y)}(zeros(ComplexF32, Nx, Ny))
    img[16:48, 16:48] .= 1.0f0
    sens_true = NamedDimsArray{(:x, :y, :coil)}(synthetic_sensitivities(ComplexF32, Nx, Ny, Nc))

    acq = CartesianAcquisitionInfo(
        NamedDimsArray{(:kx, :ky, :coil)}(zeros(ComplexF32, Nx, Ny, Nc));
        is3D = false, sensitivity_maps = sens_true,
    )
    acq_sim = simulate_acquisition(img, acq; inverse_crime_check = false, keep_sensitivity_maps = true)

    # Only the central `measured` phase-encode lines are kept, mirroring a real acquisition where
    # `kspace_data` stores just the measured extent rather than a zero-filled `image_size` grid;
    # the subsampling range says where that extent sits.
    lo = (Ny - measured) ÷ 2 + 1
    ksp_measured = unname(acq_sim.kspace_data)[:, lo:(lo + measured - 1), :]
    acq_measured = CartesianAcquisitionInfo(
        NamedDimsArray{(:kx, :ky, :coil)}(ksp_measured); is3D = false, image_size = (Nx, Ny),
        subsampling = (:, lo:(lo + measured - 1)),
    )

    # The maps are sized to the image, not to the measured extent of the k-space.
    acq_out = estimate_sensitivities(acq_measured; method = ESPIRiT(calib_size = 24, kernel_size = 6))
    @test size(acq_out.sensitivity_maps) == (Nx, Ny, Nc)

    # The maps do not depend on the scale of the k-space. A power of two scales without rounding.
    kspace = unname(acq_sim.kspace_data)
    @test estimate_sensitivities(2.0f0^-20 .* kspace) == estimate_sensitivities(kspace)

    # Lines are placed where `subsampling` puts them: a block off the center gives the maps of the full
    # k-space with zeros elsewhere.
    off_center = CartesianAcquisitionInfo(
        NamedDimsArray{(:kx, :ky, :coil)}(unname(acq_sim.kspace_data)[:, 20:Ny, :]); is3D = false,
        image_size = (Nx, Ny), subsampling = (:, 20:Ny),
    )
    zero_filled = copy(unname(acq_sim.kspace_data))
    zero_filled[:, 1:19, :] .= 0
    @test unname(estimate_sensitivities(off_center).sensitivity_maps) ≈ estimate_sensitivities(zero_filled)

    # Frames are averaged; any other batch axis than the slices has to be named, because contrasts of
    # opposite sign cancel.
    series(name, scales) = CartesianAcquisitionInfo(
        NamedDimsArray{(:kx, :ky, :coil, name)}(stack(s .* kspace for s in scales)); is3D = false, image_size = (Nx, Ny),
    )
    maps = estimate_sensitivities(kspace)
    @test unname(estimate_sensitivities(series(:time, (0, 2))).sensitivity_maps) ≈ maps
    @test unname(estimate_sensitivities(series(:z, (1, -1))).sensitivity_maps)[:, :, :, 1] ≈ maps
    @test_throws "average_dims" estimate_sensitivities(series(:contrast, (1, -1)))
    @test_throws "average_dims" estimate_sensitivities(series(:slice, (1, 1)))
    @test unname(estimate_sensitivities(series(:contrast, (0, 2)); average_dims = :contrast).sensitivity_maps) ≈ maps

    # The raw-array method accepts the same `image_size` keyword directly, and is a no-op without it.
    padded = estimate_sensitivities(
        ksp_measured; method = ESPIRiT(calib_size = 24, kernel_size = 6), image_size = (Nx, Ny)
    )
    @test size(padded) == (Nx, Ny, Nc)
    unpadded = estimate_sensitivities(ksp_measured; method = ESPIRiT(calib_size = 24, kernel_size = 6))
    @test size(unpadded) == (Nx, measured, Nc)
end

@testitem "Sensitivity estimation returns centered maps" tags = [:preprocessing, :acquisition, :reconstruction, :sensitivity_maps] setup = [SyntheticCoils] begin
    using Ristretto: CartesianAcquisitionInfo
    using Test
    using Ristretto
    using NamedDims: NamedDimsArray, unname
    using FFTW: fft, fftshift, ifftshift
    using LinearAlgebra: norm

    # The maps must lie on the grid of the images they multiply, which are centered. Maps rolled by
    # half the FOV relative to the images make the reconstruction wrong everywhere, not merely
    # displaced.
    Nx, Ny, Nc = 48, 48, 4
    truth = zeros(ComplexF32, Nx, Ny)
    truth[14:22, 20:32] .= 1                     # off-center, so a half-FOV roll is unambiguous
    truth[18, 26] = 3
    sens_true = synthetic_sensitivities(ComplexF32, Nx, Ny, Nc)

    coil_images = sens_true .* reshape(truth, Nx, Ny, 1)
    # Centered image, centered k-space: the scanner's convention on both sides.
    ksp = NamedDimsArray{(:kx, :ky, :coil)}(
        ComplexF32.(fftshift(fft(ifftshift(coil_images, (1, 2)), (1, 2)), (1, 2)))
    )

    acq_centered = CartesianAcquisitionInfo(ksp; is3D = false)

    for method in (SelfCalibrating(calib_size = 24), ESPIRiT(calib_size = 24, kernel_size = 6))
        centered = unname(estimate_sensitivities(acq_centered; method).sensitivity_maps)
        # The raw-array method returns centered maps.
        @test unname(estimate_sensitivities(ksp; method, is3D = false)) ≈ centered

        # And the maps must actually explain the coil images they were estimated from.
        ρ = dropdims(sum(conj.(centered) .* coil_images; dims = 3); dims = 3)
        residual = norm(centered .* reshape(ρ, Nx, Ny, 1) - coil_images) / norm(coil_images)
        @test residual < 0.15
        # Maps rolled by half the FOV do not.
        rolled = ifftshift(centered, (1, 2))
        ρr = dropdims(sum(conj.(rolled) .* coil_images; dims = 3); dims = 3)
        @test norm(rolled .* reshape(ρr, Nx, Ny, 1) - coil_images) / norm(coil_images) > 0.5
    end

    # End to end: the object must come back where it was put.
    acq = estimate_sensitivities(acq_centered; method = SelfCalibrating(calib_size = 24))
    x = abs.(unname(reconstruct(acq; verbosity = Silent())))
    @test Tuple(argmax(x)) == (18, 26)
    α = sum(x .* abs.(truth)) / sum(abs2, x)
    @test norm(α .* x - abs.(truth)) / norm(abs.(truth)) < 0.15
end

@testitem "Sensitivity estimation: coil axis need not be trailing" tags = [:preprocessing, :sensitivity_maps] begin
    using Test
    using Ristretto
    using LinearAlgebra
    using NamedDims

    Nx, Ny, Nc = 32, 32, 4
    ksp = randn(ComplexF64, Nx, Ny, Nc)

    s_trailing = estimate_sensitivities(ksp; method = SelfCalibrating(), coil_dim = 3)
    s_leading = estimate_sensitivities(permutedims(ksp, (3, 1, 2)); method = SelfCalibrating(), coil_dim = 1)
    @test permutedims(s_leading, (2, 3, 1)) ≈ s_trailing

    # NamedDims with a non-trailing coil axis
    kn = NamedDimsArray{(:coil, :kx, :ky)}(permutedims(ksp, (3, 1, 2)))
    sn = estimate_sensitivities(kn; method = SelfCalibrating())
    @test dimnames(sn) == (:coil, :x, :y)
    @test permutedims(unname(sn), (2, 3, 1)) ≈ s_trailing
end

@testitem "Sensitivity normalization makes the coil sum of squares one" tags = [
    :preprocessing, :acquisition, :sensitivity_maps,
] begin
    using LinearAlgebra, Random

    Random.seed!(11)
    nx, ny, nc = 12, 10, 4
    maps = randn(ComplexF32, nx, ny, nc)
    maps[1:3, :, :] .= 0   # a region outside the object, where the sum of squares is zero

    normalized = normalize_sensitivity_maps(maps)
    total = dropdims(sum(abs2, normalized; dims = 3), dims = 3)
    @test eltype(normalized) === ComplexF32
    @test all(isapprox(1), total[4:end, :])
    @test all(iszero, normalized[1:3, :, :])
    # The scaling is a real, positive, per-voxel factor, so what the maps encode — the relative
    # magnitude and phase between coils — is unchanged.
    ratio = normalized[4, 1, :] ./ maps[4, 1, :]
    @test all(r -> isapprox(r, ratio[1]), ratio)
    @test real(ratio[1]) > 0
    # Real up to the round-off of forming the ratio itself; the factor applied was real.
    @test all(r -> abs(imag(r)) < 1.0e-6 * abs(real(r)), ratio)
    # Non-mutating: the input still has its own arbitrary scale.
    @test !all(isapprox(1), dropdims(sum(abs2, maps; dims = 3), dims = 3)[4:end, :])

    # A voxel far below the peak keeps its zeros rather than being divided by noise.
    faint = copy(maps)
    faint[5, 5, :] .*= 1.0f-4
    @test all(iszero, normalize_sensitivity_maps(faint; threshold = 1.0e-3)[5, 5, :])
    @test !all(iszero, normalize_sensitivity_maps(faint; threshold = 0)[5, 5, :])

    # The coil axis is found by name as well as by position.
    named = NamedDimsArray{(:x, :y, :coil)}(copy(maps))
    @test dimnames(normalize_sensitivity_maps(named)) == (:x, :y, :coil)
    @test unname(normalize_sensitivity_maps(named)) ≈ normalized
end

@testitem "Normalized sensitivity maps make the encoding operator a contraction" tags = [
    :preprocessing, :acquisition, :encoding, :sensitivity_maps,
] begin
    using LinearAlgebra, Random
    using Ristretto: get_encoding_operator
    import Ristretto.AbstractOperators as AbstractOperators

    Random.seed!(3)
    nx, ny, nc = 16, 16, 4
    maps = NamedDimsArray{(:x, :y, :coil)}(randn(ComplexF32, nx, ny, nc))
    ksp = NamedDimsArray{(:kx, :ky, :coil)}(randn(ComplexF32, nx, ny, nc))
    info = AcquisitionInfo(ksp; sensitivity_maps = maps, image_size = (nx, ny))

    normalized = normalize_sensitivity_maps(info)
    @test info.sensitivity_maps === maps   # the input is left untouched

    # Fully sampled Cartesian SENSE over normalized maps has ‖𝒜‖ = 1 exactly, which is what lets
    # the step size come from a closed-form bound instead of a power iteration.
    E = get_encoding_operator(normalized; threaded = false)
    @test AbstractOperators.estimate_opnorm(E; maxit = 500) ≈ 1 atol = 1.0e-5
    @test AbstractOperators.estimate_opnorm(
        get_encoding_operator(info; threaded = false); maxit = 500
    ) > 1.5

    # An acquisition without maps is returned as it is, not rejected.
    plain = AcquisitionInfo(ksp[:, :, 1]; image_size = (nx, ny))
    @test normalize_sensitivity_maps(plain) === plain
end

@testitem "Preprocessing an acquisition uses its own coil axes" tags = [:preprocessing, :acquisition] begin
    using Test
    using Ristretto
    using Ristretto: CartesianAcquisitionInfo, NonCartesianAcquisitionInfo
    using LinearAlgebra
    using NamedDims
    using Random: Xoshiro

    # Unnamed 2D multi-slice data, (kx, ky, coil, z): the coil axis is dimension 3 of both the
    # k-space and the maps, not the trailing-dims guess of 4 for a four-dimensional array.
    Nx, Ny, Nc, Nz = 16, 16, 6, 3
    ksp = randn(Xoshiro(2), ComplexF32, Nx, Ny, Nc, Nz)
    maps = randn(Xoshiro(3), ComplexF32, Nx, Ny, Nc, Nz)
    named = CartesianAcquisitionInfo(
        NamedDimsArray{(:kx, :ky, :coil, :z)}(ksp); is3D = false,
        sensitivity_maps = NamedDimsArray{(:x, :y, :coil, :z)}(maps),
    )
    plain = CartesianAcquisitionInfo(ksp; is3D = false, sensitivity_maps = maps)
    A = randn(Xoshiro(4), ComplexF32, Nc, Nc)
    Ψ = A * A' + I

    same(f) = unname(f(named)) ≈ f(plain)
    @test same(a -> prewhiten(a, Ψ).kspace_data)
    @test same(a -> prewhiten(a, Ψ).sensitivity_maps)
    @test same(a -> normalize_sensitivity_maps(a).sensitivity_maps)
    for method in (SVDCompression(), GeometricCompression())
        @test same(a -> coil_compression_matrix(a, 3; method))
        @test same(a -> compress_coils(a, 3; method).kspace_data)
        @test same(a -> compress_coils(a, 3; method).sensitivity_maps)
        @test size(compress_coils(plain, 3; method).kspace_data) == (Nx, Ny, 3, Nz)
    end

    # A 3D k-space subsampled over ky-kz is compacted to (kx, sample, coil): its coil axis is 3,
    # while the maps keep theirs on 4.
    mask = rand(Xoshiro(5), Bool, 8, 8)
    mask[4:5, 4:5] .= true
    ksp3 = randn(Xoshiro(6), ComplexF32, 8, count(mask), Nc)
    maps3 = randn(Xoshiro(7), ComplexF32, 8, 8, 8, Nc)
    sub = CartesianAcquisitionInfo(ksp3; is3D = true, subsampling = (:, mask), sensitivity_maps = maps3)
    white = prewhiten(sub, Ψ)
    L = cholesky(Hermitian(Ψ)).L
    @test white.kspace_data ≈ permutedims(reshape(L \ reshape(permutedims(ksp3, (3, 1, 2)), Nc, :), Nc, 8, :), (2, 3, 1))
    @test size(compress_coils(sub, 2).sensitivity_maps) == (8, 8, 8, 2)

    # Non-Cartesian k-space, (sample, spoke, coil): the coil axis follows the sample axes.
    traj = rand(Xoshiro(8), Float32, 2, 16, 8) .- 0.5f0
    nc = NonCartesianAcquisitionInfo(randn(Xoshiro(9), ComplexF32, 16, 8, Nc); trajectory = traj, image_size = (16, 16))
    @test size(compress_coils(nc, 2).kspace_data) == (16, 8, 2)

    # Single-channel data has no coil axis to act on.
    @test_throws "have no coil axis" prewhiten(CartesianAcquisitionInfo(ksp[:, :, 1, 1]; is3D = false), ones(ComplexF32, 1, 1))
end

@testitem "Geometric coil compression of centered maps; Cartesian only" tags = [:preprocessing, :acquisition, :reconstruction, :coil_compression] setup = [SyntheticCoils] begin
    using Test
    using Ristretto
    using Ristretto: CartesianAcquisitionInfo, NonCartesianAcquisitionInfo
    using NamedDims
    using FFTW: fft, fftshift, ifftshift
    using LinearAlgebra: norm

    # The maps are centered along x while the per-readout matrices are indexed by the uncentered
    # hybrid position. Compressing both consistently must reconstruct what the uncompressed data
    # does.
    Nx, Ny, Nc = 48, 48, 8
    truth = zeros(ComplexF32, Nx, Ny)
    truth[14:22, 20:32] .= 1
    truth[18, 26] = 3
    maps = synthetic_sensitivities(ComplexF32, Nx, Ny, Nc)
    coil_images = maps .* truth
    ksp = NamedDimsArray{(:kx, :ky, :coil)}(ComplexF32.(fftshift(fft(ifftshift(coil_images, (1, 2)), (1, 2)), (1, 2))))
    acq = CartesianAcquisitionInfo(
        ksp; is3D = false, sensitivity_maps = NamedDimsArray{(:x, :y, :coil)}(maps),
    )
    relerr(a, b) = norm(unname(a) - unname(b)) / norm(unname(b))
    reference = reconstruct(acq; verbosity = Silent())
    @test relerr(reference, truth) < 1.0e-4
    for method in (SVDCompression(), GeometricCompression())
        @test relerr(reconstruct(compress_coils(acq, 4; method); verbosity = Silent()), reference) < 0.01
    end

    # Non-Cartesian data has no Cartesian readout to compress along.
    traj = NamedDimsArray{(:coord, :sample, :spoke)}(rand(Float32, 2, 16, 8) .- 0.5f0)
    nksp = NamedDimsArray{(:sample, :spoke, :coil)}(randn(ComplexF32, 16, 8, Nc))
    nc = NonCartesianAcquisitionInfo(nksp; trajectory = traj, image_size = (16, 16))
    @test_throws "use SVDCompression" compress_coils(nc, 4; method = GeometricCompression())
    @test_throws "use SVDCompression" coil_compression_matrix(nksp, 4; method = GeometricCompression())
    C_geom = coil_compression_matrix(acq, 4; method = GeometricCompression())
    @test_throws "non-Cartesian" compress_coils(nksp, C_geom[:, :, 1:16])
    @test_throws "use SVDCompression" compress_coils(nc, C_geom[:, :, 1:16])
    @test_throws "contain neither :x nor :kx" compress_coils(NamedDimsArray{(:a, :b, :coil)}(randn(ComplexF32, Nx, 4, Nc)), C_geom)
end

@testitem "ESPIRiT eigenvalues are on a [0, 1] scale and mask the background" tags = [:preprocessing, :acquisition, :sensitivity_maps] begin
    using Test
    using Ristretto
    using Ristretto: CartesianAcquisitionInfo
    using NamedDims
    using FFTW: fft, fftshift, ifftshift
    using Random: Xoshiro
    using Statistics: mean

    # A square object in a noisy acquisition: with the default threshold the maps vanish away from
    # the object and nowhere inside it, at any image size and data scale.
    function espirit_support(N; scale = 1, method = ESPIRiT())
        img = zeros(ComplexF32, N, N)
        a = N ÷ 4
        img[(a + 1):(N - a), (a + 1):(N - a)] .= 1
        k = fftshift(fft(ifftshift(img .* ComplexF32.(coil_sensitivities((N, N), 4)), (1, 2)), (1, 2)), (1, 2))
        k .+= 0.01f0 * maximum(abs, k) .* randn(Xoshiro(1), ComplexF32, size(k))
        acq = CartesianAcquisitionInfo(NamedDimsArray{(:kx, :ky, :coil)}(scale .* k); is3D = false)
        maps = unname(estimate_sensitivities(acq; method).sensitivity_maps)
        zeroed = dropdims(sum(abs2, maps; dims = 3); dims = 3) .== 0
        far = trues(N, N)
        far[(a - 1):(N - a + 2), (a - 1):(N - a + 2)] .= false
        return (; maps, inside = count(zeroed[abs.(img) .> 0]), far = mean(zeroed[far]))
    end
    for N in (32, 64)
        s = espirit_support(N)
        @test s.inside == 0
        @test s.far > 0.75
    end
    @test espirit_support(32; scale = 1000).maps ≈ espirit_support(32).maps
    @test espirit_support(32; method = ESPIRiT(eigenvalue_threshold = 0)).far == 0
end

@testitem "Sensitivity estimation: calibration window checks" tags = [:preprocessing, :acquisition, :sensitivity_maps] begin
    using Test
    using Ristretto
    using Ristretto: _calibration_ranges

    # The window is centered on n ÷ 2 + 1, keeps every line of an odd size, and is clamped to the axis.
    @test _calibration_ranges((32, 31), 5) == (15:19, 14:18)
    @test _calibration_ranges((32, 31), 24) == (5:28, 4:27)
    @test _calibration_ranges((16, 12), (40, 7)) == (1:16, 4:10)
    @test_throws "one entry per spatial dimension" _calibration_ranges((16, 12), (8, 8, 8))

    ksp = randn(ComplexF32, 16, 16, 4)
    @test size(estimate_sensitivities(ksp; method = SelfCalibrating(calib_size = (40, 40)))) == (16, 16, 4)
    @test size(estimate_sensitivities(ksp; method = ESPIRiT(calib_size = (40, 9), kernel_size = 6))) == (16, 16, 4)
    @test_throws "ESPIRiT kernel_size (6, 6) does not fit in the calibration region (16, 5)" estimate_sensitivities(
        ksp; method = ESPIRiT(calib_size = (24, 5), kernel_size = 6)
    )
end

@testitem "Noise covariance: coil axis defaults and errors" tags = [:preprocessing, :acquisition, :coil_compression] begin
    using Test
    using Ristretto
    using LinearAlgebra
    using Random: Xoshiro

    Nc = 4
    A = randn(Xoshiro(1), ComplexF64, Nc, Nc)
    L = cholesky(Hermitian(A * A' + I)).L
    noise = permutedims(L * randn(Xoshiro(2), ComplexF64, Nc, 20_000))   # (samples, coils)
    @test estimate_noise_covariance(noise) ≈ estimate_noise_covariance(noise; coil_dim = 2)
    @test isapprox(estimate_noise_covariance(noise), L * L'; rtol = 0.1)

    @test_throws "coil_dim = 3 is not a dimension of the 2-dimensional data" estimate_noise_covariance(noise; coil_dim = 3)
    @test_throws "coil_dim = :coil is not a dimension" estimate_noise_covariance(noise; coil_dim = :coil)
    @test_throws "defaults to dimension 3, which the 1-dimensional data does not have" prewhiten(randn(ComplexF64, 8), ones(1, 1))
end

@testitem "Extra profiles follow the coil transforms and feed preprocessing" tags = [:preprocessing, :acquisition, :gpu, :coil_compression] setup = [SyntheticCoils, GpuEnvSetup, GpuHelpers] begin
    using Ristretto: CartesianAcquisitionInfo
    using LinearAlgebra
    using NamedDims

    Nc, Nx, Ny = 4, 16, 16
    A = randn(ComplexF32, Nc, Nc)
    L = cholesky(Hermitian(A * A' + 0.2f0 * I)).L
    img = NamedDimsArray{(:x, :y)}(randn(ComplexF32, Nx, Ny))
    sens = NamedDimsArray{(:x, :y, :coil)}(synthetic_sensitivities(ComplexF32, Nx, Ny, Nc))
    template = CartesianAcquisitionInfo(NamedDimsArray{(:kx, :ky, :coil)}(zeros(ComplexF32, Nx, Ny, Nc)); is3D = false, sensitivity_maps = sens)
    ksp = unname(simulate_acquisition(img, template; inverse_crime_check = false).kspace_data)

    # Noise, with the coil correlation L, and the central 8 lines of the k-space as calibration.
    noise_samples = permutedims(reshape(L * randn(ComplexF32, Nc, 32 * 50), Nc, 32, 50), (2, 1, 3))
    noise = ProfileGroup(:noise, noise_samples)
    center = (Ny ÷ 2 - 3):(Ny ÷ 2 + 4)
    calibration = ProfileGroup(
        :calibration, permutedims(ksp[:, center, :], (1, 3, 2));
        counters = (; ky = center .- (Ny ÷ 2 + 1)), center_sample = Nx ÷ 2,
    )
    acq = CartesianAcquisitionInfo(NamedDimsArray{(:kx, :ky, :coil)}(ksp); is3D = false, extra_profiles = [noise, calibration])

    @testset "prewhitening" begin
        Ψ = estimate_noise_covariance(reshape(permutedims(noise_samples, (2, 1, 3)), Nc, :); coil_dim = 1)
        white = prewhiten(acq)
        @test white.kspace_data ≈ prewhiten(acq, Ψ).kspace_data
        @test extra_profiles(white, :calibration)[1].samples ≈ prewhiten(calibration.samples, Ψ; coil_dim = 2)
        # The whitened noise is kept, and white.
        w = only(extra_profiles(white, :noise)).samples
        @test estimate_noise_covariance(reshape(permutedims(w, (2, 1, 3)), Nc, :); coil_dim = 1) ≈ I atol = 1.0e-4
        @test_throws "carries no :noise profiles" prewhiten(AcquisitionInfo(acq; extra_profiles = [calibration]))
    end

    @testset "coil compression" begin
        C = coil_compression_matrix(acq, 2)
        compressed = compress_coils(acq, 2)
        @test size(compressed.kspace_data, :coil) == 2
        @test extra_profiles(compressed, :noise)[1].samples ≈ compress_coils(noise_samples, C; coil_dim = 2)

        # Per-readout matrices transform a group on the k-space readout exactly as the k-space lines
        # it copies.
        geometric = compress_coils(AcquisitionInfo(acq; extra_profiles = [calibration]), 2; method = GeometricCompression())
        @test extra_profiles(geometric)[1].samples ≈ permutedims(unname(geometric.kspace_data)[:, center, :], (1, 3, 2))
        # The noise readout has 32 samples, the k-space 16.
        @test_throws "the extra profiles of kind :noise (32 samples) do not sample the readout of the k-space (16 samples, center sample 8)" compress_coils(
            acq, 2; method = GeometricCompression()
        )
        @test_throws "SVDCompression()" compress_coils(acq, 2; method = GeometricCompression())
        shifted = ProfileGroup(:calibration, calibration.samples; center_sample = 3)
        @test_throws "center sample 3" compress_coils(AcquisitionInfo(acq; extra_profiles = [shifted]), 2; method = GeometricCompression())

        # A readout stored as a range of the encoded one (asymmetric echo) is compressed on the
        # encoded readout with zeros outside the range, so the matrices also fit the maps.
        stored = 4:Nx
        asym = CartesianAcquisitionInfo(
            NamedDimsArray{(:kx, :ky, :coil)}(ksp[stored, :, :]); is3D = false, image_size = (Nx, Ny),
            subsampling = (stored, :), sensitivity_maps = sens,
        )
        @test size(coil_compression_matrix(asym, 2; method = GeometricCompression())) == (2, Nc, Nx)
        asym_c = compress_coils(asym, 2; method = GeometricCompression())
        @test size(asym_c.kspace_data) == (length(stored), Ny, 2)
        @test size(asym_c.sensitivity_maps) == (Nx, Ny, 2)
        zero_filled = zeros(ComplexF32, Nx, Ny, Nc)
        zero_filled[stored, :, :] = ksp[stored, :, :]
        full_c = compress_coils(CartesianAcquisitionInfo(NamedDimsArray{(:kx, :ky, :coil)}(zero_filled); is3D = false), 2; method = GeometricCompression())
        @test unname(asym_c.kspace_data) ≈ unname(full_c.kspace_data)[stored, :, :]
    end

    @testset "sensitivity estimation from calibration profiles" begin
        method = SelfCalibrating(; calib_size = 8)
        @test_throws "calibration = :kspace (the center of the k-space) or calibration = :extra_profiles" estimate_sensitivities(acq; method)
        @test_throws "calibration must be :kspace or :extra_profiles" estimate_sensitivities(acq; method, calibration = :noise)
        from_kspace = estimate_sensitivities(acq; method, calibration = :kspace)
        from_profiles = estimate_sensitivities(acq; method, calibration = :extra_profiles)
        # The calibration lines are the central k-space lines, so both windows hold the same data.
        @test from_profiles.sensitivity_maps ≈ from_kspace.sensitivity_maps
        bare = AcquisitionInfo(acq; extra_profiles = ProfileGroup[])
        @test estimate_sensitivities(bare; method).sensitivity_maps ≈ from_kspace.sensitivity_maps
        @test_throws "carries no :calibration profiles" estimate_sensitivities(bare; method, calibration = :extra_profiles)
    end

    @testset "device storage" begin
        for backend in all_backends()
            @testset "$(backend.name)" begin
                dev = to_device(backend, acq)
                @test all(g -> Ristretto._is_device(g.samples), extra_profiles(dev))
                @test isnothing(extra_profiles(dev)[1].trajectory)
                white = prewhiten(dev)
                @test Array(extra_profiles(white, :calibration)[1].samples) ≈ extra_profiles(prewhiten(acq), :calibration)[1].samples
                @test_throws "both be in host memory or both in device memory" AcquisitionInfo(dev; extra_profiles = [noise])
            end
        end
    end
end

@testitem "preprocessing methods defined outside the package" tags = [:preprocessing, :density_compensation, :coil_compression, :sensitivity_maps] begin
    using LinearAlgebra

    struct UnitDCF <: Ristretto.DensityCompensation end
    Ristretto.density_compensation(::UnitDCF, traj, image_size; array_type = Array) = ones(eltype(traj), size(traj)[2:end])
    struct KeepFirstCoils <: Ristretto.CoilCompression end
    Ristretto.coil_compression_matrix(::KeepFirstCoils, data, n_virtual, coil_dim) =
        Matrix{eltype(data)}(I, n_virtual, size(data, coil_dim))
    struct FlatMaps <: Ristretto.SensitivityEstimation end
    Ristretto.estimate_sensitivities(::FlatMaps, kspace, coil_dim, is3D) =
        fill(eltype(kspace)(1 / sqrt(size(kspace, coil_dim))), size(kspace))
    struct FixedDelay <: Ristretto.GradientDelay end
    Ristretto.estimate_gradient_delays(::FixedDelay, traj, ksp, image_width) = (dx = 0.1, dy = -0.2, dxy = 0.05)
    struct Unimplemented <: Ristretto.CoilCompression end

    traj = radial_trajectory(32, 16)
    ksp_radial = NamedDimsArray{(:sample, :spoke, :coil)}(randn(ComplexF32, 32, 16, 3))
    radial = AcquisitionInfo(ksp_radial; trajectory = traj, image_size = (16, 16))
    @test all(==(1), unname(density_compensation(radial; method = UnitDCF()).dcf))
    @test estimate_gradient_delays(radial; method = FixedDelay()) == (dx = 0.1, dy = -0.2, dxy = 0.05)

    ksp = randn(ComplexF64, 16, 16, 4)
    cartesian = AcquisitionInfo(NamedDimsArray{(:kx, :ky, :coil)}(ksp))
    @test unname(compress_coils(cartesian, 2; method = KeepFirstCoils()).kspace_data) ≈ ksp[:, :, 1:2]
    @test_throws "does not implement coil_compression_matrix" compress_coils(cartesian, 2; method = Unimplemented())
    maps = estimate_sensitivities(cartesian; method = FlatMaps()).sensitivity_maps
    @test unname(maps) ≈ fill(0.5, 16, 16, 4)
    @test dimnames(maps) == (:x, :y, :coil)
end
