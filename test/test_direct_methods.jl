@testmodule DirectMethodPhantom begin
    using FFTW
    using NamedDims
    using Ristretto: CartesianAcquisitionInfo

    export coil_kspace, regular_mask, partial_fourier_mask, direct_acq

    # Fully sampled multi-coil k-space of a magnitude phantom with smooth coils: dims
    # (kx, ky, coil, frames...).
    function coil_kspace(img::AbstractArray, sens::AbstractArray)
        Nx, Ny = size(img, 1), size(img, 2)
        Nc = size(sens, 3)
        frames = size(img)[3:end]
        full = zeros(ComplexF64, Nx, Ny, Nc, frames...)
        for f in CartesianIndices(frames), c in 1:Nc
            full[:, :, c, f] = fftshift(fft(ifftshift(img[:, :, f] .* sens[:, :, c])))
        end
        return full
    end

    # Stride-R lines plus a contiguous ACS block of the given rows.
    function regular_mask(Ny, R, acs)
        m = falses(Ny)
        m[1:R:Ny] .= true
        m[acs] .= true
        return m
    end

    function partial_fourier_mask(Ny, last_line)
        m = falses(Ny)
        m[1:last_line] .= true
        return m
    end

    function direct_acq(full, mask; maps = nothing, extra_dims = ())
        names = (:kx, :ky, :coil, extra_dims...)
        sel = full[:, mask, ntuple(_ -> Colon(), ndims(full) - 2)...]
        smaps = isnothing(maps) ? nothing : NamedDimsArray{(:x, :y, :coil)}(maps)
        return CartesianAcquisitionInfo(
            NamedDimsArray{names}(sel);
            is3D = false, image_size = (size(full, 1), size(full, 2)), subsampling = (:, mask),
            sensitivity_maps = smaps,
        )
    end
end

@testsnippet CoilAxisSplitSetup begin
    using Ristretto
    using NamedDims
    using Test

    # Two frames of a square phantom through four coils, regularly undersampled with a calibration
    # block (`_r`) or partial-Fourier sampled (`_pf`), with and without maps.
    Nx, Ny, Nc, Nt = 32, 32, 4, 2
    sens = synthetic_sensitivities(ComplexF64, Nx, Ny, Nc)
    img = zeros(ComplexF64, Nx, Ny, Nt)
    img[8:24, 8:24, 1] .= 1.0
    img[8:24, 8:24, 2] .= 0.8
    full = coil_kspace(img, sens)
    mask_r = regular_mask(Ny, 2, 11:22)
    mask_pf = partial_fourier_mask(Ny, 22)
    acq_r = direct_acq(full, mask_r; extra_dims = (:time,))
    acq_pf = direct_acq(full, mask_pf; extra_dims = (:time,))
    acq_r_maps = direct_acq(full, mask_r; maps = sens, extra_dims = (:time,))
    acq_pf_maps = direct_acq(full, mask_pf; maps = sens, extra_dims = (:time,))
    split_and_whole(acq, M) = (
        reconstruct(acq, M; verbosity = Silent()),
        reconstruct(acq, M; verbosity = Silent(), disable_task_splitting = true),
    )
end

@testitem "Direct methods: the coil axis under task splitting" tags = [:reconstruction, :acquisition, :task_splitting, :direct_methods] setup = [SyntheticCoils, DirectMethodPhantom, CoilAxisSplitSetup] begin
    # Without maps, a method that combines the coils needs every channel at once: the coil axis is
    # not a batch dimension, and the result has none.
    for (acq, M) in (
            (acq_r, GRAPPA(calib_size = (32, 12))),
            (acq_r, SPIRiT(calib_size = (32, 12), maxit = 6)),
            (acq_pf, Homodyne(coil_combination = RootSumSquares())),
            (acq_pf, POCS(maxit = 4, coil_combination = RootSumSquares())),
            (acq_pf, PhaseConstrained(coil_combination = RootSumSquares())),
            (acq_r, DirectReconstruction(RootSumSquares())),
        )
        split, whole = split_and_whole(acq, M)
        @test dimnames(split) == (:x, :y, :time)
        @test unname(split) ≈ unname(whole)
    end
    obj = abs.(img[:, :, 1]) .> 0.5
    grappa = reconstruct(acq_r, GRAPPA(calib_size = (32, 12)); verbosity = Silent())
    @test isapprox(abs.(unname(grappa)[:, :, 1])[obj], ones(count(obj)); rtol = 0.05)
end

@testitem "Direct methods: the coil axis under task splitting: NoCoilCombination" tags = [:reconstruction, :acquisition, :task_splitting, :direct_methods] setup = [SyntheticCoils, DirectMethodPhantom, CoilAxisSplitSetup] begin
    # GRAPPA and SPIRiT need every channel even when they leave the channels uncombined.
    grappa = reconstruct(acq_r, GRAPPA(calib_size = (32, 12)); verbosity = Silent())
    g_nocomb = GRAPPA(calib_size = (32, 12), coil_combination = NoCoilCombination())
    split, whole = split_and_whole(acq_r, g_nocomb)
    @test dimnames(split) == (:x, :y, :coil, :time)
    @test unname(split) ≈ unname(whole)
    @test dropdims(sqrt.(sum(abs2, unname(split); dims = 3)); dims = 3) ≈ unname(grappa)

    # With maps, NoCoilCombination puts back a coil axis the image dimensions do not have.
    for (acq, M) in (
            (acq_r_maps, g_nocomb),
            (acq_pf_maps, Homodyne(coil_combination = NoCoilCombination())),
            (acq_r_maps, DirectReconstruction(NoCoilCombination())),
        )
        split, whole = split_and_whole(acq, M)
        @test dimnames(split) == (:x, :y, :coil, :time)
        @test size(split) == (Nx, Ny, Nc, Nt)
        @test unname(split) ≈ unname(whole)
    end
    @test Ristretto.output_dims(KSpaceToImage(NoCoilCombination()), direct_acq(full[:, :, :, 1], mask_r; maps = sens)) ==
        (:x, :y, :coil)
end

@testitem "Direct methods: the coil axis under task splitting: default combination with maps" tags = [:reconstruction, :acquisition, :task_splitting, :direct_methods] setup = [SyntheticCoils, DirectMethodPhantom, CoilAxisSplitSetup] begin
    # With maps, the default combination of every method leaves the frames as the only extra axis.
    for (acq, M) in (
            (acq_pf_maps, Homodyne()),
            (acq_pf_maps, POCS(maxit = 4)),
            (acq_pf_maps, PhaseConstrained()),
            (acq_r_maps, GRAPPA(calib_size = (32, 12))),
            (acq_r_maps, SPIRiT(calib_size = (32, 12), maxit = 6)),
        )
        rec = reconstruct(acq, M; verbosity = Silent())
        @test size(rec) == (Nx, Ny, Nt)
        @test dimnames(rec) == (:x, :y, :time)
    end
end

@testitem "Direct methods: the coil axis under task splitting: unscaled output" tags = [:reconstruction, :acquisition, :task_splitting, :direct_methods] setup = [SyntheticCoils, DirectMethodPhantom, CoilAxisSplitSetup] begin
    # A direct reconstruction is not scaled, so asking for the output in scaled units changes
    # nothing, whether or not the task is split.
    plain = reconstruct(acq_r_maps, DirectReconstruction(); verbosity = Silent())
    for disable_task_splitting in (false, true)
        x = reconstruct(
            acq_r_maps, DirectReconstruction(); verbosity = Silent(),
            disable_inverse_scale_output = true, disable_task_splitting,
        )
        @test unname(x) ≈ unname(plain)
    end
end

@testitem "GRAPPA and SPIRiT: the calibration region" tags = [:reconstruction, :acquisition, :parallel_imaging, :direct_methods] setup = [SyntheticCoils, DirectMethodPhantom] begin
    using Ristretto
    using Ristretto: check_applicable
    using NamedDims
    using LinearAlgebra
    using Test

    Nx, Ny, Nc = 32, 32, 4
    sens = synthetic_sensitivities(ComplexF64, Nx, Ny, Nc)
    img = zeros(ComplexF64, Nx, Ny)
    img[8:24, 8:24] .= 1.0
    full = coil_kspace(img, sens)
    acq = direct_acq(full, regular_mask(Ny, 2, 11:22))
    obj = abs.(img) .> 0.5
    err(rec) = norm(abs.(unname(rec))[obj] .- 1) / sqrt(count(obj))

    # The default calibration window (24 × 24) is larger than the ACS block: calibration uses the
    # fully sampled part of the window only. Calibrated on the whole window, GRAPPA's error on the
    # 8-line block is 0.027 and SPIRiT's on the 12-line block 0.063.
    @test err(reconstruct(direct_acq(full, regular_mask(Ny, 2, 13:20)), GRAPPA(); verbosity = Silent())) < 0.015
    @test err(reconstruct(acq, SPIRiT(maxit = 20); verbosity = Silent())) < 0.03

    # An odd window is centered like an even one and keeps its size.
    @test err(reconstruct(acq, GRAPPA(calib_size = (31, 11)); verbosity = Silent())) < 0.05
    @test err(reconstruct(acq, SPIRiT(calib_size = (31, 11), maxit = 20); verbosity = Silent())) < 0.05

    # No fully sampled center: nothing to calibrate on, for either form of SPIRiT.
    no_acs = direct_acq(full, regular_mask(Ny, 2, 1:0))
    @test_throws ArgumentError check_applicable(SPIRiT(), no_acs)
    @test_throws ArgumentError reconstruct(no_acs, SPIRiT(iterative = true); verbosity = Silent())

    # Fewer calibration patches than kernel weights: the fit is underdetermined.
    @test_throws "calibration" check_applicable(GRAPPA(kernel_size = (8, 3), calib_size = (10, 12)), acq)

    # Iterative SPIRiT on single-precision data with maps combines the channels with them.
    acq_maps = direct_acq(ComplexF32.(full), regular_mask(Ny, 2, 11:22); maps = ComplexF32.(sens))
    x_it = reconstruct(acq_maps, SPIRiT(kernel_size = (5, 5), calib_size = (32, 12), maxit = 20, iterative = true); verbosity = Silent())
    @test parent(x_it) isa NamedDimsArray
    @test dimnames(x_it) == (:x, :y)
    @test err(x_it) < 0.2
end

@testitem "GRAPPA and SPIRiT: calibration on calibration profiles" tags = [:reconstruction, :acquisition, :parallel_imaging, :direct_methods] setup = [SyntheticCoils, DirectMethodPhantom] begin
    using Ristretto
    using Ristretto: check_applicable
    using NamedDims
    using LinearAlgebra
    using Test

    Nx, Ny, Nc, Nz = 32, 32, 4, 2
    sens = synthetic_sensitivities(ComplexF64, Nx, Ny, Nc)
    img = zeros(ComplexF64, Nx, Ny, Nz)
    img[8:24, 8:24, 1] .= 1.0
    img[10:22, 6:26, 2] .= 0.8
    full = coil_kspace(img, sens)
    acs = 11:22
    # The ACS lines of each slice as calibration profiles (readout centered, ky from the center).
    function calibration_group(zs)
        samples = reshape(permutedims(full[:, acs, :, zs], (1, 3, 2, 4)), Nx, Nc, :)
        counters = (; ky = repeat(acs .- (Ny ÷ 2 + 1), length(zs)), slice = repeat(zs .- 1, inner = length(acs)))
        return ProfileGroup(:calibration, samples; counters, center_sample = Nx ÷ 2)
    end
    # The imaging lines lie on the stride-2 lattice only; the ACS block is in the profiles.
    lattice = regular_mask(Ny, 2, 1:0)
    g = calibration_group(1:Nz)
    acq = AcquisitionInfo(direct_acq(full, lattice; extra_dims = (:z,)); extra_profiles = [g])
    merged = direct_acq(full, regular_mask(Ny, 2, acs); extra_dims = (:z,))
    obj = abs.(img) .> 0.5
    err(rec) = norm(abs.(unname(rec))[obj] .- abs.(img)[obj]) / sqrt(count(obj))

    for (name, M) in (("GRAPPA", GRAPPA), ("SPIRiT", SPIRiT))
        kw = M === SPIRiT ? (; calib_size = (32, 12), maxit = 20) : (; calib_size = (32, 12))
        @test_throws "say which to calibrate the $name kernel on" check_applicable(M(; kw...), acq)
        @test_throws ArgumentError reconstruct(acq, M(; kw..., calibration = :kspace); verbosity = Silent())
        @test_throws "carries no :calibration profiles" check_applicable(M(; kw..., calibration = :extra_profiles), merged)
        @test_throws "calibration must be :kspace or :extra_profiles" M(; calibration = :noise)
        x = reconstruct(acq, M(; kw..., calibration = :extra_profiles); verbosity = Silent())
        # GRAPPA synthesizes the missing ACS lines as well as the data hold them; SPIRiT, with
        # fewer acquired samples to keep, ends further from the truth (0.051 against 0.019).
        reference = reconstruct(merged, M(; kw...); verbosity = Silent())
        if M === GRAPPA
            @test err(x) < 0.02
            @test norm(unname(x) - unname(reference)) / norm(unname(reference)) < 0.02
        else
            @test err(x) < 0.07
        end
        # Every slice calibrates on its own profiles: the other slice's profiles do worse.
        swapped = ProfileGroup(:calibration, g.samples; counters = (; ky = g.counters.ky, slice = 1 .- g.counters.slice), g.center_sample)
        x_swapped = reconstruct(AcquisitionInfo(acq; extra_profiles = [swapped]), M(; kw..., calibration = :extra_profiles); verbosity = Silent())
        @test err(x_swapped) > 1.5 * err(x)
        # Task splitting asked for does not separate the slices from their profiles.
        forced = reconstruct(acq, M(; kw..., calibration = :extra_profiles); verbosity = Silent(), disable_task_splitting = false)
        @test unname(forced) ≈ unname(x)
    end

    # The SPIRiT kernel fitted on the profiles is the one fitted on the same lines in the k-space.
    single = AcquisitionInfo(direct_acq(full[:, :, :, 1], lattice); extra_profiles = [calibration_group(1:1)])
    @test Ristretto.spirit_kernel(single; calib_size = (32, 12), calibration = :extra_profiles) ≈
        Ristretto.spirit_kernel(direct_acq(full[:, :, :, 1], regular_mask(Ny, 2, acs)); calib_size = (32, 12))
    x_it = reconstruct(single, SPIRiT(; calib_size = (32, 12), maxit = 30, iterative = true, calibration = :extra_profiles); verbosity = Silent())
    obj1 = obj[:, :, 1]
    @test norm(abs.(unname(x_it))[obj1] .- 1) / sqrt(count(obj1)) < 0.05
end

@testsnippet PartialFourierCoilSetup begin
    using Ristretto
    using NamedDims
    using Test

    # A square phantom through four coils, acquired on the first 22 of 32 lines, with and without
    # maps.
    Nx, Ny, Nc = 32, 32, 4
    sens = synthetic_sensitivities(ComplexF64, Nx, Ny, Nc)
    img = zeros(ComplexF64, Nx, Ny)
    img[8:24, 8:24] .= 1.0
    full = coil_kspace(img, sens)
    mask = partial_fourier_mask(Ny, 22)
    acq = direct_acq(full, mask)
    acq_maps = direct_acq(full, mask; maps = sens)
end

@testitem "Partial Fourier methods: coil combination and band" tags = [:reconstruction, :acquisition, :partial_fourier, :direct_methods] setup = [SyntheticCoils, DirectMethodPhantom, PartialFourierCoilSetup] begin
    using Ristretto: check_applicable

    obj = abs.(img) .> 0.5

    for M in (Homodyne, POCS, PhaseConstrained)
        # Without maps the default leaves the channels uncombined, and naming the maps-based
        # combination is an error.
        @test dimnames(reconstruct(acq, M(); verbosity = Silent())) == (:x, :y, :coil)
        @test_throws ArgumentError check_applicable(M(coil_combination = AdjointSensitivity()), acq)

        # With maps, root-sum-of-squares ignores them and combines the per-coil images.
        per_coil = reconstruct(acq_maps, M(coil_combination = NoCoilCombination()); verbosity = Silent())
        @test dimnames(per_coil) == (:x, :y, :coil)
        rss = reconstruct(acq_maps, M(coil_combination = RootSumSquares()); verbosity = Silent())
        @test dimnames(rss) == (:x, :y)
        @test unname(rss) ≈ dropdims(sqrt.(sum(abs2, unname(per_coil); dims = 3)); dims = 3)
        @test isapprox(abs.(unname(rss))[obj], ones(count(obj)); rtol = 0.1)
    end

    # PhaseConstrained stops on a relative residual, so scaling the data scales the image.
    pc = PhaseConstrained(tol = 1.0e-4, maxit = 100)
    small = direct_acq(1.0e-6 .* full, mask; maps = sens)
    @test 1.0e6 .* unname(reconstruct(small, pc; verbosity = Silent())) ≈ unname(reconstruct(acq_maps, pc; verbosity = Silent())) rtol = 1.0e-6

    # The acquired range must reach past the k-space center.
    far = falses(Ny)
    far[20:Ny] .= true
    @test_throws "center" partial_fourier_band(direct_acq(full, far))
end

@testitem "Partial Fourier methods: coil combination and band: device runs" tags = [:reconstruction, :acquisition, :gpu, :partial_fourier, :direct_methods] setup = [SyntheticCoils, DirectMethodPhantom, PartialFourierCoilSetup, GpuEnvSetup, GpuHelpers] begin
    # The phase estimate and PhaseConstrained's CG amplify the device's rounding differences, as
    # in the PhaseConstrained device test.
    run_on_devices(M, a) = test_on_devices(a -> reconstruct(a, M; verbosity = Silent()), a; rtol = 1.0e-3)
    # Every method leaves the channels of a maps-less acquisition uncombined by default. The
    # combinations are applied to the per-coil images by code the three methods share, so Homodyne
    # alone also runs root-sum-of-squares with maps; leaving the channels uncombined with maps only
    # skips that sum.
    for M in (Homodyne(), POCS(), PhaseConstrained())
        run_on_devices(M, acq)
    end
    run_on_devices(Homodyne(coil_combination = RootSumSquares()), acq_maps)
end

@testitem "Direct methods reject what they cannot reconstruct" tags = [:reconstruction, :acquisition, :direct_methods] setup = [SyntheticCoils, DirectMethodPhantom] begin
    using Ristretto
    using Ristretto: check_applicable, CartesianAcquisitionInfo, NonCartesianAcquisitionInfo
    using NamedDims
    using Test

    Nx, Ny, Nc, Nt = 32, 32, 4, 2
    methods = (GRAPPA(), SPIRiT(), Homodyne(), POCS(), PhaseConstrained())

    traj = rand(Float32, 2, 64, 4) .- 0.5f0
    noncart = NonCartesianAcquisitionInfo(rand(ComplexF32, 64, 4, Nc); trajectory = traj, image_size = (16, 16))
    for M in methods
        @test_throws ArgumentError check_applicable(M, noncart)
    end

    mask = regular_mask(Ny, 2, 11:22)
    acq3 = CartesianAcquisitionInfo(
        NamedDimsArray{(:kx, :ky, :kz, :coil)}(rand(ComplexF32, Nx, count(mask), 8, Nc));
        is3D = true, image_size = (Nx, Ny, 8), subsampling = (:, mask, :),
    )
    for M in methods
        @test_throws "2D" check_applicable(M, acq3)
    end

    # SPIRiT's k-space operator is one multi-coil 2D k-space; a frame axis is not supported.
    sens = synthetic_sensitivities(ComplexF64, Nx, Ny, Nc)
    img = zeros(ComplexF64, Nx, Ny, Nt)
    img[8:24, 8:24, :] .= 1.0
    dyn = direct_acq(coil_kspace(img, sens), mask; extra_dims = (:time,))
    @test_throws ArgumentError reconstruct(dyn, SPIRiT(calib_size = (32, 12), iterative = true); verbosity = Silent())

    # SPIRiT's consistency weight has no effect on its hard-consistency solve, so it is not a field.
    @test_throws MethodError SPIRiT(λ = 1.0)
end

@testitem "spirit_kernel is the kernel SPIRiT calibrates" tags = [:reconstruction, :regularization, :parallel_imaging, :direct_methods] setup = [SyntheticCoils, DirectMethodPhantom] begin
    using Ristretto
    using NamedDims
    using Test

    Nx, Ny, Nc = 32, 32, 4
    sens = synthetic_sensitivities(ComplexF64, Nx, Ny, Nc)
    img = zeros(ComplexF64, Nx, Ny)
    img[8:24, 8:24] .= 1.0
    acq = direct_acq(coil_kspace(img, sens), regular_mask(Ny, 2, 11:22))

    kernel = Ristretto.spirit_kernel(acq; kernel_size = (5, 5), calib_size = (32, 12))
    @test size(kernel) == (5, 5, Nc, Nc)
    @test all(c -> iszero(kernel[3, 3, c, c]), 1:Nc)

    hand_built = reconstruct(
        acq,
        IterativeReconstruction(
            SPIRiTConsistency(kernel);
            signal_model = KSpaceToImage(RootSumSquares()), fidelity = HardConsistency(),
            algorithm = FISTA(adaptive = true), maxit = 10,
        );
        verbosity = Silent(),
    )
    lowered = reconstruct(acq, SPIRiT(kernel_size = (5, 5), calib_size = (32, 12), maxit = 10, iterative = true); verbosity = Silent())
    @test unname(hand_built) ≈ unname(lowered)
end
