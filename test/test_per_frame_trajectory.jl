@testmodule PerFrameTrajectory begin
    using NamedDims
    using Ristretto
    using Ristretto: NonCartesianAcquisitionInfo, parts

    export radial_spokes, rotating_series, moving_square, gaussian_maps, align_nrmse, spoke_count_series, coupled

    # `nspokes` radial spokes whose angles continue from spoke `first` (0.3 rad apart), so consecutive
    # frames of a series sample different directions.
    function radial_spokes(nsamples, nspokes, first)
        r = (-(nsamples ÷ 2):(nsamples - nsamples ÷ 2 - 1)) ./ nsamples
        t = Array{Float32}(undef, 2, nsamples, nspokes)
        for j in 1:nspokes
            θ = (first + j - 1) * 0.3
            t[1, :, j] .= r .* cos(θ)
            t[2, :, j] .= r .* sin(θ)
        end
        return t
    end

    rotating_series(nsamples, nspokes, nframes) = stack(radial_spokes(nsamples, nspokes, nspokes * (t - 1)) for t in 1:nframes)

    function moving_square(n, nframes)
        img = zeros(ComplexF32, n, n, nframes)
        for t in 1:nframes
            img[(n ÷ 4 + 1):(3n ÷ 4), (n ÷ 4 + t):(n ÷ 2 + 4 + t), t] .= 1
        end
        return img
    end

    gaussian_maps(n, nc) = ComplexF32.(stack([exp(-((i - 8c)^2 + (j - n ÷ 2)^2) / 300) * cis(0.1c) for i in 1:n, j in 1:n] for c in 1:nc))

    # NRMSE of magnitudes after a least-squares scale.
    function align_nrmse(x, ref)
        a = vec(abs.(unname(x)))
        b = vec(abs.(ref))
        return sqrt(sum(abs2, a .* (sum(a .* b) / sum(abs2, a)) .- b) / sum(abs2, b))
    end

    # A golden-angle radial series whose frames hold 5 and 7 spokes: the k-space, the trajectory and
    # the dcf are held one frame at a time, ragged along the spoke axis. `frame_acq(acq, t)` is
    # frame t on its own: the same samples, trajectory and maps as an ordinary dense acquisition.
    function spoke_count_series()
        n, ns, nc = 16, 32, 3
        counts = [5, 7, 5, 7]
        nt = length(counts)
        golden = Float32(π * (3 - sqrt(5)))
        first_spoke = cumsum([0; counts[1:(end - 1)]])
        function golden_spokes(nspokes, first)
            r = (-(ns ÷ 2):(ns - ns ÷ 2 - 1)) ./ ns
            return Float32.(stack(vcat((r .* cos(golden * k))', (r .* sin(golden * k))') for k in first:(first + nspokes - 1)))
        end
        traj_parts = [NamedDimsArray{(:coord, :sample, :spoke)}(golden_spokes(counts[t], first_spoke[t])) for t in 1:nt]
        traj = PartitionedArray(traj_parts; ragged_dim = 3, dimnames = (:coord, :sample, :spoke, :time))
        smaps = NamedDimsArray{(:x, :y, :coil)}(gaussian_maps(n, nc))
        truth = NamedDimsArray{(:x, :y, :time)}(moving_square(n, nt))

        template = NonCartesianAcquisitionInfo(; trajectory = traj, sensitivity_maps = smaps, image_size = (n, n))
        acq = simulate_acquisition(truth, template; inverse_crime_check = false, keep_sensitivity_maps = true)

        frame_acq(acq, t; kwargs...) = NonCartesianAcquisitionInfo(
            parts(acq.kspace_data)[t]; trajectory = traj_parts[t], image_size = (n, n),
            sensitivity_maps = acq.sensitivity_maps, kwargs...,
        )
        return (; n, ns, nc, counts, nt, traj_parts, traj, smaps, truth, acq, frame_acq)
    end

    # A solve that couples the frames through a temporal regularizer.
    coupled(alg) = IterativeReconstruction(L1TemporalFourier(1.0f-3; time_dim = :time); algorithm = alg)
end

@testitem "Per-frame trajectory: Fourier operator" tags = [:encoding, :nfft, :per_frame] setup = [PerFrameTrajectory] begin
    using Ristretto
    using Ristretto: get_fourier_operator, get_image_dims, NonCartesianAcquisitionInfo, _get_sample_dims_count
    using NamedDims, LinearAlgebra, Random

    n, ns, nsp, nc, nt = 16, 32, 10, 3, 4
    traj = rotating_series(ns, nsp, nt)
    ksp = rand(MersenneTwister(1), ComplexF32, ns, nsp, nc, nt)
    x = rand(MersenneTwister(2), ComplexF32, n, n, nc, nt)

    # Frame t of every coil goes through frame t's own NFFT.
    F = get_fourier_operator(ksp, (n, n), traj)
    @test size(F, 2) == (n, n, nc, nt)
    @test size(F, 1) == (ns, nsp, nc, nt)
    single = [get_fourier_operator(ksp[:, :, 1, 1], (n, n), traj[:, :, :, t]) for t in 1:nt]
    ref = stack(stack(single[t] * x[:, :, c, t] for c in 1:nc) for t in 1:nt)
    @test F * x ≈ ref
    y = rand(MersenneTwister(3), ComplexF32, ns, nsp, nc, nt)
    @test dot(F * x, y) ≈ dot(x, F' * y) rtol = 1.0e-4

    # The named form resolves the frame axis by name and builds the same operator.
    kn = NamedDimsArray{(:sample, :spoke, :coil, :time)}(ksp)
    tn = NamedDimsArray{(:coord, :sample, :spoke, :time)}(traj)
    Fn = get_fourier_operator(kn, (n, n), tn)
    @test parent(Fn * NamedDimsArray{(:x, :y, :coil, :time)}(x)) ≈ ref

    acq = NonCartesianAcquisitionInfo(kn; trajectory = tn, image_size = (n, n))
    @test _get_sample_dims_count(acq) == 2
    @test get_image_dims(acq) == (:x, :y, :coil, :time)

    # A per-frame DCF is sliced with the trajectory.
    dcf = rand(MersenneTwister(4), Float32, ns, nsp, nt)
    Fd = get_fourier_operator(ksp, (n, n), traj; dcf)
    single_d = [get_fourier_operator(ksp[:, :, 1, 1], (n, n), traj[:, :, :, t]; dcf = dcf[:, :, t]) for t in 1:nt]
    @test Fd' * y ≈ stack(stack(single_d[t]' * y[:, :, c, t] for c in 1:nc) for t in 1:nt)

    # A shared trajectory is still read as shared, and a trajectory that fits neither way is rejected.
    @test _get_sample_dims_count(NonCartesianAcquisitionInfo(ksp; trajectory = traj[:, :, :, 1], image_size = (n, n))) == 2
    @test_throws ArgumentError NonCartesianAcquisitionInfo(ksp; trajectory = rotating_series(ns, nsp, nt + 1), image_size = (n, n))

    # By size alone, a coil count equal to the frame count reads as a shared trajectory with three
    # sample axes (what such a trajectory always meant); naming the axes resolves it.
    ksq = rand(ComplexF32, ns, nsp, nt, nt)
    @test _get_sample_dims_count(NonCartesianAcquisitionInfo(ksq; trajectory = traj, image_size = (n, n))) == 3
    named_sq = NonCartesianAcquisitionInfo(
        NamedDimsArray{(:sample, :spoke, :coil, :time)}(ksq); trajectory = tn, image_size = (n, n),
    )
    @test _get_sample_dims_count(named_sq) == 2
end

@testitem "Per-frame trajectory: simulation, DCF and reconstruction" tags = [:acquisition, :nfft, :reconstruction, :density_compensation, :per_frame] setup = [PerFrameTrajectory] begin
    using Ristretto
    using Ristretto: NonCartesianAcquisitionInfo
    using NamedDims

    n, ns, nsp, nc, nt = 32, 64, 24, 4, 6
    traj = rotating_series(ns, nsp, nt)
    img = moving_square(n, nt)
    smaps = gaussian_maps(n, nc)
    template = NonCartesianAcquisitionInfo(;
        trajectory = NamedDimsArray{(:coord, :sample, :spoke, :time)}(traj),
        sensitivity_maps = NamedDimsArray{(:x, :y, :coil)}(smaps), image_size = (n, n),
    )
    acq = simulate_acquisition(NamedDimsArray{(:x, :y, :time)}(img), template; inverse_crime_check = false, keep_sensitivity_maps = true)
    @test dimnames(acq.kspace_data) == (:sample, :spoke, :coil, :time)
    @test size(acq.kspace_data) == (ns, nsp, nc, nt)

    # Each frame's samples are that frame's image seen through that frame's trajectory.
    for t in (1, nt)
        one = simulate_acquisition(
            NamedDimsArray{(:x, :y)}(img[:, :, t]),
            NonCartesianAcquisitionInfo(;
                trajectory = NamedDimsArray{(:coord, :sample, :spoke)}(traj[:, :, :, t]),
                sensitivity_maps = NamedDimsArray{(:x, :y, :coil)}(smaps), image_size = (n, n),
            ); inverse_crime_check = false, keep_sensitivity_maps = true
        )
        @test parent(acq.kspace_data)[:, :, :, t] ≈ parent(one.kspace_data)
    end

    # One set of density weights per frame, each from that frame's samples alone.
    acqd = density_compensation(acq)
    @test size(acqd.dcf) == (ns, nsp, nt)
    @test parent(acqd.dcf)[:, :, 2] ≈ density_compensation(PipeMenonDCF(), traj[:, :, :, 2], (n, n))

    xg = reconstruct(acqd, DirectReconstruction(); verbosity = Silent())
    @test dimnames(xg) == (:x, :y, :time)
    @test align_nrmse(parent(xg) ./ sum(abs2, smaps; dims = 3), img) < 0.35

    # CG-SENSE with the frames' own trajectories recovers the series; the same k-space
    # reconstructed as if every frame shared frame 1's trajectory does not.
    xc = reconstruct(acq, IterativeReconstruction(; maxit = 30); verbosity = Silent())
    @test align_nrmse(xc, img) < 0.1
    shared = NonCartesianAcquisitionInfo(
        acq.kspace_data; trajectory = NamedDimsArray{(:coord, :sample, :spoke)}(traj[:, :, :, 1]),
        sensitivity_maps = acq.sensitivity_maps, image_size = (n, n),
    )
    @test align_nrmse(reconstruct(shared, IterativeReconstruction(; maxit = 30); verbosity = Silent()), img) > 0.3

    # A temporal regularizer couples the frames through the per-frame operator.
    xl = reconstruct(acq, IterativeReconstruction(LowRank(0.01; column_dim = :time); maxit = 20); verbosity = Silent())
    @test size(xl) == (n, n, nt)
    @test align_nrmse(xl, img) < 0.2

    # Maps are estimated from the time-averaged gridded images.
    est = estimate_sensitivities(NonCartesianAcquisitionInfo(acq; sensitivity_maps = nothing))
    @test dimnames(est.sensitivity_maps) == (:x, :y, :coil)
    @test size(est.sensitivity_maps) == (n, n, nc)

    # Gradient delays pool the spokes of every frame and correct every frame alike.
    @test all(abs.(values(estimate_gradient_delays(acq))) .< 1.0e-2)
    @test size(correct_gradient_delays(acq).trajectory) == size(traj)
end

@testitem "Per-frame trajectory: simulation reads frames as the constructor does" tags = [:acquisition, :nfft, :simulation, :per_frame] setup = [PerFrameTrajectory] begin
    using Ristretto: NonCartesianAcquisitionInfo

    # A plain-array trajectory with as many spokes as the image has frames: sizes cannot tell its
    # spoke axis from a frame axis, so it is shared, every frame getting all of its spokes.
    n, ns, nsp, nc = 16, 32, 6, 3
    traj = radial_spokes(ns, nsp, 0)
    smaps = rand(ComplexF32, n, n, nc)
    shared = NonCartesianAcquisitionInfo(nothing; trajectory = traj, image_size = (n, n), sensitivity_maps = smaps)
    @test size(simulate_acquisition(rand(ComplexF32, n, n, nsp), shared; inverse_crime_check = false, keep_sensitivity_maps = true).kspace_data) == (ns, nsp, nc, nsp)
    # Named axes make the same trajectory a per-frame one, a spoke per frame.
    named = NonCartesianAcquisitionInfo(
        nothing; trajectory = NamedDimsArray{(:coord, :sample, :time)}(traj), image_size = (n, n), sensitivity_maps = smaps,
    )
    @test size(simulate_acquisition(NamedDimsArray{(:x, :y, :time)}(rand(ComplexF32, n, n, nsp)), named; inverse_crime_check = false, keep_sensitivity_maps = true).kspace_data) == (ns, nc, nsp)
    # An acquisition that carries k-space has had its frames read by its constructor already.
    template = NonCartesianAcquisitionInfo(
        zeros(ComplexF32, ns, nc, nsp); trajectory = traj, image_size = (n, n), sensitivity_maps = smaps,
    )
    @test size(simulate_acquisition(rand(ComplexF32, n, n, nsp), template; inverse_crime_check = false, keep_sensitivity_maps = true).kspace_data) == (ns, nc, nsp)

    # 4-D maps of a 2-D encoding are `(x, y, coil, slice)`: the coil count is their third axis.
    nsl = 2
    multislice = NonCartesianAcquisitionInfo(
        nothing; trajectory = traj, image_size = (n, n), sensitivity_maps = rand(ComplexF32, n, n, nc, nsl),
    )
    @test size(simulate_acquisition(rand(ComplexF32, n, n, nsl), multislice; inverse_crime_check = false, keep_sensitivity_maps = true).kspace_data) == (ns, nsp, nc, nsl)
end

@testitem "Per-frame trajectory: frame_dims for an ambiguous layout" tags = [:acquisition, :nfft, :reconstruction, :per_frame] setup = [PerFrameTrajectory] begin
    using Ristretto
    using Ristretto: NonCartesianAcquisitionInfo, get_image_dims, _get_sample_dims_count
    using NamedDims

    n, ns, nsp, nt = 32, 64, 24, 6
    traj = NamedDimsArray{(:coord, :sample, :spoke, :time)}(rotating_series(ns, nsp, nt))
    img = moving_square(n, nt)
    one_coil = simulate_acquisition(
        NamedDimsArray{(:x, :y, :time)}(img),
        NonCartesianAcquisitionInfo(;
            trajectory = traj, sensitivity_maps = NamedDimsArray{(:x, :y, :coil)}(ones(ComplexF32, n, n, 1)),
            image_size = (n, n),
        ); inverse_crime_check = false
    )
    ksp = parent(one_coil.kspace_data)

    # Single-coil k-space without a coil axis has the trajectory's own names, which fit both a
    # shared trajectory over three sample axes and a per-frame one: shared unless told.
    k3 = NamedDimsArray{(:sample, :spoke, :time)}(ksp[:, :, 1, :])
    @test _get_sample_dims_count(NonCartesianAcquisitionInfo(k3; trajectory = traj, image_size = (n, n))) == 3
    acq = NonCartesianAcquisitionInfo(k3; trajectory = traj, image_size = (n, n), frame_dims = 1)
    @test acq.frame_dims == 1
    @test get_image_dims(acq) == (:x, :y, :time)
    @test AcquisitionInfo(k3; trajectory = traj, image_size = (n, n), frame_dims = 1).frame_dims == 1
    xc = reconstruct(acq, IterativeReconstruction(; maxit = 30); verbosity = Silent())
    @test size(xc) == (n, n, nt)
    @test align_nrmse(xc, img) < 0.15

    # The count is checked against the layout.
    @test_throws "frame_dims must be between 0 and 2" NonCartesianAcquisitionInfo(k3; trajectory = traj, image_size = (n, n), frame_dims = 3)
    @test_throws "must be the last k-space axes" NonCartesianAcquisitionInfo(
        NamedDimsArray{(:sample, :spoke, :echo)}(ksp[:, :, 1, :]); trajectory = traj, image_size = (n, n), frame_dims = 1
    )

    # Copies keep the count; a task of a split over a singleton :coil axis (k-space without that
    # axis) keeps it too, so the split solve matches the unsplit one.
    @test AcquisitionInfo(acq; kspace_data = 2 .* k3).frame_dims == 1
    acq_c = NonCartesianAcquisitionInfo(NamedDimsArray{(:sample, :spoke, :coil, :time)}(ksp); trajectory = traj, image_size = (n, n))
    @test acq_c.frame_dims == 1

    # A copy with a new trajectory reads the count from it.
    shared = NamedDimsArray{(:coord, :sample, :spoke)}(parent(traj)[:, :, :, 1])
    acq_shared = AcquisitionInfo(acq_c; trajectory = shared)
    @test acq_shared.frame_dims == 0
    @test AcquisitionInfo(acq_shared; trajectory = traj).frame_dims == 1
    method = IterativeReconstruction(TemporalTotalVariation(1.0e-3; time_dim = :time); maxit = 20)
    xt = reconstruct(acq_c, method; verbosity = Silent())
    xt_whole = reconstruct(acq_c, method; verbosity = Silent(), disable_task_splitting = true)
    @test size(xt) == (n, n, 1, nt)
    @test parent(xt) ≈ parent(xt_whole) rtol = 1.0e-3
    @test align_nrmse(xt[:, :, 1, :], img) < 0.15
end

@testitem "Per-frame trajectory: frames with different spoke counts: structure and forward model" tags = [:acquisition, :nfft, :reconstruction, :per_frame] setup = [PerFrameTrajectory] begin
    using Ristretto
    using Ristretto: NonCartesianAcquisitionInfo, get_encoding_operator, parts, nparts, is_partitioned, to_array_partition
    using NamedDims, LinearAlgebra

    (; n, ns, nc, counts, nt, traj_parts, traj, truth, acq, frame_acq) = spoke_count_series()
    ksp = acq.kspace_data
    @test is_partitioned(ksp)
    @test nparts(ksp) == nt
    @test map(p -> size(p, 2), parts(ksp)) == counts
    @test dimnames(ksp) == (:sample, :spoke, :coil, :time)
    @test occursin("spoke: {5,7,5,7}", string(acq))
    @test occursin("trajectory=PartitionedArray", string(acq))

    # The forward model is per frame, one block of each frame's own spoke count.
    𝒜 = get_encoding_operator(acq)
    y = 𝒜 * truth
    @test y ≈ to_array_partition(ksp)
    @test all(t -> size(y.x[t]) == (ns, counts[t], nc), 1:nt)
    for t in 1:nt
        @test y.x[t] ≈ unname(get_encoding_operator(frame_acq(acq, t)) * NamedDimsArray{(:x, :y)}(unname(truth)[:, :, t]))
    end
    x = NamedDimsArray{(:x, :y, :time)}(randn(ComplexF32, n, n, nt))
    @test real(dot(unname(𝒜 * x), y)) ≈ real(dot(unname(x), unname(𝒜' * y))) rtol = 1.0e-4

    # The trajectory and the dcf must be partitioned like the k-space.
    @test_throws "partitioned k-space needs a partitioned trajectory" NonCartesianAcquisitionInfo(
        ksp; trajectory = traj_parts[1], image_size = (n, n)
    )
    @test_throws "a partitioned trajectory needs partitioned k-space" NonCartesianAcquisitionInfo(
        parts(ksp)[1]; trajectory = traj, image_size = (n, n)
    )
    short = PartitionedArray(traj_parts[1:(end - 1)]; ragged_dim = 3, dimnames = (:coord, :sample, :spoke, :time))
    @test_throws "k-space has $nt parts, the trajectory $(nt - 1)" NonCartesianAcquisitionInfo(ksp; trajectory = short, image_size = (n, n))
    @test_throws "the dcf of a partitioned trajectory must be partitioned too" NonCartesianAcquisitionInfo(
        ksp; trajectory = traj, image_size = (n, n), dcf = ones(Float32, ns, 7, nt)
    )
end

@testitem "Per-frame trajectory: frames with different spoke counts: per-frame reconstructions" tags = [:acquisition, :nfft, :reconstruction, :per_frame] setup = [PerFrameTrajectory] begin
    using Ristretto
    using Ristretto: NonCartesianAcquisitionInfo, parts, is_partitioned
    using NamedDims

    (; n, nc, nt, acq, frame_acq) = spoke_count_series()

    # The adjoint reconstruction, and an iterative one split over the frames, equal each frame
    # reconstructed alone.
    x_adj = reconstruct(acq; verbosity = Silent())
    @test dimnames(x_adj) == (:x, :y, :time)
    @test unname(x_adj) isa Array{ComplexF32, 3}
    # λ² = 9 bounds the condition number by about 600, so both solves converge to working precision.
    method = IterativeReconstruction(L2Image(3.0f0); maxit = 300, reltol = 1.0f-12)
    x_l2 = reconstruct(acq, method; verbosity = Silent(), scaling = NoScaling())
    for t in 1:nt
        @test unname(x_adj)[:, :, t] ≈ unname(reconstruct(frame_acq(acq, t); verbosity = Silent())) rtol = 1.0e-5
        x_t = reconstruct(frame_acq(acq, t), method; verbosity = Silent(), scaling = NoScaling())
        @test unname(x_l2)[:, :, t] ≈ unname(x_t) rtol = 1.0e-4
    end

    # Density compensation is computed per frame, and gridding with it equals each frame gridded alone.
    acq_d = density_compensation(acq)
    @test is_partitioned(acq_d.dcf)
    @test dimnames(acq_d.dcf) == (:sample, :spoke, :time)
    x_grid = reconstruct(acq_d, DirectReconstruction(); verbosity = Silent())
    for t in 1:nt
        alone = density_compensation(frame_acq(acq, t))
        @test unname(parts(acq_d.dcf)[t]) ≈ unname(alone.dcf)
        @test unname(x_grid)[:, :, t] ≈ unname(reconstruct(alone, DirectReconstruction(); verbosity = Silent())) rtol = 1.0e-5
    end

    # Without maps, each coil image is the frame's own.
    no_maps = NonCartesianAcquisitionInfo(acq; sensitivity_maps = nothing)
    x_coils = reconstruct(no_maps; verbosity = Silent())
    @test size(x_coils) == (n, n, nc, nt)
    @test unname(x_coils)[:, :, :, 2] ≈ unname(reconstruct(frame_acq(no_maps, 2); verbosity = Silent())) rtol = 1.0e-5

    # Pseudo-replicas add noise to every frame; without a reference a non-Cartesian g-factor is not defined.
    pr = pseudo_replica(acq; replicas = 3, noise_std = 1.0e-2)
    @test size(pr.std) == (n, n, nt)
    @test all(>(0), unname(pr.std))
    @test isnothing(pr.g_factor)
end

@testitem "Per-frame trajectory: frames with different spoke counts: preprocessing" tags = [:acquisition, :nfft, :reconstruction, :per_frame] setup = [PerFrameTrajectory] begin
    using Ristretto
    using Ristretto: NonCartesianAcquisitionInfo, parts, is_partitioned, _concatenate_parts
    using NamedDims

    (; n, nc, nt, traj_parts, acq, frame_acq) = spoke_count_series()
    ksp = acq.kspace_data

    # Maps are estimated from the time-averaged gridded frames.
    no_maps = NonCartesianAcquisitionInfo(acq; sensitivity_maps = nothing)
    est = estimate_sensitivities(no_maps)
    @test dimnames(est.sensitivity_maps) == (:x, :y, :coil)
    @test size(est.sensitivity_maps) == (n, n, nc)
    @test all(isfinite, unname(est.sensitivity_maps))

    # Prewhitening and coil compression act frame by frame, with one matrix for all frames;
    # compression computes it from the frames' spokes together.
    Ψ = ComplexF32[2 0.5im 0; -0.5im 1 0.2; 0 0.2 1.5]
    white = prewhiten(acq, Ψ)
    @test is_partitioned(white.kspace_data)
    @test dimnames(white.kspace_data) == dimnames(ksp)
    for t in 1:nt
        @test unname(parts(white.kspace_data)[t]) ≈ unname(prewhiten(frame_acq(acq, t), Ψ).kspace_data)
    end
    all_spokes = NonCartesianAcquisitionInfo(
        cat(unname.(parts(ksp))...; dims = 2); trajectory = cat(unname.(traj_parts)...; dims = 3), image_size = (n, n),
    )
    C = coil_compression_matrix(acq, 2)
    @test C ≈ coil_compression_matrix(all_spokes, 2)
    compressed = compress_coils(acq, 2)
    @test size(compressed.kspace_data, 3) == 2
    @test size(compressed.sensitivity_maps, 3) == 2
    for t in 1:nt
        @test unname(parts(compressed.kspace_data)[t]) ≈ unname(compress_coils(frame_acq(acq, t), C).kspace_data)
    end
    @test_throws "GeometricCompression compresses along a fully sampled Cartesian readout" compress_coils(acq, 2; method = GeometricCompression())

    # Gradient delays pool the spokes of every frame, as for one frame holding them all.
    for method in (RING(), OpposingSpokes(; tolerance = 20.0))
        d = estimate_gradient_delays(acq; method)
        d_all = estimate_gradient_delays(all_spokes; method)
        @test all(isapprox.(values(d), values(d_all); atol = 1.0e-6))
    end
    corrected = correct_gradient_delays(acq)
    @test is_partitioned(corrected.trajectory)
    @test unname(_concatenate_parts(corrected.trajectory)) ≈ unname(correct_gradient_delays(all_spokes).trajectory)
end

@testitem "Per-frame trajectory: frames with different spoke counts: coupled solves" tags = [:acquisition, :nfft, :reconstruction, :per_frame] setup = [PerFrameTrajectory] begin
    using Ristretto
    using Ristretto: NonCartesianAcquisitionInfo
    using NamedDims, LinearAlgebra

    (; n, nt, acq) = spoke_count_series()

    # A temporal regularizer keeps `:time` in the variable, so the partitioned operator is used whole.
    x_cs = reconstruct(acq, IterativeReconstruction(L1TemporalFourier(1.0f-3; time_dim = :time); maxit = 5); verbosity = Silent())
    @test size(x_cs) == (n, n, nt)
    @test all(isfinite, unname(x_cs))

    # A solve that couples the frames runs with FISTA, POGM and ChambollePock. The data are noise-free,
    # so λ is set against the image intensity, not a noise level. ChambollePock's
    # default steps come with density weights per frame; with steps of its own the data term is
    # one function of all the frames' blocks.
    fista = reconstruct(acq, coupled(FISTA(maxit = 300)); scaling = QuantileScaling(), verbosity = Silent())
    pogm = reconstruct(acq, coupled(POGM(maxit = 300)); scaling = QuantileScaling(), verbosity = Silent())
    @test norm(unname(pogm) - unname(fista)) / norm(unname(fista)) < 0.05
    cp = reconstruct(acq, coupled(ChambollePock(maxit = 300)); scaling = QuantileScaling(), verbosity = Silent())
    @test norm(unname(cp) - unname(fista)) / norm(unname(fista)) < 0.05
    cp_steps = reconstruct(acq, coupled(ChambollePock(maxit = 20, tau = 1.0f-3, sigma = 1.0f-3)); scaling = QuantileScaling(), verbosity = Silent())
    @test all(isfinite, unname(cp_steps))
end

@testitem "Per-frame trajectory: frames with different spoke counts: device runs" tags = [:acquisition, :nfft, :reconstruction, :gpu, :per_frame] setup = [PerFrameTrajectory, GpuEnvSetup, GpuHelpers] begin
    using Ristretto

    acq = spoke_count_series().acq

    # In device memory: one NFFT per frame on the device, the adjoint and coupled solves. Only
    # this case runs ChambollePock's per-frame density weights on a device.
    test_on_devices(a -> reconstruct(a; verbosity = Silent()), acq)
    for alg in (FISTA(maxit = 20), ChambollePock(maxit = 20))
        test_on_devices(a -> reconstruct(a, coupled(alg); verbosity = Silent()), acq; rtol = 1.0e-3)
    end
end
