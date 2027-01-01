@testmodule RawAcqHelpers begin
    # Loading MRIBase loads the extension that builds an AcquisitionInfo from raw data.
    using MRIBase: RawAcquisitionData, Profile, AcquisitionHeader, EncodingCounters, Limit

    export make_profile, make_traj_profile, make_raw

    function make_profile(
            data::Matrix{ComplexF32}; step1 = 0, step2 = 0, slice = 0, contrast = 0, phase = 0,
            repetition = 0, set = 0, average = 0, discard_pre = 0, discard_post = 0, center_sample = 0,
            position = (0, 0, 0), read_dir = (0, 0, 0), phase_dir = (0, 0, 0), slice_dir = (0, 0, 0),
        )
        ncoil = size(data, 2)
        head = AcquisitionHeader(;
            position = Float32.(position), read_dir = Float32.(read_dir),
            phase_dir = Float32.(phase_dir), slice_dir = Float32.(slice_dir),
            number_of_samples = UInt16(size(data, 1)),
            available_channels = UInt16(ncoil),
            active_channels = UInt16(ncoil),
            discard_pre = UInt16(discard_pre),
            discard_post = UInt16(discard_post),
            center_sample = UInt16(center_sample),
            idx = EncodingCounters(;
                kspace_encode_step_1 = UInt16(step1),
                kspace_encode_step_2 = UInt16(step2),
                slice = UInt16(slice),
                contrast = UInt16(contrast),
                phase = UInt16(phase),
                repetition = UInt16(repetition),
                set = UInt16(set),
                average = UInt16(average),
            ),
        )
        return Profile(head, zeros(Float32, 1, 1), data)
    end

    # A minimal non-Cartesian ("custom" trajectory) profile: MRIBase's own `trajectory(f)` needs
    # a nonzero `sample_time_us` (it divides by it) and `trajectory_dimensions` set from `traj`.
    function make_traj_profile(
            data::Matrix{ComplexF32}, traj::Matrix{Float32}; slice = 0, contrast = 0, phase = 0,
            repetition = 0, step2 = 0,
        )
        ncoil = size(data, 2)
        head = AcquisitionHeader(;
            number_of_samples = UInt16(size(data, 1)),
            available_channels = UInt16(ncoil),
            active_channels = UInt16(ncoil),
            trajectory_dimensions = UInt16(size(traj, 1)),
            sample_time_us = 5.0f0,
            idx = EncodingCounters(;
                slice = UInt16(slice), contrast = UInt16(contrast), phase = UInt16(phase),
                repetition = UInt16(repetition), kspace_encode_step_2 = UInt16(step2),
            ),
        )
        return Profile(head, traj, data)
    end

    function make_raw(profiles; encoded_size, lim1, lim2 = Limit(0, 0, 0), trajectory = "cartesian", params...)
        p = Dict{String, Any}(
            "encodedSize" => collect(encoded_size),
            "trajectory" => trajectory,
            "enc_lim_kspace_encoding_step_1" => lim1,
            "enc_lim_kspace_encoding_step_2" => lim2,
        )
        for (k, v) in params
            p[string(k)] = v
        end
        return RawAcquisitionData(p, profiles)
    end
end

@testitem "AcquisitionInfo(::MRIBase.RawAcquisitionData) needs only MRIBase" tags = [:extension, :acquisition] begin
    # A fresh process, so that no other test item has loaded MRIFiles already.
    code = """
    using Ristretto, MRIBase
    using MRIBase: RawAcquisitionData, Profile, AcquisitionHeader, EncodingCounters, Limit
    Base.get_extension(Ristretto, :RistrettoMRIBaseExt) === nothing && error("RistrettoMRIBaseExt not loaded")
    Base.get_extension(Ristretto, :RistrettoMRIFilesExt) === nothing || error("RistrettoMRIFilesExt loaded")
    profiles = [
        Profile(
            AcquisitionHeader(;
                number_of_samples = UInt16(4), available_channels = UInt16(1), active_channels = UInt16(1),
                idx = EncodingCounters(; kspace_encode_step_1 = UInt16(s)),
            ),
            zeros(Float32, 1, 1), ones(ComplexF32, 4, 1),
        ) for s in 0:3
    ]
    params = Dict{String, Any}(
        "encodedSize" => [4, 4, 1], "trajectory" => "cartesian",
        "enc_lim_kspace_encoding_step_1" => Limit(0, 3, 2), "enc_lim_kspace_encoding_step_2" => Limit(0, 0, 0),
    )
    acq = AcquisitionInfo(RawAcquisitionData(params, profiles))
    print(acq.image_size)
    """
    cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $code`
    @test readchomp(cmd) == "(4, 4)"
end

@testitem "AcquisitionInfo(::MRIBase.RawAcquisitionData) — Cartesian" tags = [:extension, :acquisition] setup = [RawAcqHelpers] begin
    using Ristretto
    using MRIBase: MRIBase, Profile, Limit
    using Ristretto: CartesianAcquisitionInfo
    using NamedDims: dimnames, unname

    @testset "asymmetric readout + partial-Fourier ky + multi-slice (:z)" begin
        # encodedSize = (10, 8); readout: 8 acquired samples, center_sample=3 (0-based) is off
        # from the geometric center (5), so placing them must shift by `10÷2 - 3 = 2` — this is
        # exactly the FFT-shift bug the constructor exists to avoid (see its docstring).
        # ky: only steps 0:5 of 0:7 are present (partial Fourier), and encoding_limits.center=2
        # is likewise off from the geometric center (4).
        ncoil = 2
        profiles = Profile[]
        for slice in (0, 1), step1 in 0:5
            data = ComplexF32[1000 * slice + 10 * step1 + i + 100im * c for i in 1:8, c in 1:ncoil]
            push!(profiles, make_profile(data; step1, slice, center_sample = 3))
        end
        raw = make_raw(profiles; encoded_size = (10, 8, 1), lim1 = Limit(0, 7, 2))

        info = AcquisitionInfo(raw)
        @test info isa CartesianAcquisitionInfo
        @test info.is3D == false
        @test info.image_size == (10, 8)
        @test dimnames(info.kspace_data) == (:kx, :ky, :coil, :z)
        @test size(info.kspace_data) == (8, 6, ncoil, 2)
        @test info.subsampling == (3:10, 3:8)

        ksp = unname(info.kspace_data)
        @test ksp[:, 1, :, 1] == ComplexF32[i + 100im * c for i in 1:8, c in 1:ncoil] # slice=0, step1=0
        @test ksp[:, 6, :, 2] == ComplexF32[1000 + 50 + i + 100im * c for i in 1:8, c in 1:ncoil] # slice=1, step1=5
    end

    @testset "fully sampled -> Colon()/nothing subsampling, single slice" begin
        profiles = Profile[
            make_profile(ComplexF32[i + c * 1im for i in 1:4, c in 1:1]; step1, center_sample = 2)
                for step1 in 0:3
        ]
        raw = make_raw(profiles; encoded_size = (4, 4, 1), lim1 = Limit(0, 3, 2))

        info = AcquisitionInfo(raw)
        @test dimnames(info.kspace_data) == (:kx, :ky, :coil)
        @test size(info.kspace_data) == (4, 4, 1)
        @test isnothing(info.subsampling)
        @test info.image_size == (4, 4)
    end

    @testset "an unrecorded center_sample falls back to a symmetric readout" begin
        # `center_sample = 0` is what several exporters write when they record no echo position
        # (mridata.org's GE files among them). Taken literally it places the readout outside the
        # encoded matrix; the constructor then assumes the echo sits mid-readout instead.
        profiles = Profile[
            make_profile(ComplexF32[i + 0im for i in 1:4, c in 1:1]; step1, center_sample = 0)
                for step1 in 0:3
        ]
        raw = make_raw(profiles; encoded_size = (4, 4, 1), lim1 = Limit(0, 3, 2))

        info = @test_logs (:warn, r"records no echo position") AcquisitionInfo(raw)
        @test size(info.kspace_data) == (4, 4, 1)
        @test isnothing(info.subsampling)

        # The symmetric readout is the one left after the discarded samples.
        trimmed = Profile[
            make_profile(ComplexF32[i + 0im for i in 1:6, c in 1:1]; step1, center_sample = 0, discard_pre = 2)
                for step1 in 0:3
        ]
        raw_trimmed = make_raw(trimmed; encoded_size = (4, 4, 1), lim1 = Limit(0, 3, 2))
        info_trimmed = @test_logs (:warn, r"records no echo position") AcquisitionInfo(raw_trimmed)
        @test isnothing(info_trimmed.subsampling)
        @test unname(info_trimmed.kspace_data)[:, 1, 1] == ComplexF32.(3:6)

        # A `center_sample = 0` that *is* consistent with the encoded matrix is left alone: here
        # the four acquired samples sit at the start of an 8-sample readout axis.
        edge = Profile[
            make_profile(ComplexF32[i + 0im for i in 1:4, c in 1:1]; step1, center_sample = 0)
                for step1 in 0:3
        ]
        raw_edge = make_raw(edge; encoded_size = (8, 4, 1), lim1 = Limit(0, 3, 2))
        info_edge = AcquisitionInfo(raw_edge)
        @test info_edge.subsampling[1] == 5:8
    end

    @testset "3D keeps the default centered image" begin
        profiles = Profile[
            make_profile(ComplexF32[i + c * 1im for i in 1:4, c in 1:1]; step1, step2, center_sample = 2)
                for step1 in 0:3, step2 in 0:2
        ]
        raw = make_raw(
            vec(profiles); encoded_size = (4, 4, 3), lim1 = Limit(0, 3, 2), lim2 = Limit(0, 2, 1)
        )
    end

    @testset "irregular undersampled ky -> boolean mask" begin
        profiles = Profile[
            make_profile(ComplexF32[i + c * 1im for i in 1:4, c in 1:1]; step1, center_sample = 2)
                for step1 in (0, 2, 4, 6)
        ]
        raw = make_raw(profiles; encoded_size = (4, 8, 1), lim1 = Limit(0, 7, 4))

        info = AcquisitionInfo(raw)
        @test size(info.kspace_data) == (4, 4, 1)
        @test info.subsampling[1] == Colon()
        @test info.subsampling[2] == Bool[1, 0, 1, 0, 1, 0, 1, 0]
    end

    @testset "cardiac phase becomes the :time batch dimension" begin
        profiles = Profile[
            make_profile(ComplexF32[i + c * 1im for i in 1:4, c in 1:1]; step1, phase, center_sample = 2)
                for step1 in 0:3, phase in 0:2
        ]
        raw = make_raw(vec(profiles); encoded_size = (4, 4, 1), lim1 = Limit(0, 3, 2))

        info = AcquisitionInfo(raw)
        @test dimnames(info.kspace_data) == (:kx, :ky, :coil, :time)
        @test size(info.kspace_data) == (4, 4, 1, 3)
    end

    @testset "3D acquisition (kspace_encode_step_2 varies)" begin
        profiles = Profile[
            make_profile(ComplexF32[i + c * 1im for i in 1:4, c in 1:1]; step1, step2, center_sample = 2)
                for step1 in 0:3, step2 in 0:2
        ]
        raw = make_raw(
            vec(profiles); encoded_size = (4, 4, 3), lim1 = Limit(0, 3, 2), lim2 = Limit(0, 2, 1)
        )

        info = AcquisitionInfo(raw)
        @test info.is3D == true
        @test dimnames(info.kspace_data) == (:kx, :ky, :kz, :coil)
        @test size(info.kspace_data) == (4, 4, 3, 1)
        @test info.image_size == (4, 4, 3)
    end

    @testset "multi-slab 3D (is3D and slice both vary) is rejected, not silently dropped" begin
        profiles = Profile[
            make_profile(ComplexF32[i + c * 1im for i in 1:4, c in 1:1]; step1, step2, slice, center_sample = 2)
                for step1 in 0:3, step2 in 0:2, slice in 0:1
        ]
        raw = make_raw(
            vec(profiles); encoded_size = (4, 4, 3), lim1 = Limit(0, 3, 2), lim2 = Limit(0, 2, 1)
        )
        @test_throws ArgumentError AcquisitionInfo(raw)
    end

    @testset "partitions without encoding limits are rejected" begin
        # One kz for each ky: as a 2D acquisition, no two profiles would share a line.
        profiles = Profile[
            make_profile(ones(ComplexF32, 4, 1); step1, step2 = step1 % 2, center_sample = 2) for step1 in 0:3
        ]
        raw = make_raw(profiles; encoded_size = (4, 4, 2), lim1 = Limit(0, 3, 2))
        @test_throws "encoding limits in the header do not span more than one step" AcquisitionInfo(raw)
        delete!(raw.params, "enc_lim_kspace_encoding_step_2")
        @test_throws ArgumentError AcquisitionInfo(raw)
        raw.params["enc_lim_kspace_encoding_step_2"] = Limit(0, 1, 1)
        @test AcquisitionInfo(raw).image_size == (4, 4, 2)
    end

    @testset "two image profiles on one k-space line are rejected, naming both" begin
        # A calibration line that is also an imaging line is image k-space: a second profile on
        # ky step 1 would silently replace the first.
        profiles = Profile[
            make_profile(ComplexF32[i + c * 1im for i in 1:4, c in 1:1]; step1, phase, center_sample = 2)
                for step1 in 0:3, phase in 0:1
        ]
        both = make_profile(ComplexF32[100 + i for i in 1:4, c in 1:1]; step1 = 1, phase = 1, center_sample = 2)
        MRIBase.flag_set!(both, "ACQ_IS_PARALLEL_CALIBRATION")
        MRIBase.flag_set!(both, "ACQ_IS_PARALLEL_CALIBRATION_AND_IMAGING")
        raw = make_raw([vec(profiles); both]; encoded_size = (4, 4, 1), lim1 = Limit(0, 3, 2))
        @test_throws "profiles 6 and 9 are both on the k-space line kspace_encode_step_1 = 1, kspace_encode_step_2 = 0, phase = 1" AcquisitionInfo(raw)
        @test_throws "profile 6: no flags; profile 9: flags ACQ_IS_PARALLEL_CALIBRATION_AND_IMAGING" AcquisitionInfo(raw)

        # Some exporters flag every imaging profile as a surface-coil correction scan; those stay.
        surface = deepcopy(vec(profiles))
        foreach(p -> MRIBase.flag_set!(p, "ACQ_IS_SURFACECOILCORRECTIONSCAN_DATA"), surface)
        @test size(AcquisitionInfo(make_raw(surface; encoded_size = (4, 4, 1), lim1 = Limit(0, 3, 2))).kspace_data) == (4, 4, 1, 2)
    end
end

@testitem "AcquisitionInfo(::MRIBase.RawAcquisitionData) — lines differing between batches" tags = [:extension, :acquisition, :sensitivity_maps, :reconstruction] setup = [RawAcqHelpers, SyntheticCoils] begin
    using Ristretto
    using Ristretto: is_partitioned, parts, get_subsampling_operator
    using MRIBase: MRIBase, Limit
    using LinearAlgebra: norm
    using NamedDims: dimnames, unname

    # A bright square in an image, through smooth coils, and its k-space without the first two
    # readout samples: `(kx, ky, coil)` in 2D, `(kx, ky, kz, coil)` in 3D.
    nx, ny, nz, ncoil = 32, 32, 24, 4
    square = zeros(ComplexF32, nx, ny)
    square[10:24, 8:22] .= 1
    maps = synthetic_sensitivities(ComplexF32, nx, ny, ncoil)
    image2 = NamedDimsArray{(:x, :y)}(square)
    template2 = AcquisitionInfo(nothing; is3D = false, image_size = (nx, ny), sensitivity_maps = NamedDimsArray{(:x, :y, :coil)}(maps))
    ksp2 = unname(simulate_acquisition(image2, template2; inverse_crime_check = false).kspace_data)[3:end, :, :]
    limit(n) = Limit(0, n - 1, n ÷ 2)
    profile(line; counters...) = make_profile(ComplexF32.(line); center_sample = nx ÷ 2 - 2, counters...)
    raw2(profiles) = make_raw(profiles; encoded_size = (nx, ny, 1), lim1 = limit(ny))

    # The k-space on the full grid, zeros where nothing was acquired.
    function full_grid(acq)
        ksp = acq.kspace_data
        measured = is_partitioned(ksp) ? Ristretto.to_array_partition(ksp) : ksp
        return unname(get_subsampling_operator(acq)' * measured)
    end

    # Every frame has a different quarter of the lines, no frame a calibration region.
    quarter(t) = [k for k in 0:(ny - 1) if k % 4 == t]
    same_count = AcquisitionInfo(raw2([profile(ksp2[:, k + 1, :]; step1 = k, phase = t) for t in 0:3 for k in quarter(t)]))
    @test dimnames(same_count.kspace_data) == (:kx, :ky, :coil, :time)
    @test size(same_count.kspace_data) == (nx - 2, ny ÷ 4, ncoil, 4)
    @test [findall(last(s)) .- 1 for s in same_count.subsampling] == quarter.(0:3)
    @test all(s -> first(s) == 3:nx, same_count.subsampling)
    @test all(unname(same_count.kspace_data)[:, :, :, t + 1] == ksp2[:, quarter(t) .+ 1, :] for t in 0:3)

    # The frames share the maps, which only all frames together determine.
    with_maps = estimate_sensitivities(same_count)
    full = AcquisitionInfo(raw2([profile(ksp2[:, k + 1, :]; step1 = k) for k in 0:(ny - 1)]))
    @test with_maps.sensitivity_maps ≈ estimate_sensitivities(full).sensitivity_maps
    relative_error(x) = norm(abs.(unname(x)) .- abs.(square)) / norm(repeat(square, 1, 1, size(x, 3)))
    @test relative_error(reconstruct(with_maps)) > 0.5
    @test relative_error(reconstruct(with_maps, IterativeReconstruction(TemporalTotalVariation(1.0f-2); maxit = 100))) < 0.15

    # Frames with different numbers of lines are held one array per frame.
    lines(t) = [k for k in 0:(ny - 1) if k in 12:20 || k % (t + 2) == 0]
    ragged = AcquisitionInfo(raw2([profile(ksp2[:, k + 1, :]; step1 = k, phase = t) for t in 0:2 for k in lines(t)]))
    @test is_partitioned(ragged.kspace_data)
    @test [size(p, 2) for p in parts(ragged.kspace_data)] == length.(lines.(0:2))
    @test all(unname(parts(ragged.kspace_data)[t + 1]) == ksp2[:, lines(t) .+ 1, :] for t in 0:2)
    @test size(estimate_sensitivities(ragged).sensitivity_maps) == (nx, ny, ncoil)

    # Lines that depend on the slice and the frame; maps stay separate for every slice.
    pattern(z, t) = [k for k in 0:(ny - 1) if (k + z) % 4 == t]
    slices = AcquisitionInfo(raw2([profile((z + 1) .* ksp2[:, k + 1, :]; step1 = k, slice = z, phase = t) for t in 0:3 for z in 0:1 for k in pattern(z, t)]))
    @test dimnames(slices.kspace_data) == (:kx, :ky, :coil, :z, :time)
    @test size(slices.subsampling) == (2, 4)
    @test all(
        full_grid(slices)[3:end, pattern(z, t) .+ 1, :, z + 1, t + 1] ≈ (z + 1) .* ksp2[:, pattern(z, t) .+ 1, :] for z in 0:1, t in 0:3
    )
    slice_maps = estimate_sensitivities(slices).sensitivity_maps
    @test dimnames(slice_maps) == (:x, :y, :coil, :z)
    @test all(unname(slice_maps)[:, :, :, z] ≈ unname(with_maps.sensitivity_maps) for z in 1:2)

    # Slices whose frames have different numbers of lines, on lines that differ between the slices too.
    shifted(z, t) = sort(mod.(lines(t) .+ 2z, ny))
    ragged_slices = AcquisitionInfo(raw2([profile((z + 1) .* ksp2[:, k + 1, :]; step1 = k, slice = z, phase = t) for t in 0:2 for z in 0:1 for k in shifted(z, t)]))
    @test is_partitioned(ragged_slices.kspace_data)
    @test all(
        full_grid(ragged_slices)[3:end, shifted(z, t) .+ 1, :, z + 1, t + 1] ≈ (z + 1) .* ksp2[:, shifted(z, t) .+ 1, :] for z in 0:1, t in 0:2
    )
    @test count(!iszero, full_grid(ragged_slices)[nx ÷ 2, :, 1, :, :]) <= 2 * sum(length, lines.(0:2))
    ragged_slices = estimate_sensitivities(ragged_slices)
    @test dimnames(ragged_slices.sensitivity_maps) == (:x, :y, :coil, :z)
    for method in (IterativeReconstruction(L2Image(1.0f-2); maxit = 60), IterativeReconstruction(TemporalTotalVariation(1.0f-2); maxit = 100))
        x = unname(reconstruct(ragged_slices, method))
        @test all(relative_error(x[:, :, z, :] ./ z) < 0.2 for z in 1:2)
    end

    # Calibration profiles are matched to the slices of partitioned k-space too.
    calibration = [profile(ksp2[:, k + 1, :]; step1 = k, slice = z) for z in 0:1 for k in 4:27]
    foreach(p -> MRIBase.flag_set!(p, "ACQ_IS_PARALLEL_CALIBRATION"), calibration)
    imaging = [profile(ksp2[:, k + 1, :]; step1 = k, slice = z, phase = t) for t in 0:2 for z in 0:1 for k in shifted(z, t)]
    calibrated = estimate_sensitivities(AcquisitionInfo(raw2([calibration; imaging])); calibration = :extra_profiles)
    @test dimnames(calibrated.sensitivity_maps) == (:x, :y, :coil, :z)

    # The number of lines may vary along the last batch axis only.
    uneven = [profile(ksp2[:, k + 1, :]; step1 = k, slice = z, phase = t) for t in 0:1 for z in 0:1 for k in lines(z)]
    @test_throws "only the last batch axis, :time, may hold a different number per frame" AcquisitionInfo(raw2(uneven))

    # A 3D acquisition that skips the corners of the ky-kz plane.
    ksp3 = randn(ComplexF32, nx - 2, ny, nz, ncoil)
    ellipse = [((ky - ny ÷ 2) / (ny ÷ 2))^2 + ((kz - nz ÷ 2) / (nz ÷ 2))^2 <= 1 for ky in 0:(ny - 1), kz in 0:(nz - 1)]
    raw3(frames) = make_raw(
        [profile(ksp3[:, I, :]; step1 = I[1] - 1, step2 = I[2] - 1, phase = t) for t in frames for I in findall(ellipse)];
        encoded_size = (nx, ny, nz), lim1 = limit(ny), lim2 = limit(nz),
    )
    corners = AcquisitionInfo(raw3(0:0))
    @test dimnames(corners.kspace_data) == (:kx, :kyz, :coil)
    @test corners.subsampling == (3:nx, ellipse)
    @test unname(corners.kspace_data) == ksp3[:, ellipse, :]
    @test size(estimate_sensitivities(corners).sensitivity_maps) == (nx, ny, nz, ncoil)
    # Frames with the same lines share one pattern.
    frames = AcquisitionInfo(raw3(0:1))
    @test dimnames(frames.kspace_data) == (:kx, :kyz, :coil, :time)
    @test frames.subsampling == (3:nx, ellipse)
end

@testitem "AcquisitionInfo(::MRIBase.RawAcquisitionData) — extra profiles" tags = [:extension, :acquisition] setup = [RawAcqHelpers] begin
    using MRIBase
    using MRIBase: Profile, Limit

    flagged(p, flags...) = (foreach(f -> MRIBase.flag_set!(p, f), flags); p)
    # Four imaging lines of 8 samples, 2 coils, two slices; the encoding center is line 2.
    imaging = Profile[
        make_profile(ComplexF32[i + 10c + 100s for i in 1:8, c in 1:2]; step1, slice = s, center_sample = 4)
            for step1 in 0:3, s in 0:1
    ]
    noise = [flagged(make_profile(fill(ComplexF32(n), 16, 2)), "ACQ_IS_NOISE_MEASUREMENT") for n in 1:3]
    # A calibration block of 4-sample readouts, with 1 sample discarded at either end of 6.
    calibration = [
        flagged(
            make_profile(ComplexF32[1000 + i for i in 1:6, c in 1:2]; step1, slice = s, center_sample = 3, discard_pre = 1, discard_post = 1),
            "ACQ_IS_PARALLEL_CALIBRATION",
        ) for step1 in 1:2, s in 0:1
    ]
    phasecorr = flagged(make_profile(ones(ComplexF32, 8, 2); step1 = 2, center_sample = 4), "ACQ_IS_PHASECORR_DATA")
    navigator = flagged(make_profile(ones(ComplexF32, 8, 2); center_sample = 4), "ACQ_IS_NAVIGATION_DATA")
    # Calibration profiles of another readout length form a group of their own.
    long_calibration = flagged(make_profile(ones(ComplexF32, 12, 2); step1 = 2, center_sample = 6), "ACQ_IS_PARALLEL_CALIBRATION")
    raw = make_raw(
        [noise; vec(imaging)[1:4]; vec(calibration); phasecorr; vec(imaging)[5:8]; navigator; long_calibration];
        encoded_size = (8, 4, 1), lim1 = Limit(0, 3, 2),
    )
    acq = AcquisitionInfo(raw)

    @test size(acq.kspace_data) == (8, 4, 2, 2)
    groups = extra_profiles(acq)
    @test [g.kind for g in groups] == [:noise, :calibration, :phase_correction, :navigator, :calibration]
    @test extra_profiles(acq, :noise) == groups[1:1]
    @test extra_profiles(acq, :dummy_scan) == ProfileGroup[]

    n = only(extra_profiles(acq, :noise))
    @test size(n.samples) == (16, 2, 3)
    @test n.samples[1, 1, :] == ComplexF32[1, 2, 3]
    # A center sample of 0 records no center.
    @test isnothing(n.center_sample)

    c = groups[2]
    @test size(c.samples) == (4, 2, 4)
    @test c.samples[:, 1, 1] == ComplexF32[1002, 1003, 1004, 1005]
    @test c.center_sample == 2
    # Encode steps are offsets from the encoding center.
    @test c.counters.ky == [-1, 0, -1, 0]
    @test c.counters.slice == [0, 0, 1, 1]
    @test all(f -> f & MRIBase.ACQ_IS_PARALLEL_CALIBRATION != 0, c.flags)
    @test size(groups[5].samples) == (12, 2, 1)
    @test groups[3].counters.ky == [0]

    # Copies share the groups; task acquisitions and an explicit keyword replace them.
    @test extra_profiles(AcquisitionInfo(acq; image_size = (8, 4))) === groups
    @test isempty(extra_profiles(AcquisitionInfo(acq; extra_profiles = ProfileGroup[])))
    @test occursin("extra_profiles=[noise: 16×2×3", sprint(show, acq))

    # A separate calibration scan numbers its lines in its own grid: offsets from its middle line.
    separate = [
        flagged(make_profile(ones(ComplexF32, 4, 2); step1, center_sample = 2), "ACQ_IS_PARALLEL_CALIBRATION")
            for step1 in 0:1
    ]
    raw_separate = make_raw(
        [vec(imaging)[1:4]; separate]; encoded_size = (8, 4, 1), lim1 = Limit(0, 3, 2), calibrationMode = "separate"
    )
    @test only(extra_profiles(AcquisitionInfo(raw_separate), :calibration)).counters.ky == [-1, 0]

    # A calibration line that is also an imaging line is in both the k-space and the calibration
    # group; a phase-correction profile flagged so is phase correction only.
    shared = deepcopy(vec(imaging)[1:4])
    flagged(shared[3], "ACQ_IS_PARALLEL_CALIBRATION_AND_IMAGING")
    pc_shared = flagged(
        make_profile(ones(ComplexF32, 8, 2); step1 = 1, center_sample = 4),
        "ACQ_IS_PHASECORR_DATA", "ACQ_IS_PARALLEL_CALIBRATION_AND_IMAGING",
    )
    acq_shared = AcquisitionInfo(make_raw([shared; pc_shared]; encoded_size = (8, 4, 1), lim1 = Limit(0, 3, 2)))
    @test size(acq_shared.kspace_data) == (8, 4, 2)
    @test acq_shared.kspace_data[:, 3, :] == shared[3].data
    cs = only(extra_profiles(acq_shared, :calibration))
    @test cs.counters.ky == [0]
    @test cs.samples[:, :, 1] == shared[3].data
    @test only(extra_profiles(acq_shared, :phase_correction)).counters.ky == [-1]

    # A group whose coil count is not the k-space's is refused.
    @test_throws "extra profile group 1 (noise) has 3 coils, the k-space 2" AcquisitionInfo(
        acq; extra_profiles = [ProfileGroup(:noise, zeros(ComplexF32, 4, 3, 1))]
    )
end
@testitem "AcquisitionInfo(::MRIBase.RawAcquisitionData) — header" tags = [:extension, :acquisition] setup = [RawAcqHelpers] begin
    using Test
    using Ristretto
    using Ristretto: header
    using MRIBase: Profile, Limit

    # Two slices of a coronal-ish acquisition: read along -x, phase along z, slices along y (LPS),
    # 6 mm apart; `position` is the center of each slice.
    read_dir, phase_dir, slice_dir = (-1, 0, 0), (0, 0, 1), (0, 1, 0)
    profiles = Profile[
        make_profile(
            ones(ComplexF32, 8, 1); step1, slice, center_sample = 4,
            position = (10, 20 + 6 * slice, 30), read_dir, phase_dir, slice_dir,
        )
            for slice in (0, 1) for step1 in 0:7
    ]
    raw = make_raw(
        profiles; encoded_size = (8, 8, 1), lim1 = Limit(0, 7, 4),
        encodedFOV = [160.0, 80.0, 3.0], TE = [4.5], TR = 300.0, flipAngle_deg = 15.0,
        H1resonanceFrequency_Hz = 127_731_000,
    )
    h = header(AcquisitionInfo(raw))
    @test h.fov == (160.0, 80.0)
    @test h.spacing == (20.0, 10.0, 6.0)   # the third entry is the slice spacing
    @test h.slice_thickness == 3.0
    @test h.TE == 4.5 && h.TR == 300.0 && h.flip_angle == 15.0
    @test h.field_strength ≈ 3.0 atol = 1.0e-3
    @test h.orientation == [-1.0 0 0; 0 0 1; 0 1 0]
    # The center voxel (index n ÷ 2 + 1 = 5) of the first slice is at its `position`.
    @test collect(h.offset) + h.orientation * ([4, 4, 0] .* [20.0, 10.0, 0]) ≈ [10, 20, 30]

    # Slices stored against `slice_dir` reverse it, so that the spacing stays positive.
    reversed = Profile[
        make_profile(
            ones(ComplexF32, 8, 1); step1, slice, center_sample = 4,
            position = (10, 20 - 6 * slice, 30), read_dir, phase_dir, slice_dir,
        )
            for slice in (0, 1) for step1 in 0:7
    ]
    hr = header(AcquisitionInfo(make_raw(reversed; encoded_size = (8, 8, 1), lim1 = Limit(0, 7, 4), encodedFOV = [160.0, 80.0, 3.0])))
    @test hr.spacing == (20.0, 10.0, 6.0)
    @test hr.orientation[:, 3] == [0, -1, 0]
    @test collect(hr.offset) + hr.orientation * ([4, 4, 1] .* [20.0, 10.0, 6.0]) ≈ [10, 14, 30]

    # Without direction cosines the geometry is left unset.
    raw0 = make_raw(
        [make_profile(ones(ComplexF32, 4, 1); step1, center_sample = 2) for step1 in 0:3];
        encoded_size = (4, 4, 1), lim1 = Limit(0, 3, 2),
    )
    h0 = header(AcquisitionInfo(raw0))
    @test isnothing(h0.orientation) && isnothing(h0.offset) && isnothing(h0.fov)
end

@testitem "AcquisitionInfo(::MRIBase.RawAcquisitionData) — object stays centered in the FOV" tags = [:extension, :acquisition, :reconstruction] setup = [RawAcqHelpers] begin
    using Ristretto
    using MRIBase: Profile, Limit
    using NamedDims: unname
    using FFTW: fft, fftshift, ifftshift

    # A scanner images an object centered in the FOV and stores k-space with DC at the center,
    # which is Ristretto's default convention: the reconstruction must put the object where it was,
    # not rolled by half the FOV along every spatial axis (the whole object in the four corners).
    n = 16
    img = zeros(ComplexF32, n, n)
    img[6:9, 7:10] .= 1              # an off-center blob, so a half-FOV roll is unambiguous
    img[7, 8] = 3
    # The scanner's DFT runs over CENTERED coordinates on both sides: k and x both range over
    # -n÷2 : n÷2-1. That is `fftshift ∘ fft ∘ ifftshift`, not a bare `fft` — a bare `fft` would
    # treat array index 1 as the spatial origin.
    ksp_true = fftshift(fft(ifftshift(img)))    # DC at index n ÷ 2 + 1 = 9, as ISMRMRD stores it

    profiles = Profile[
        make_profile(ComplexF32.(reshape(ksp_true[:, j], n, 1)); step1 = j - 1, center_sample = n ÷ 2)
            for j in 1:n
    ]
    raw = make_raw(profiles; encoded_size = (n, n, 1), lim1 = Limit(0, n - 1, n ÷ 2))

    info = AcquisitionInfo(raw)

    rec = abs.(unname(reconstruct(info; verbosity = Silent()))[:, :, 1])
    @test Tuple(argmax(rec)) == (7, 8)                       # not (15, 16), the half-FOV-rolled peak
    @test rec ≈ (rec[7, 8] / 3) .* abs.(img)                 # whole image, not just the peak
end

@testitem "AcquisitionInfo(::MRIBase.RawAcquisitionData) — non-Cartesian dispatch" tags = [:extension, :acquisition, :nfft] setup = [RawAcqHelpers] begin
    using Ristretto
    using MRIBase: Profile, Limit
    using Ristretto: NonCartesianAcquisitionInfo
    using NamedDims: dimnames, unname

    nsamp, ncoil = 5, 1
    profiles = Profile[]
    for k in 0:3
        traj = Float32.(hcat(range(-0.4f0, 0.4f0; length = nsamp), fill(Float32(k) / 10 - 0.2f0, nsamp))')
        data = ComplexF32.(reshape(1:nsamp, nsamp, 1) .+ 0im)
        push!(profiles, make_traj_profile(data, traj))
    end
    raw = make_raw(profiles; encoded_size = (8, 8, 1), lim1 = Limit(0, 0, 0), trajectory = "custom")

    info = AcquisitionInfo(raw)
    @test info isa NonCartesianAcquisitionInfo
    @test info.is3D == false
    @test info.image_size == (8, 8)
    @test dimnames(info.trajectory) == (:coord, :sample, :readout)
    @test size(info.trajectory) == (2, nsamp, length(profiles))
    @test dimnames(info.kspace_data) == (:sample, :readout, :coil)
    @test size(info.kspace_data) == (nsamp, length(profiles), ncoil)
    @test isnothing(info.dcf)
    # Every profile's samples land under its own readout index, in acquisition order.
    for (i, p) in enumerate(profiles)
        @test unname(info.kspace_data)[:, i, :] == p.data
        @test unname(info.trajectory)[:, :, i] == p.traj
    end
end

@testitem "AcquisitionInfo(::MRIBase.RawAcquisitionData) — stack of stars" tags = [:extension, :acquisition, :nfft] setup = [RawAcqHelpers] begin
    using Ristretto
    using MRIBase: Profile, Limit
    using NamedDims: unname

    nsamp, nspoke, nz = 8, 3, 4
    # `rows` leaves kz out (2) or adds density compensation weights (4).
    function stack_of_stars(rows; encoded_size = (8, 8, nz), lim2 = Limit(0, 0, 0))
        profiles = Profile[]
        for z in 0:(nz - 1), k in 0:(nspoke - 1)
            r = ((0:(nsamp - 1)) .- nsamp ÷ 2) ./ nsamp
            angle = π * k / nspoke
            traj = Float32.([r .* cos(angle) r .* sin(angle) fill((z - nz ÷ 2) / nz, nsamp) abs.(r)]')
            push!(profiles, make_traj_profile(fill(ComplexF32(z * nspoke + k), nsamp, 1), traj[1:rows, :]; step2 = z))
        end
        return make_raw(profiles; encoded_size, lim1 = Limit(0, nspoke - 1, 0), lim2, trajectory = "radial")
    end
    without_limits(raw) = (delete!(raw.params, "enc_lim_kspace_encoding_step_2"); raw)

    reference = AcquisitionInfo(stack_of_stars(3; lim2 = Limit(0, nz - 1, nz ÷ 2)))
    @test reference.is3D
    @test reference.image_size == (8, 8, nz)
    @test isnothing(reference.dcf)

    # The third row is kz also when the header has no limits for the partitions, or constant ones.
    for raw in (stack_of_stars(3), without_limits(stack_of_stars(3)))
        info = AcquisitionInfo(raw)
        @test info.is3D
        @test info.image_size == reference.image_size
        @test isnothing(info.dcf)
        @test unname(info.trajectory) == unname(reference.trajectory)
        @test unname(info.kspace_data) == unname(reference.kspace_data)
    end

    info = AcquisitionInfo(without_limits(stack_of_stars(4)))
    @test unname(info.trajectory) == unname(reference.trajectory)
    @test unname(info.dcf)[:, 1] == Float32.(abs.((0:(nsamp - 1)) .- nsamp ÷ 2) ./ nsamp)

    @test_throws "fewer than the 3 encoding dimensions" AcquisitionInfo(without_limits(stack_of_stars(2)))
    @test_throws "encodedSize has a single partition" AcquisitionInfo(stack_of_stars(3; encoded_size = (8, 8, 1)))
end

@testitem "AcquisitionInfo(::MRIBase.RawAcquisitionData) — non-Cartesian density compensation and batches" tags = [:extension, :acquisition, :nfft, :density_compensation] setup = [RawAcqHelpers] begin
    using Ristretto
    using MRIBase: Profile, Limit
    using Ristretto: NonCartesianAcquisitionInfo, is_partitioned, parts
    using NamedDims: dimnames, unname

    nsamp, ncoil, ninterleaf, nframe = 5, 2, 3, 4

    # A profile whose trajectory carries a third row on a 2D acquisition: that row is the vendor's
    # density compensation weighting, not a kz coordinate.
    function spiral_profiles(; frame_counter)
        profiles = Profile[]
        for frame in 0:(nframe - 1), k in 0:(ninterleaf - 1)
            angle = 2π * k / ninterleaf
            r = range(0.0f0, 0.45f0; length = nsamp)
            traj = Float32.(vcat((r .* cos(angle))', (r .* sin(angle))', collect(r)'))
            data = ComplexF32.(fill(frame * ninterleaf + k + 1, nsamp, ncoil))
            # `repetition` counts profiles, as several real exporters do; `phase` counts frames.
            counters = frame_counter == :phase ?
                (; phase = frame, repetition = frame * ninterleaf + k) :
                (; repetition = frame * ninterleaf + k)
            push!(profiles, make_traj_profile(data, traj; counters...))
        end
        return profiles
    end

    @testset "the extra trajectory row becomes the dcf" begin
        raw = make_raw(
            spiral_profiles(; frame_counter = :none); encoded_size = (8, 8, 1),
            lim1 = Limit(0, ninterleaf - 1, 0), trajectory = "spiral",
        )
        info = AcquisitionInfo(raw)
        @test info isa NonCartesianAcquisitionInfo
        @test size(info.trajectory) == (2, nsamp, ninterleaf * nframe)
        @test dimnames(info.dcf) == (:sample, :readout)
        @test size(info.dcf) == (nsamp, ninterleaf * nframe)
        @test unname(info.dcf)[:, 1] == Float32.(range(0.0f0, 0.45f0; length = nsamp))
        # A counter that takes a different value in every profile is a profile counter, not a
        # batch dimension: all the profiles stay on one `:readout` axis.
        @test dimnames(info.kspace_data) == (:sample, :readout, :coil)
    end

    @testset "a counter that separates frames becomes a batch dimension" begin
        raw = make_raw(
            spiral_profiles(; frame_counter = :phase); encoded_size = (8, 8, 1),
            lim1 = Limit(0, ninterleaf - 1, 0), trajectory = "spiral",
        )
        info = AcquisitionInfo(raw)
        @test dimnames(info.kspace_data) == (:sample, :readout, :coil, :time)
        @test size(info.kspace_data) == (nsamp, ninterleaf, ncoil, nframe)
        @test size(info.trajectory) == (2, nsamp, ninterleaf)
        @test unname(info.kspace_data)[1, 1, 1, 3] == ComplexF32(2 * ninterleaf + 1)
    end

    @testset "a trajectory that changes per frame keeps the frame axis" begin
        # Golden-angle radial: every frame's spokes are rotated, so the frames do not share a
        # trajectory. The density compensation row changes with them.
        golden = π * (3 - sqrt(5))
        profiles = Profile[]
        for frame in 0:(nframe - 1), k in 0:(ninterleaf - 1)
            angle = golden * (frame * ninterleaf + k)
            r = range(-0.45f0, 0.45f0; length = nsamp)
            traj = Float32.(vcat((r .* cos(angle))', (r .* sin(angle))', fill(Float32(frame + 1), 1, nsamp)))
            data = ComplexF32.(fill(frame * ninterleaf + k + 1, nsamp, ncoil))
            push!(profiles, make_traj_profile(data, traj; phase = frame, repetition = frame * ninterleaf + k))
        end
        raw = make_raw(profiles; encoded_size = (8, 8, 1), lim1 = Limit(0, ninterleaf - 1, 0), trajectory = "radial")
        info = AcquisitionInfo(raw)
        @test dimnames(info.trajectory) == (:coord, :sample, :readout, :time)
        @test size(info.trajectory) == (2, nsamp, ninterleaf, nframe)
        @test dimnames(info.dcf) == (:sample, :readout, :time)
        @test unname(info.dcf)[1, 1, 3] == 3
        for (n, p) in enumerate(profiles)
            frame, k = divrem(n - 1, ninterleaf)
            @test unname(info.trajectory)[:, :, k + 1, frame + 1] == p.traj[1:2, :]
            @test unname(info.kspace_data)[:, k + 1, :, frame + 1] == p.data
        end
        # Each frame is gridded with its own trajectory: frame 3 matches frame 3 reconstructed alone.
        x = reconstruct(info)
        @test size(x) == (8, 8, ncoil, nframe)
        frame3 = profiles[(2 * ninterleaf + 1):(3 * ninterleaf)]
        alone = AcquisitionInfo(make_raw(frame3; encoded_size = (8, 8, 1), lim1 = Limit(0, ninterleaf - 1, 0), trajectory = "radial"))
        @test unname(x)[:, :, :, 3] ≈ unname(reconstruct(alone)) rtol = 1.0e-5
    end

    @testset "a slice counter distinct in every profile is still a slice axis" begin
        # Single-shot multi-slice: one profile per slice.
        profiles = Profile[
            make_traj_profile(ComplexF32.(fill(s + 1, nsamp, ncoil)), Float32.(vcat(range(-0.4f0, 0.4f0; length = nsamp)', zeros(Float32, 1, nsamp))); slice = s)
                for s in 0:2
        ]
        raw = make_raw(profiles; encoded_size = (8, 8, 3), lim1 = Limit(0, 0, 0), trajectory = "epi")
        info = AcquisitionInfo(raw)
        @test dimnames(info.kspace_data) == (:sample, :readout, :coil, :z)
        @test size(info.kspace_data) == (nsamp, 1, ncoil, 3)
        @test size(info.trajectory) == (2, nsamp, 1)
    end

    @testset "frames with differing profile counts are held one frame at a time" begin
        profiles = spiral_profiles(; frame_counter = :phase)[2:end]
        raw = make_raw(profiles; encoded_size = (8, 8, 1), lim1 = Limit(0, ninterleaf - 1, 0), trajectory = "spiral")
        info = AcquisitionInfo(raw)
        @test info isa NonCartesianAcquisitionInfo
        @test is_partitioned(info.kspace_data)
        @test dimnames(info.kspace_data) == (:sample, :readout, :coil, :time)
        @test map(p -> size(p, 2), parts(info.kspace_data)) == [2, 3, 3, 3]
        @test dimnames(info.trajectory) == (:coord, :sample, :readout, :time)
        @test dimnames(info.dcf) == (:sample, :readout, :time)
        @test unname(parts(info.kspace_data)[1])[:, 1, :] == profiles[1].data
        @test unname(parts(info.trajectory)[2])[:, :, 1] == profiles[3].traj[1:2, :]
        @test unname(parts(info.dcf)[1])[:, 2] == profiles[2].traj[3, :]
        # Each frame is gridded with its own profiles: the 2-interleaf frame matches itself alone.
        x = reconstruct(info)
        @test size(x) == (8, 8, ncoil, nframe)
        alone = AcquisitionInfo(make_raw(profiles[1:2]; encoded_size = (8, 8, 1), lim1 = Limit(0, ninterleaf - 1, 0), trajectory = "spiral"))
        @test unname(x)[:, :, :, 1] ≈ unname(reconstruct(alone)) rtol = 1.0e-5
    end

    @testset "profile counts that differ along a non-frame batch axis are rejected" begin
        # Two slices of two frames; slice 0 lacks one interleaf in both frames, so the counts
        # differ along :z, which cannot be held one frame at a time.
        profiles = Profile[]
        for slice in 0:1, frame in 0:1, k in 0:(ninterleaf - 1)
            slice == 0 && k == 0 && continue
            angle = 2π * k / ninterleaf
            r = range(0.0f0, 0.45f0; length = nsamp)
            traj = Float32.(vcat((r .* cos(angle))', (r .* sin(angle))'))
            push!(profiles, make_traj_profile(ComplexF32.(fill(k + 1, nsamp, ncoil)), traj; slice, phase = frame))
        end
        raw = make_raw(profiles; encoded_size = (8, 8, 2), lim1 = Limit(0, ninterleaf - 1, 0), trajectory = "spiral")
        @test_throws "hold differing numbers of profiles along :z (between 2 and 3); only the last batch axis, :time" AcquisitionInfo(raw)
    end
end

@testitem "AcquisitionInfo(::MRIBase.RawAcquisitionData) — real M4Raw data" tags = [:extension, :acquisition, :integration] begin
    using Ristretto
    using Ristretto: CartesianAcquisitionInfo
    using NamedDims: dimnames, unname
    using MRITestData
    using MRIBase

    if MRITestData.get_download_path() === nothing
        MRITestData.set_download_path!(:cache)
    end
    entry = MRITestData.dataset(MRITestData.M4RAW, "multicoil_train/2022062402_T203"; offline = true)
    if !MRITestData.is_cached(entry)
        @test_skip "M4Raw sample not cached locally; not downloading it for this test"
    else
        raw = MRITestData.load_raw(entry)
        info = AcquisitionInfo(raw)
        @test info isa CartesianAcquisitionInfo
        @test info.is3D == false
        @test dimnames(info.kspace_data) == (:kx, :ky, :coil, :z)
        @test size(info.kspace_data) == (256, 256, 4, 18)
        @test isnothing(info.subsampling) # M4Raw stores every encoded ky line (some are all-zero)

        # Must reproduce the notebook's hand-rolled single-slice assembly exactly (no extra
        # `fftshift` needed — see the constructor's docstring on the FFT-shift convention).
        function assemble_slice(raw, slice)
            profiles = [
                p for p in raw.profiles if
                    Int(p.head.idx.slice) == slice && Int(p.head.idx.contrast) == 0 &&
                    Int(p.head.idx.repetition) == 0 && Int(p.head.idx.average) == 0
            ]
            nsamples, ncoils = size(profiles[1].data)
            pre, post = Int(profiles[1].head.discard_pre), Int(profiles[1].head.discard_post)
            nkx = nsamples - pre - post
            ksp = zeros(ComplexF32, nkx, 256, ncoils)
            for p in profiles
                ksp[:, Int(p.head.idx.kspace_encode_step_1) + 1, :] .= ComplexF32.(p.data[(pre + 1):(pre + nkx), :])
            end
            return ksp
        end
        manual = assemble_slice(raw, 5)
        @test unname(info.kspace_data)[:, :, :, 6] == manual # slice id 5 -> compact index 6
    end
end

@testitem "AcquisitionInfo(::MRIBase.RawAcquisitionData) — real OCMR data (asymmetric-echo readout)" tags = [:extension, :acquisition, :integration] begin
    using Ristretto
    using Ristretto: CartesianAcquisitionInfo
    using NamedDims: dimnames
    using MRITestData
    using MRIBase

    if MRITestData.get_download_path() === nothing
        MRITestData.set_download_path!(:cache)
    end
    entry = MRITestData.dataset(MRITestData.OCMR_SOURCE, "fs_0001_1_5T"; offline = true)
    if !MRITestData.is_cached(entry)
        @test_skip "OCMR sample not cached locally; not downloading it for this test"
    else
        raw = MRITestData.load_raw(entry)
        info = AcquisitionInfo(raw)
        @test info isa CartesianAcquisitionInfo
        @test dimnames(info.kspace_data) == (:kx, :ky, :coil, :time)
        @test info.image_size == (512, 208)
        @test size(info.kspace_data) == (404, 208, 15, 19)
        # Asymmetric-echo readout: only a contiguous block of the 512-sample encoded readout was
        # acquired, recentered via `head.center_sample` (148) rather than the naive `row + 1`.
        @test info.subsampling[1] == 109:512
        @test info.subsampling[2] == Colon()
    end
end
