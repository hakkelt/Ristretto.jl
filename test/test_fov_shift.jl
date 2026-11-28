@testmodule FOVShiftCases begin
    using Ristretto
    using Ristretto: CartesianAcquisitionInfo, NonCartesianAcquisitionInfo, get_encoding_operator
    using NamedDims
    using Random

    export cartesian_case, radial_traj, encoded, named_image

    named_image(x) = NamedDimsArray{ndims(x) == 2 ? (:x, :y) : (:x, :y, :z)}(x)

    # A random image of size n and k-space simulated from it, with smooth maps of nc coils and,
    # optionally, a ky mask and k-space stored with DC at index 1 along kx.
    function cartesian_case(n; nc = 3, mask = nothing, shifted_kspace_dims = nothing, seed = 1)
        rng = MersenneTwister(seed)
        x = named_image(randn(rng, ComplexF64, n...))
        maps = cat((cis.(0.3c .* (1:n[1]) .+ 0.2 .* (1:n[2])') .* (1 .+ 0.1c .* randn(rng, n[1], n[2])) for c in 1:nc)...; dims = 3)
        maps = NamedDimsArray{(:x, :y, :coil)}(ComplexF64.(maps))
        ksp = zeros(ComplexF64, n..., nc)
        kw = isnothing(shifted_kspace_dims) ? (;) : (; shifted_kspace_dims)
        template = isnothing(mask) ?
            CartesianAcquisitionInfo(NamedDimsArray{(:kx, :ky, :coil)}(ksp); is3D = false, sensitivity_maps = maps, kw...) :
            CartesianAcquisitionInfo(nothing; is3D = false, image_size = n, sensitivity_maps = maps, subsampling = (:, mask), kw...)
        acq = simulate_acquisition(x, template; inverse_crime_check = false, keep_sensitivity_maps = true)
        return x, acq
    end

    # Golden-angle radial spokes of ns samples, in cycles per voxel.
    function radial_traj(ns, nspokes; first = 0)
        golden = π * (3 - sqrt(5))
        r = (-(ns ÷ 2):(ns - ns ÷ 2 - 1)) ./ ns
        return stack(vcat((r .* cos(golden * k))', (r .* sin(golden * k))') for k in first:(first + nspokes - 1))
    end

    # The k-space the acquisition's own encoding operator makes of x.
    encoded(acq, x) = unname(get_encoding_operator(acq) * x)
end

@testitem "shift_fov: Cartesian k-space, maps and FOV fractions" tags = [:preprocessing, :acquisition] setup = [FOVShiftCases] begin
    using Ristretto
    using NamedDims

    for n in ((16, 16), (15, 13))
        x, acq = cartesian_case(n)
        @testset "whole voxels, n = $n" begin
            Δ = (3, -2)
            s = shift_fov(acq, Δ)
            @test unname(s.sensitivity_maps) ≈ circshift(unname(acq.sensitivity_maps), (Δ..., 0))
            # The shifted k-space is what the shifted image and maps encode to.
            @test unname(s.kspace_data) ≈ encoded(s, named_image(circshift(unname(x), Δ)))
            @test s.header === acq.header
            @test dimnames(s.kspace_data) == dimnames(acq.kspace_data)
        end
        @testset "fractions of a voxel, n = $n" begin
            half = shift_fov(shift_fov(acq, (0.5, -0.5)), (0.5, -0.5))
            @test unname(half.kspace_data) ≈ unname(shift_fov(acq, (1, -1)).kspace_data)
            @test unname(half.sensitivity_maps) ≈ unname(shift_fov(acq, (1, -1)).sensitivity_maps)
            back = shift_fov(shift_fov(acq, (2.3, -0.7)), (-2.3, 0.7))
            @test unname(back.kspace_data) ≈ unname(acq.kspace_data)
            @test unname(back.sensitivity_maps) ≈ unname(acq.sensitivity_maps)
        end
        @testset "multiples of FOV, n = $n" begin
            f = shift_fov(acq, (0.5FOV, -0.2FOV)).kspace_data
            @test unname(f) ≈ unname(shift_fov(acq, (0.5n[1], -0.2n[2])).kspace_data)
            @test unname(shift_fov(acq, (FOV, 0)).kspace_data) ≈ unname(acq.kspace_data)
            @test unname(shift_fov(acq, (-(0.25FOV), 0)).kspace_data) ≈ unname(shift_fov(acq, (-0.25n[1], 0)).kspace_data)
        end
    end
    # An even axis moved by half its field of view is moved by a whole number of voxels.
    x, acq = cartesian_case((16, 12))
    s = shift_fov(acq, (0, 0.5FOV))
    @test unname(s.kspace_data) ≈ encoded(s, named_image(circshift(unname(x), (0, 6))))
end

@testitem "shift_fov: subsampled, pre-shifted and 3D Cartesian k-space" tags = [:preprocessing, :acquisition] setup = [FOVShiftCases] begin
    using Ristretto
    using Ristretto: CartesianAcquisitionInfo
    using NamedDims

    n = (16, 15)
    mask = [isodd(i) || i in 7:9 for i in 1:n[2]]
    x, acq = cartesian_case(n; mask)
    s = shift_fov(acq, (2, 3.5))
    _, full = cartesian_case(n)
    ref = unname(shift_fov(full, (2, 3.5)).kspace_data)[:, mask, :]
    @test unname(s.kspace_data) ≈ ref
    @test s.subsampling === acq.subsampling

    # k-space stored with DC at index 1 along kx: the same ramp at the stored positions.
    _, pre = cartesian_case(n; shifted_kspace_dims = (1,))
    @test unname(shift_fov(pre, (3, -1)).kspace_data) ≈ encoded(shift_fov(pre, (3, -1)), named_image(circshift(unname(x), (3, -1))))

    # 3D, single coil, no maps.
    img = randn(ComplexF64, 8, 7, 6)
    acq3 = CartesianAcquisitionInfo(nothing; is3D = true, image_size = size(img))
    acq3 = simulate_acquisition(named_image(img), acq3; inverse_crime_check = false)
    s3 = shift_fov(acq3, (1, -2, 3))
    @test unname(s3.kspace_data) ≈ encoded(acq3, named_image(circshift(img, (1, -2, 3))))
end

@testitem "shift_fov: partitioned Cartesian k-space" tags = [:preprocessing, :acquisition] begin
    using Ristretto
    using Ristretto: CartesianAcquisitionInfo, get_encoding_operator, is_partitioned, to_array_partition
    using NamedDims

    n, nt = (12, 12), 3
    masks = [(:, [mod(i + t, 3) == 0 || i == 7 for i in 1:n[2]]) for t in 1:nt]
    truth = NamedDimsArray{(:x, :y, :time)}(randn(ComplexF64, n..., nt))
    template = CartesianAcquisitionInfo(nothing; is3D = false, image_size = n, subsampling = masks)
    acq = simulate_acquisition(truth, template; inverse_crime_check = false)
    @test is_partitioned(acq.kspace_data)
    Δ = (-2, 5)
    s = shift_fov(acq, Δ)
    @test is_partitioned(s.kspace_data)
    moved = NamedDimsArray{(:x, :y, :time)}(circshift(unname(truth), (Δ..., 0)))
    @test to_array_partition(s.kspace_data) ≈ get_encoding_operator(acq) * moved
end

@testitem "shift_fov: non-Cartesian k-space is translated, not wrapped" tags = [:preprocessing, :acquisition, :nfft] setup = [FOVShiftCases] begin
    using Ristretto
    using Ristretto: NonCartesianAcquisitionInfo, CartesianAcquisitionInfo, get_encoding_operator
    using NamedDims

    n = (16, 16)
    # Samples on the Cartesian grid: the ramp is the Cartesian one.
    grid = stack(vcat(kx / n[1], ky / n[2]) for kx in (0:(n[1] - 1)) .- n[1] ÷ 2, ky in (0:(n[2] - 1)) .- n[2] ÷ 2)
    x, cart = cartesian_case(n; nc = 1)
    acq = NonCartesianAcquisitionInfo(
        NamedDimsArray{(:sample, :line, :coil)}(unname(cart.kspace_data)); trajectory = NamedDimsArray{(:coord, :sample, :line)}(grid),
        image_size = n, sensitivity_maps = cart.sensitivity_maps,
    )
    @test unname(shift_fov(acq, (2.5, -3)).kspace_data) ≈ unname(shift_fov(cart, (2.5, -3)).kspace_data)

    # Off the grid, an object that stays inside the field of view matches the circular shift.
    img = zeros(ComplexF64, n)
    img[6:10, 5:9] .= randn(5, 5)
    traj = radial_traj(32, 40)
    template = NonCartesianAcquisitionInfo(; trajectory = NamedDimsArray{(:coord, :sample, :spoke)}(traj), image_size = n)
    radial = simulate_acquisition(named_image(img), template; inverse_crime_check = false)
    Δ = (3, -4)
    s = shift_fov(radial, Δ)
    @test unname(s.kspace_data) ≈ encoded(radial, named_image(circshift(img, Δ))) rtol = 1.0e-3
    @test s.trajectory === radial.trajectory

    # The data are those of the object at its translated position: content moved past the edge
    # leaves the field of view instead of wrapping, so it no longer matches the circular shift.
    edge = zeros(ComplexF64, n)
    edge[14:16, 7:9] .= 1
    near = simulate_acquisition(named_image(edge), template; inverse_crime_check = false)
    centered(i, m) = i - (m ÷ 2 + 1)
    nudft(img, Δ) = [sum(img[i, j] * cispi(-2 * (traj[1, a, b] * (centered(i, n[1]) + Δ[1]) + traj[2, a, b] * (centered(j, n[2]) + Δ[2]))) for i in 1:n[1], j in 1:n[2]) for a in axes(traj, 2), b in axes(traj, 3)]
    @test unname(near.kspace_data) ≈ nudft(edge, (0, 0)) rtol = 1.0e-3
    moved = shift_fov(near, (4, 0))
    @test unname(moved.kspace_data) ≈ nudft(edge, (4, 0)) rtol = 1.0e-3
    wrapped = encoded(near, named_image(circshift(edge, (4, 0))))
    @test !isapprox(unname(moved.kspace_data), wrapped; rtol = 0.1)
end

@testitem "shift_fov: partitioned non-Cartesian k-space" tags = [:preprocessing, :acquisition, :nfft] setup = [FOVShiftCases] begin
    using Ristretto
    using Ristretto: NonCartesianAcquisitionInfo, get_encoding_operator, is_partitioned, to_array_partition
    using NamedDims

    n, counts = (16, 16), [5, 7, 6]
    first_spoke = cumsum([0; counts[1:(end - 1)]])
    traj_parts = [NamedDimsArray{(:coord, :sample, :spoke)}(radial_traj(32, counts[t]; first = first_spoke[t])) for t in eachindex(counts)]
    traj = PartitionedArray(traj_parts; ragged_dim = 3, dimnames = (:coord, :sample, :spoke, :time))
    truth = zeros(ComplexF64, n..., length(counts))
    truth[6:10, 5:10, :] .= randn(5, 6, length(counts))
    truth = NamedDimsArray{(:x, :y, :time)}(truth)
    template = NonCartesianAcquisitionInfo(; trajectory = traj, image_size = n)
    acq = simulate_acquisition(truth, template; inverse_crime_check = false)
    Δ = (2, -3)
    s = shift_fov(acq, Δ)
    @test is_partitioned(s.kspace_data)
    moved = NamedDimsArray{(:x, :y, :time)}(circshift(unname(truth), (Δ..., 0)))
    @test to_array_partition(s.kspace_data) ≈ get_encoding_operator(acq) * moved rtol = 1.0e-3
end

@testitem "shift_fov: per-frame non-Cartesian trajectory" tags = [:preprocessing, :acquisition, :nfft] setup = [FOVShiftCases] begin
    using Ristretto
    using Ristretto: NonCartesianAcquisitionInfo, get_encoding_operator
    using NamedDims

    # Three frames with their own spokes and two coils, so a ramp laid along the wrong axis would
    # not broadcast silently.
    n, nc, nt, nsp = (16, 16), 2, 3, 12
    traj = NamedDimsArray{(:coord, :sample, :spoke, :time)}(stack(radial_traj(32, nsp; first = nsp * (t - 1)) for t in 1:nt))
    maps = NamedDimsArray{(:x, :y, :coil)}(ComplexF64.(stack([exp(-((i - 6c)^2 + (j - 8)^2) / 200) * cis(0.2c) for i in 1:n[1], j in 1:n[2]] for c in 1:nc)))
    truth = zeros(ComplexF64, n..., nt)
    truth[6:10, 5:10, :] .= randn(5, 6, nt)
    truth = NamedDimsArray{(:x, :y, :time)}(truth)
    template = NonCartesianAcquisitionInfo(; trajectory = traj, sensitivity_maps = maps, image_size = n)
    acq = simulate_acquisition(truth, template; inverse_crime_check = false, keep_sensitivity_maps = true)
    @test dimnames(acq.kspace_data) == (:sample, :spoke, :coil, :time)
    Δ = (2, -3)
    s = shift_fov(acq, Δ)
    moved = NamedDimsArray{(:x, :y, :time)}(circshift(unname(truth), (Δ..., 0)))
    @test unname(s.kspace_data) ≈ encoded(s, moved) rtol = 1.0e-3
end

@testitem "shift_fov: extra profiles move with the k-space, noise stays" tags = [:preprocessing, :acquisition] setup = [FOVShiftCases] begin
    using Ristretto
    using Ristretto: CartesianAcquisitionInfo, NonCartesianAcquisitionInfo
    using NamedDims

    Nx, Ny = 16, 16
    x, acq = cartesian_case((Nx, Ny))
    ksp = unname(acq.kspace_data)
    centre = (Ny ÷ 2 - 3):(Ny ÷ 2 + 4)
    calibration = ProfileGroup(
        :calibration, permutedims(ksp[:, centre, :], (1, 3, 2));
        counters = (; ky = centre .- (Ny ÷ 2 + 1)), center_sample = Nx ÷ 2,
    )
    noise = ProfileGroup(:noise, randn(ComplexF64, 32, 3, 10))
    with = AcquisitionInfo(acq; extra_profiles = [noise, calibration])
    s = shift_fov(with, (2.5, -3))
    @test extra_profiles(s, :noise)[1] === noise
    @test only(extra_profiles(s, :calibration)).samples ≈ permutedims(unname(s.kspace_data)[:, centre, :], (1, 3, 2))

    # A non-Cartesian group is ramped at its own trajectory.
    traj = radial_traj(16, 4)
    samples = randn(ComplexF64, 16, 3, 4)
    group = ProfileGroup(:calibration, samples; trajectory = traj)
    moved = only(shift_fov(AcquisitionInfo(acq; extra_profiles = [group]), (1.5, 2)).extra_profiles)
    phase = cispi.(-2 .* (traj[1, :, :] .* 1.5 .+ traj[2, :, :] .* 2))
    @test moved.samples ≈ samples .* reshape(phase, 16, 1, 4)
    @test moved.trajectory === traj
end

@testitem "shift_fov: update_offset keeps the patient coordinates" tags = [:preprocessing, :acquisition, :export] setup = [FOVShiftCases] begin
    using Ristretto
    using NamedDims
    using LinearAlgebra

    x, acq = cartesian_case((16, 12))
    θ = 0.3
    R = [cos(θ) -sin(θ) 0; sin(θ) cos(θ) 0; 0 0 1]
    acq = AcquisitionInfo(acq; header = Header(; spacing = (1.5, 2.0), slice_thickness = 3.0, orientation = R, offset = (10.0, -4.0, 7.0)))
    Δ = (3, -2.5)
    s = shift_fov(acq, Δ; update_offset = true)
    @test shift_fov(acq, Δ).header === acq.header
    @test acq.header.offset == (10.0, -4.0, 7.0)
    position(h, i) = collect(h.offset) .+ h.orientation * ((collect(i) .- 1) .* collect(Ristretto._export_spacing(h, 2)))
    # The content at voxel i moves to voxel i + Δ, at the same position in the patient.
    for i in ((1, 1, 1), (5, 7, 1), (16, 12, 1))
        @test position(s.header, i .+ (Δ..., 0)) ≈ position(acq.header, i)
    end
    # Without an offset, the image center is taken to be at the origin.
    at_origin = AcquisitionInfo(acq; header = Header(; spacing = (1.5, 2.0)))
    h = shift_fov(at_origin, (2, 0); update_offset = true).header
    @test collect(h.offset) ≈ [-1.5 * 8 - 3.0, -2.0 * 6, 0.0]
    @test_throws "update_offset = true needs the voxel spacing" shift_fov(AcquisitionInfo(acq; header = Header()), Δ; update_offset = true)
end

@testitem "shift_fov: arrays and argument checks" tags = [:preprocessing, :acquisition] setup = [FOVShiftCases] begin
    using Ristretto
    using NamedDims

    x, acq = cartesian_case((16, 15))
    maps = acq.sensitivity_maps
    for Δ in ((3, -2), (0.5, 1.25), (0.5FOV, -0.1FOV))
        @test shift_fov(maps, Δ) ≈ shift_fov(acq, Δ).sensitivity_maps
    end
    @test dimnames(shift_fov(maps, (1, 2))) == dimnames(maps)
    # Fewer entries than axes leave the trailing axes alone. A real array stays real; along an odd
    # axis, which has no Nyquist frequency, its sub-voxel shifts compose exactly.
    y = randn(7, 6, 4)
    @test shift_fov(y, (2,)) == circshift(y, (2, 0, 0))
    @test shift_fov(y, (0.5, 0.5)) isa Array{Float64}
    @test shift_fov(shift_fov(y, (0.5, 0)), (0.5, 0)) ≈ circshift(y, (1, 0, 0))

    @test_throws "shift must have one entry per spatial axis of the acquisition (2), got (1, 2, 3)" shift_fov(acq, (1, 2, 3))
    @test_throws "shift entries must be real numbers (voxels) or multiples of FOV" shift_fov(acq, (1, "2"))
    @test_throws "shift entries must be finite" shift_fov(acq, (Inf, 0))
    z = randn(ComplexF64, 8, 6)
    @test shift_fov(shift_fov(z, (0.5, 0.5)), (0.5, 0.5)) ≈ circshift(z, (1, 1))
    @test_throws "at most one entry per axis of the array (3)" shift_fov(y, (1, 2, 3, 4))
    @test sprint(show, 0.5FOV) == "0.5FOV"
    @test shift_fov(y, (FOV / 7,)) ≈ shift_fov(y, (1,))
    @test shift_fov(z, (0.5FOV / 2, 2 * (0.25FOV))) ≈ shift_fov(z, (2, 3))
    img = ReconImage(maps, Header(; spacing = (1.0, 1.0)))
    @test shift_fov(img, (1, 2)) == shift_fov(maps, (1, 2))
    @test dimnames(shift_fov(img, (1, 2))) == dimnames(maps)
end

@testitem "shift_fov: offset axes and views" tags = [:preprocessing] begin
    using Ristretto
    using OffsetArrays

    # The rest of the pipeline indexes from 1, so offset axes are refused up front.
    y = OffsetArray(randn(ComplexF64, 8, 6), -3, 4)
    @test_throws "the array must be indexed from 1" shift_fov(y, (1, 0.5))

    # A view is shifted as the array it shows.
    big = randn(ComplexF64, 10, 9)
    v = view(big, 2:9, 3:8)
    @test shift_fov(v, (3, 0.5)) ≈ shift_fov(copy(v), (3, 0.5))
    @test shift_fov(v, (3, -2)) == circshift(copy(v), (3, -2))
end

@testitem "shift_fov: device storage" tags = [:preprocessing, :acquisition, :gpu] setup = [FOVShiftCases, GpuEnvSetup, GpuHelpers] begin
    using Ristretto
    using NamedDims

    x, acq = cartesian_case((16, 16); mask = [isodd(i) || i in 7:9 for i in 1:16])
    acq = AcquisitionInfo(acq; kspace_data = ComplexF32.(acq.kspace_data), sensitivity_maps = ComplexF32.(acq.sensitivity_maps))
    test_on_devices(a -> unname(shift_fov(a, (2, -3)).kspace_data), acq; backends = all_backends())
    test_on_devices(a -> unname(shift_fov(a, (0.5, 1.5)).sensitivity_maps), acq)
end
