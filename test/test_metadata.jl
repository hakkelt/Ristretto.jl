using TestItems

@testitem "Header: known keys are fields, any other key is kept" tags = [:acquisition] begin
    using Test
    using Ristretto
    using Ristretto: header

    h = Header(; fov = (240, 180), TE = 4.2, protocol = "t1_se")
    @test h isa AbstractDict{Symbol, Any}
    @test h[:fov] === (240.0, 180.0)
    @test h.TE === 4.2
    @test h[:protocol] == "t1_se"
    @test isnothing(h.offset)
    @test !haskey(h, :offset)
    @test_throws KeyError h[:offset]
    @test get(h, :offset, 0) == 0
    @test Set(keys(h)) == Set((:fov, :TE, :protocol))
    @test length(h) == 3
    h[:offset] = [1, 2, 3]
    @test h.offset === (1.0, 2.0, 3.0)
    h.TR = 10
    @test h[:TR] === 10.0
    h[:site] = "A"
    @test h.extra[:site] == "A"
    delete!(h, :TR)
    @test isnothing(h.TR)
    @test_throws r"has no field `?protocl" h.protocl
    @test_throws ArgumentError h.protocol = "x"
    @test_throws ArgumentError Header(; orientation = rand(2, 2))
    @test_throws ArgumentError Header(; offset = (1, 2))
    @test_throws ArgumentError Header(; fov = (1,))
    @test Header(Dict("TE" => 2)) == Header(; TE = 2)
    @test occursin("fov = (240.0, 180.0)", sprint(show, MIME"text/plain"(), h))

    hc = copy(h)
    hc.tags["x"] = 1
    hc[:site] = "B"
    @test isempty(h.tags)
    @test h[:site] == "A"
end

@testitem "Header on an acquisition: optional, stored as given, shared by copies" tags = [:acquisition] begin
    using Test
    using Ristretto
    using Ristretto: header

    acq = AcquisitionInfo(rand(ComplexF32, 16, 12); is3D = false)
    @test acq.image_size == (16, 12)
    @test header(acq) isa Header
    @test isempty(header(acq))

    acq = AcquisitionInfo(rand(ComplexF32, 16, 12); is3D = false, header = (; fov = (240, 180), protocol = "t1_se"))
    @test header(acq).fov == (240.0, 180.0)
    @test header(acq)[:protocol] == "t1_se"

    given = Header(; fov = (160, 120))
    acq = AcquisitionInfo(rand(ComplexF32, 16, 12); is3D = false, header = given)
    @test header(acq) === given
    @test given.spacing == (10.0, 10.0)   # a fov alone gives the spacing
    @test_throws ArgumentError Header(; spacing = (1, -1))
    # A 2D image's spacing may have a third entry, the slice spacing.
    @test header(AcquisitionInfo(rand(ComplexF32, 16, 12); is3D = false, header = (; fov = (160, 120), spacing = (10, 10, 4)))).spacing == (10.0, 10.0, 4.0)

    # A mismatch between fov, spacing and the image size is warned about, not rejected.
    @test_logs (:warn, r"fov") AcquisitionInfo(rand(ComplexF32, 16, 12); is3D = false, header = (; fov = (1, 2), spacing = (1, 1)))
    @test_logs (:warn, r"entries") AcquisitionInfo(rand(ComplexF32, 16, 12); is3D = false, header = (; fov = (1, 2, 3)))

    settag!(acq, :subject, "s1")
    acq2 = AcquisitionInfo(acq; sensitivity_maps = nothing)
    @test header(acq2) === header(acq)
    @test gettag(acq2, :subject) == "s1"

    acq3 = AcquisitionInfo(acq; header = (; TR = 10))
    @test header(acq3).TR == 10
    @test isnothing(header(acq3).fov)
end

@testitem "Header of a copy on another grid: own header, same field of view" tags = [:acquisition, :simulation] begin
    using Test
    using Ristretto
    using Ristretto: header

    acq = AcquisitionInfo(nothing; is3D = false, image_size = (16, 12), header = (; fov = (160, 120)))
    fine = AcquisitionInfo(acq; image_size = (32, 24))
    @test header(fine) !== header(acq)
    @test header(fine).spacing == (5.0, 5.0) && header(fine).fov == (160.0, 120.0)
    @test header(acq).spacing == (10.0, 10.0)
    # The same size, also as a vector, keeps the shared header.
    @test header(AcquisitionInfo(acq; image_size = [16, 12])) === header(acq)

    # Without a fov the spacing is rescaled all the same; a 2D slice spacing and the voxel size follow.
    bare = AcquisitionInfo(nothing; is3D = false, image_size = (16, 16), header = (; spacing = (2, 2, 5), voxel_size = (2, 2)))
    h = header(AcquisitionInfo(bare; image_size = (8, 32)))
    @test h.spacing == (4.0, 1.0, 5.0) && h.voxel_size == (4.0, 1.0)

    # Simulating on a finer grid leaves the acquisition's geometry alone and warns about nothing.
    img = zeros(ComplexF32, 32, 24)
    img[9:24, 7:18] .= 1
    sim = @test_logs simulate_acquisition(img, acq; inverse_crime_check = false)
    @test header(sim).spacing == (10.0, 10.0) && sim.image_size == (16, 12)
end

@testitem "Tags" tags = [:acquisition] begin
    using Test
    using Ristretto

    acq = AcquisitionInfo(rand(ComplexF32, 8, 8); is3D = false)
    @test isempty(tags(acq))
    @test settag!(acq, :site, "A") === acq
    @test gettag(acq, :site) == "A"
    @test gettag(acq, "site") == "A"
    @test gettag(acq, :missing, 0) == 0
    @test_throws KeyError gettag(acq, :missing)
    @test tags(acq) == Dict("site" => "A")
end

@testitem "reconstruct returns a ReconImage with the acquisition's header" tags = [:reconstruction, :recon_image] begin
    using Test
    using Ristretto
    using Ristretto: header, _spatial_ndims
    using NamedDims

    ksp = NamedDimsArray{(:kx, :ky, :z)}(rand(ComplexF32, 16, 16, 3))
    acq = AcquisitionInfo(ksp; is3D = false, header = (; fov = (160, 160), spacing = (10, 10, 5)))
    settag!(acq, :subject, "s1")
    img = reconstruct(acq)
    @test img isa ReconImage
    @test parent(img) isa NamedDimsArray
    @test dimnames(img) == (:x, :y, :z)
    @test _spatial_ndims(img) == 2
    @test header(img).spacing == (10.0, 10.0, 5.0)
    @test gettag(img, :subject) == "s1"

    # The image's header is a copy: tagging it leaves the acquisition alone.
    settag!(img, :subject, "other")
    @test gettag(acq, :subject) == "s1"

    @test Array(img) isa Array{ComplexF32, 3}
    @test unname(img) isa Array{ComplexF32, 3}
    @test img .* 2 ≈ 2 .* Array(img)
end

@testitem "ReconImage: keyword indexing moves the offset" tags = [:reconstruction, :recon_image] begin
    using Test
    using Ristretto
    using Ristretto: header, _spatial_ndims
    using NamedDims

    R = [0.0 0 1; 1 0 0; 0 1 0]          # x → L-P-S column 1 = (0,1,0), ...
    h = Header(; fov = (16, 12, 8), spacing = (2, 2, 2), orientation = R, offset = (10, 20, 30))
    img = ReconImage(NamedDimsArray{(:x, :y, :z, :time)}(rand(8, 6, 4, 3)), h)
    @test size(img, :time) == 3
    @test axes(img, :y) == Base.OneTo(6)

    crop = img[x = 3:6]
    @test crop isa ReconImage
    @test size(crop) == (4, 6, 4, 3)
    @test _spatial_ndims(crop) == 3
    @test header(crop).fov == (8.0, 12.0, 8.0)
    @test collect(header(crop).offset) ≈ [10, 20, 30] .+ R[:, 1] .* (2 * 2.0)

    slice = img[z = 3]
    @test _spatial_ndims(slice) == 2
    @test header(slice).spacing == (2.0, 2.0)
    @test header(slice).slice_thickness == 2.0
    @test isnothing(header(crop).voxel_size) && isnothing(header(slice).voxel_size)

    # A stride spreads the voxels apart without making them bigger: a slice of every other one
    # is still 2 mm thick.
    strided = img[z = 1:2:4]
    @test header(strided).spacing == (2.0, 2.0, 4.0) && header(strided).voxel_size == (2.0, 2.0, 2.0)
    @test Ristretto._export_geometry(strided).thickness == 2.0
    @test header(strided[z = 2]).slice_thickness == 2.0
    @test header(strided[z = 2]).voxel_size == (2.0, 2.0)
    @test_throws ArgumentError Header(; voxel_size = (1, -1))
    @test collect(header(slice).offset) ≈ [10, 20, 30] .+ R[:, 3] .* (2 * 2.0)

    # Dropping x keeps the remaining in-plane axes first in the orientation.
    sag = img[x = 2]
    @test header(sag).orientation[:, 1] == R[:, 2]
    @test header(sag).orientation[:, 3] == R[:, 1]

    # Non-spatial axes leave the geometry alone; views work the same way.
    frame = view(img; time = 2)
    @test frame isa ReconImage
    @test header(frame).offset == h.offset
    @test header(img).offset == (10.0, 20.0, 30.0)   # slicing never changes the original
    @test _spatial_ndims(frame) == 3

    # A 2D multi-slice image: `z` moves the offset by the slice spacing.
    h2 = Header(; spacing = (1, 1, 5), orientation = R, offset = (0, 0, 0))
    ms = ReconImage(NamedDimsArray{(:x, :y, :z)}(rand(8, 6, 4)), h2; spatial_ndims = 2)
    @test _spatial_ndims(ms) == 2
    @test collect(header(ms[z = 4]).offset) ≈ R[:, 3] .* 15
    @test _spatial_ndims(ms[z = 4]) == 2
    @test header(ms[z = 4]).spacing == (1.0, 1.0)   # one slice has no neighbours
    @test header(ms[x = 2:3]).spacing == (1.0, 1.0, 5.0)
    # Every other slice: twice the slice spacing, from the first slice kept.
    @test header(ms[z = 2:2:4]).spacing == (1.0, 1.0, 10.0)
    @test collect(header(ms[z = 2:2:4]).offset) ≈ R[:, 3] .* 5
    @test header(ms[z = :]).offset == h2.offset && header(ms[z = :]).spacing == (1.0, 1.0, 5.0)
    # Reversed slices: the slice direction flips, the spacing stays positive.
    rev = header(ms[z = 4:-1:1])
    @test rev.spacing == (1.0, 1.0, 5.0) && rev.orientation[:, 3] == -R[:, 3]
    @test collect(rev.offset) ≈ R[:, 3] .* 15
    # Only `:z` is the slice axis; another batch axis leaves the geometry alone.
    ms2 = ReconImage(NamedDimsArray{(:x, :y, :slice)}(rand(8, 6, 4)), h2; spatial_ndims = 2)
    @test header(ms2[slice = 3]).offset == h2.offset
end

@testitem "ReconImage moves to a device with its header" tags = [:gpu, :reconstruction, :recon_image] setup = [GpuEnvSetup, GpuHelpers] begin
    using Test
    using Ristretto
    using Ristretto: header
    using NamedDims

    acq = AcquisitionInfo(NamedDimsArray{(:kx, :ky)}(rand(ComplexF32, 16, 16)); is3D = false, header = (; fov = (160, 160)))
    test_on_devices(acq; rtol = 1.0e-4) do a
        img = reconstruct(a)
        @test img isa ReconImage
        @test header(img).fov == (160.0, 160.0)
        img
    end
end

@testitem "ReconImage: array interface and spatial axes" tags = [:reconstruction, :recon_image] begin
    using Test
    import LinearAlgebra
    using Ristretto
    using Ristretto: header, _spatial_ndims
    using NamedDims

    data = NamedDimsArray{(:x, :y, :time)}(rand(ComplexF32, 4, 3, 2))
    img = ReconImage(data, (; spacing = (2, 2)))
    @test _spatial_ndims(img) == 2
    @test NamedDimsArray(img) === data
    @test dimnames(img, 3) === :time
    @test convert(Array, img) == Array(data)
    @test similar(img) isa Array{ComplexF32, 3}
    img[1, 1, 1] = 5
    @test data[1, 1, 1] == 5
    c = copy(img)
    c[1, 1, 1] = 0
    @test img[1, 1, 1] == 5
    @test header(c) !== header(img) && header(c).spacing == (2.0, 2.0)
    @test occursin("spacing 2.0×2.0 mm", sprint(show, MIME"text/plain"(), img))
    @test occursin("(:x, :y, :time)", sprint(show, MIME"text/plain"(), img))

    # Without a header, the spatial axes are guessed from the fov or the dimension names.
    @test _spatial_ndims(ReconImage(rand(4, 3, 2), (; fov = (1, 2, 3)))) == 3
    @test _spatial_ndims(ReconImage(rand(4, 3, 2))) == 2
    @test _spatial_ndims(ReconImage(NamedDimsArray{(:x, :y, :z, :t)}(rand(2, 2, 2, 2)))) == 3
    @test_throws ArgumentError ReconImage(rand(2, 2); spatial_ndims = 3)
    @test_throws ArgumentError NamedDimsArray(ReconImage(rand(2, 2)))
    @test_throws ArgumentError ReconImage(rand(2, 2))[x = 1]

    # `:` changes nothing; a vector with a constant step is a range; one without drops the
    # geometry, with a warning. A single row leaves a profile, which the header's geometry cannot
    # describe.
    h = Header(; fov = (8, 6), spacing = (2, 2), orientation = [1.0 0 0; 0 1 0; 0 0 1], offset = (0, 0, 0))
    img2 = ReconImage(NamedDimsArray{(:x, :y)}(rand(4, 3)), h)
    same(a, b) = all(f -> isequal(getfield(a, f), getfield(b, f)), fieldnames(Header))
    @test same(header(img2[x = :, y = :]), h)
    @test same(header(img2[x = [2, 4]]), header(img2[x = 2:2:4]))
    @test header(img2[x = [2, 4]]).fov == (8.0, 6.0) && header(img2[x = [2, 4]]).spacing == (4.0, 2.0)
    @test collect(header(img2[x = Bool[0, 1, 0, 0]]).offset) ≈ [2, 0, 0]
    picked = @test_logs (:warn,) img2[x = [1, 2, 4]]
    @test isnothing(header(picked).offset) && isnothing(header(picked).fov) && isnothing(header(picked).spacing)
    # A reversed axis points the other way, from the last voxel.
    rev = header(img2[x = 4:-1:1])
    @test collect(rev.offset) ≈ [6, 0, 0] && rev.orientation[:, 1] == [-1, 0, 0] && rev.spacing == (2.0, 2.0)
    profile = img2[y = 2]
    @test _spatial_ndims(profile) == 1
    @test isnothing(header(profile).fov) && isnothing(header(profile).spacing)
    @test img2[x = 1, y = 1] isa Real

    # Reductions act on the image itself, in the same order as on it.
    @test sum(abs2, img) === sum(abs2, parent(img))
    @test maximum(abs, img) === maximum(abs, parent(img))
    @test LinearAlgebra.norm(img) === LinearAlgebra.norm(parent(img))
    @test sum(img; dims = :time) == sum(parent(img); dims = :time)

    # An image derived without copying its data still has a header of its own.
    for derived in (drop_components(img), Ristretto.Adapt.adapt(Array, img))
        settag!(derived, "reader", "B")
        @test isnothing(gettag(img, "reader", nothing))
    end
end

@testitem "Header: dictionary interface" tags = [:acquisition] begin
    using Test
    using Ristretto
    using Ristretto: header

    h = Header(; TE = [1, 2], site = "A", tags = Dict(:reader => "B"))
    @test h.TE == [1.0, 2.0]
    @test header(h) === h
    @test gettag(h, :reader) == "B"
    @test haskey(h, :tags)
    @test Dict(collect(h)) == Dict(:TE => [1.0, 2.0], :site => "A", :tags => Dict("reader" => "B"))
    @test get(() -> 0, h, :TR) == 0
    @test get(() -> 0, h, :site) == "A"
    delete!(h, :site)
    delete!(h, :tags)
    @test !haskey(h, :site) && !haskey(h, :tags)
    h.extra = Dict("protocol" => "x")
    @test h[:protocol] == "x"
    h.fov = nothing
    @test !haskey(h, :fov)
    @test sprint(show, Header()) == "Header()"
end

@testitem "ReconImage: arithmetic returns the data, and the header is re-attached by wrapping" tags = [:reconstruction, :recon_image] begin
    using Test
    using Ristretto
    using Ristretto: header
    using NamedDims

    data = NamedDimsArray{(:x, :y)}(rand(ComplexF32, 8, 8))
    img = ReconImage(data, Header(; fov = (240, 180), TE = 4.2))

    @test abs.(img) isa NamedDimsArray
    @test !(abs.(img) isa ReconImage)
    @test 2 .* img isa NamedDimsArray
    @test img .- img isa NamedDimsArray
    @test abs.(ReconImage(rand(ComplexF32, 8, 8))) isa Matrix{Float32}

    magnitude = ReconImage(abs.(img), header(img))
    @test magnitude isa ReconImage
    @test unname(magnitude) == abs.(unname(data))
    @test dimnames(magnitude) == (:x, :y)
    @test header(magnitude) == header(img)
    @test header(magnitude) !== header(img)

    # Keyword indexing is what keeps the header.
    @test img[x = 2:5] isa ReconImage
    @test header(img[x = 2:5]).TE == 4.2
end

@testitem "Header from a NamedTuple; spacing that fits no image axis count" tags = [:acquisition] begin
    using Test
    using Ristretto
    using Ristretto: CartesianAcquisitionInfo

    h = Header((; TE = 3.0, protocol = "p"))
    @test h.TE == 3.0
    @test h[:protocol] == "p"

    # A 3D image needs three spacings; the header is kept as given, with a warning.
    @test_logs (:warn, r"spacing has 2 entries but the image has 3 axes") CartesianAcquisitionInfo(;
        is3D = true, image_size = (8, 8, 4), header = Header(; spacing = (1.0, 1.0)),
    )
end
