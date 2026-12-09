@testitem "Aqua" tags = [:quality, :aqua] begin
    using Aqua
    using Ristretto
    using Ristretto: get_encoding_operator, get_fourier_operator, get_sensitivity_map_operator, get_subsampling_operator, calculate
    Aqua.test_all(Ristretto; ambiguities = false, unbound_args = false)
    # The vendored NFFT's resampling kernels take `NTuple{D, SVector{W, T}}`, which leaves `W` and
    # `T` unbound for `D = 0`; that is NFFT's own defect. Everything else is checked.
    within(m, root) = m === root || (parentmodule(m) !== m && within(parentmodule(m), root))
    unbound = Aqua.detect_unbound_args_recursively(Ristretto)
    @test isempty(filter(m -> !within(m.module, Ristretto.NFFT), unbound))
    # The vendored dependencies live in submodules of this package, so a recursive ambiguity
    # check would report their ambiguities as ours. They are checked -- and, where they are
    # unavoidable consequences of the operator syntax, tolerated -- by their own test suites,
    # so only this package's own methods are checked here.
    Aqua.test_ambiguities(Ristretto; recursive = false)
end

@testitem "ExplicitImports" tags = [:quality, :explicit_imports, :slow] begin
    using ExplicitImports
    using Ristretto

    # Ristretto's own module only: the vendored packages under deps/ are submodules, and their
    # imports are checked by the test suites of their forks.
    file = pathof(Ristretto)

    # Non-public names that have no public equivalent.
    internal = (
        # Base: wrapper types dispatched on, and the pieces of `@time`'s report
        :RefValue, :ReinterpretArray, :ReshapedArray, :format_bytes, :gc_alloc_count, :structdiff,
        :typename,
        # ProximalCore: the function interface a regularizer's proximal map implements
        :is_convex, :is_positively_homogeneous, :is_separable, :is_smooth, :prox!,
        # Wavelets: the wavelet family constants
        :db2,
    )

    implicit = explicit_imports_nonrecursive(Ristretto, file)
    @test implicit !== nothing  # `nothing` means the module could not be analyzed
    @test isempty([x.name for x in something(implicit, [])])
    @test isempty([x.name for x in stale_explicit_imports_nonrecursive(Ristretto, file)])

    imports = improper_explicit_imports_nonrecursive(Ristretto, file)
    @test isempty([x.name for x in imports if !(x.importing_from_owns_name || x.importing_from_submodule_owns_name)])
    @test isempty([x.name for x in imports if !x.public_import && x.name ∉ internal])

    # The generated precompile statements spell out every type by its full path, internal ones too.
    accesses = filter(
        x -> !occursin("precompile_statements.jl", x.location),
        improper_qualified_accesses_nonrecursive(Ristretto, file),
    )
    @test isempty([x.name for x in accesses if x.self_qualified])
    @test isempty([x.name for x in accesses if !(x.accessing_from_owns_name || x.accessing_from_submodule_owns_name)])
    @test isempty([x.name for x in accesses if !x.public_access && x.name ∉ internal])
end

@testitem "ExplicitImports: extensions" tags = [:quality, :explicit_imports, :extension] begin
    using ExplicitImports
    using Ristretto
    using MRIFiles: MRIFiles
    using DICOM: DICOM
    using NIfTI: NIfTI
    using FileIO: FileIO
    using Contourlets: Contourlets
    using Shearlets: Shearlets
    using Surfacelets: Surfacelets

    # The file-format and transform extensions. RistrettoMKLExt is not loaded here because it swaps the BLAS
    # library of the whole process, and the GPU extensions need GPUArrays, which only the GPU
    # test environment provides.
    extensions = (
        :RistrettoMRIBaseExt, :RistrettoMRIFilesExt, :RistrettoDICOMExt, :RistrettoNIfTIExt,
        :RistrettoContourletsExt, :RistrettoShearletsExt, :RistrettoSurfaceletsExt,
    )

    # Non-public names that have no public equivalent.
    internal = (
        # HDF5: the low-level API that builds the ISMRMRD image header type, whose array members
        # HDF5.jl's struct conversion does not produce
        :API, :hdf5_type_id,
        # MRIFiles: the ISMRMRD XML header writer
        :GeneralParametersToXML,
        # DICOM: the data set type that dcm_write takes
        :DICOMData,
        # FileIO: the format registry, read so that NIfTI is registered only once
        :sym2info,
    )

    for name in extensions
        ext = Base.get_extension(Ristretto, name)
        @test ext !== nothing
        ext === nothing && continue
        file = pathof(ext)
        implicit = explicit_imports_nonrecursive(ext, file)
        @test implicit !== nothing
        @test isempty([x.name for x in something(implicit, [])])

        # An extension may import Ristretto's own internals.
        imports = [x for x in improper_explicit_imports_nonrecursive(ext, file) if x.importing_from !== Ristretto]
        @test isempty([x.name for x in imports if x.stale])
        @test isempty([x.name for x in imports if !(x.importing_from_owns_name || x.importing_from_submodule_owns_name)])
        @test isempty([x.name for x in imports if !x.public_import && x.name ∉ internal])

        accesses = [x for x in improper_qualified_accesses_nonrecursive(ext, file) if x.accessing_from !== Ristretto]
        @test isempty([x.name for x in accesses if !(x.accessing_from_owns_name || x.accessing_from_submodule_owns_name)])
        @test isempty([x.name for x in accesses if !x.public_access && x.name ∉ internal])
    end
end

@testitem "Code complexity" tags = [:quality, :complexity] begin
    using CodeComplexity
    using Ristretto

    # Ristretto's own source and extensions; the vendored packages under deps/ are checked by the
    # test suites of their forks. `sparkling_trajectory` takes the parameters of the SPARKLING
    # method as keywords.
    root = pkgdir(Ristretto)
    limits = (
        (CyclomaticComplexity(), 15, (;)),
        (CognitiveComplexity(), 25, (;)),
        (ArgumentCountComplexity(), 10, (; ignore = (:sparkling_trajectory,))),
    )
    for (metric, max_value, kw) in limits, dir in ("src", "ext")
        violations = check_measure(metric, joinpath(root, dir); max_value, throw_on_violation = false, kw...)
        for fm in violations, f in fm.functions
            @info "$(nameof(typeof(metric))) $(f.value) > $max_value" file = relpath(fm.path, root) line = f.line name = f.name
        end
        @test isempty(violations)
    end
end

@testitem "JET test_package" tags = [:quality, :jet, :slow] begin
    using JET
    using Ristretto
    using Ristretto: get_encoding_operator, get_fourier_operator, get_sensitivity_map_operator, get_subsampling_operator, calculate
    # `LastFrameModuleExact`, not the bare module: the vendored dependencies are submodules of
    # this one, and a plain module target reports their inference problems as ours.
    JET.test_package(
        Ristretto;
        target_modules = (JET.LastFrameModuleExact(Ristretto),),
    )
end

@testitem "JET exported API @test_opt" tags = [:quality, :jet] begin
    using Ristretto: CartesianAcquisitionInfo
    using JET
    using Ristretto
    using Ristretto: get_encoding_operator, get_fourier_operator, get_sensitivity_map_operator, get_subsampling_operator, calculate, NonCartesianAcquisitionInfo
    using Ristretto.AbstractOperators
    using NamedDims

    # The target of every `@test_call`/`@test_opt` below: this package's own frames only. A bare
    # module would also match the vendored dependencies, which are submodules of it, and report
    # their inference problems -- such as the keyword splat in `override_parameters` -- as ours.
    const OWN_FRAMES = JET.LastFrameModuleExact(Ristretto)
    nx, ny, nc = 8, 8, 2

    img = rand(ComplexF32, nx, ny)
    ksp = rand(ComplexF32, nx, ny)
    ksp_coil = rand(ComplexF32, nx, ny, nc)
    smaps = coil_sensitivities((nx, ny), nc)
    wrapped_img = NamedDimsArray{(:x, :y)}(img)
    wrapped_ksp = NamedDimsArray{(:kx, :ky)}(ksp)
    wrapped_ksp_coil = NamedDimsArray{(:kx, :ky, :coil)}(ksp_coil)
    wrapped_smaps = NamedDimsArray{(:x, :y, :coil)}(smaps)
    mask = trues(nx, ny)
    cart_info = AcquisitionInfo(ksp_coil; is3D = false, image_size = (nx, ny), sensitivity_maps = smaps)
    cart_info_named = AcquisitionInfo(wrapped_ksp_coil; image_size = (nx, ny), sensitivity_maps = wrapped_smaps)
    trajectory = rand(Float32, 2, 12, 2) .- 0.5f0
    dcf = rand(Float32, 12, 2)
    noncart_ksp = rand(ComplexF32, 12, 2)
    noncart_info = AcquisitionInfo(noncart_ksp; trajectory, dcf, image_size = (nx, ny))

    @test_opt target_modules = (OWN_FRAMES,) AcquisitionInfo(ksp; is3D = false, image_size = (nx, ny))
    @test_opt target_modules = (OWN_FRAMES,) CartesianAcquisitionInfo(ksp; is3D = false, image_size = (nx, ny), subsampling = mask)
    @test_opt target_modules = (OWN_FRAMES,) NonCartesianAcquisitionInfo(noncart_ksp; trajectory, dcf, image_size = (nx, ny))

    @test_opt target_modules = (OWN_FRAMES,) get_subsampling_operator(rand(ComplexF32, count(mask)), (nx, ny), mask)

    @test_opt target_modules = (OWN_FRAMES,) L2Image(0.1)
    @test_opt target_modules = (OWN_FRAMES,) L1Image(0.1)
    @test_opt target_modules = (OWN_FRAMES,) L1Wavelet(0.1; dims = 2)
    @test_opt target_modules = (OWN_FRAMES,) L1Wavelet(0.1; dims = 3)
    @test_opt target_modules = (OWN_FRAMES,) TotalVariation(0.1; dims = 2)
    @test_opt target_modules = (OWN_FRAMES,) TotalVariation(0.1; dims = 3)
    @test_opt target_modules = (OWN_FRAMES,) L1TemporalFourier(0.1; time_dim = 2)
    @test_opt target_modules = (OWN_FRAMES,) LowRank(0.1; column_dim = 2)
    @test_opt target_modules = (OWN_FRAMES,) LowRank(; max_rank = 2, column_dim = 2)

    @test_opt target_modules = (OWN_FRAMES,) UniformRandomSampling(2.0; center_fraction = 0.1)
    @test_opt target_modules = (OWN_FRAMES,) VariableDensitySampling(GaussianDistribution(), 2.0)
    @test_opt target_modules = (OWN_FRAMES,) VariableDensitySampling(PolynomialDistribution(), 2.0)
    @test_opt target_modules = (OWN_FRAMES,) PoissonDiskSampling(2.0)
    @test_opt target_modules = (OWN_FRAMES,) to_displayable_mask((:, trues(ny)), (nx, ny))
    @test_opt target_modules = (OWN_FRAMES,) coil_sensitivities((nx, ny), nc)
    @test_opt target_modules = (OWN_FRAMES,) ReconstructionConfig(; verbosity = Silent())
    @test_opt target_modules = (OWN_FRAMES,) SequentialExecutor()
    @test_opt target_modules = (OWN_FRAMES,) MultiThreadingExecutor()
    @test_opt target_modules = (OWN_FRAMES,) BartScaling()
    @test_opt target_modules = (OWN_FRAMES,) MeasurementBasedScaling()
    @test_opt target_modules = (OWN_FRAMES,) NoScaling()
    @test_opt target_modules = (OWN_FRAMES,) QuantileScaling()
    @test_opt target_modules = (OWN_FRAMES,) KSpaceNormScaling()
    for s in (
            QuantileScaling(), BartScaling(), MaxScaling(), StdScaling(), NoiseLevelScaling(),
            MeasurementBasedScaling(), KSpaceNormScaling(),
        )
        @test_opt target_modules = (OWN_FRAMES,) Ristretto.get_scale(s, cart_info, img, nothing)
    end
end

@testitem "JET exported API @test_call" tags = [:quality, :jet, :slow] begin
    using JET
    using Ristretto
    using Ristretto: get_encoding_operator, get_fourier_operator, get_sensitivity_map_operator, get_subsampling_operator, calculate
    using Ristretto.AbstractOperators
    using NamedDims

    # The target of every `@test_call`/`@test_opt` below: this package's own frames only. A bare
    # module would also match the vendored dependencies, which are submodules of it, and report
    # their inference problems -- such as the keyword splat in `override_parameters` -- as ours.
    const OWN_FRAMES = JET.LastFrameModuleExact(Ristretto)
    nx, ny, nc = 8, 8, 2

    img = rand(ComplexF32, nx, ny)
    ksp = rand(ComplexF32, nx, ny)
    ksp_coil = rand(ComplexF32, nx, ny, nc)
    smaps = coil_sensitivities((nx, ny), nc)
    wrapped_ksp = NamedDimsArray{(:kx, :ky)}(ksp)
    wrapped_smaps = NamedDimsArray{(:x, :y, :coil)}(smaps)
    mask = trues(nx, ny)
    cart_info = AcquisitionInfo(ksp_coil; is3D = false, image_size = (nx, ny), sensitivity_maps = smaps)
    trajectory = rand(Float32, 2, 12, 2) .- 0.5f0
    dcf = rand(Float32, 12, 2)
    noncart_ksp = rand(ComplexF32, 12, 2)
    noncart_info = AcquisitionInfo(noncart_ksp; trajectory, dcf, image_size = (nx, ny))

    @test_call target_modules = (OWN_FRAMES,) AcquisitionInfo(ksp; is3D = false, image_size = (nx, ny))
    @test_call target_modules = (OWN_FRAMES,) get_fourier_operator(ksp; is3D = false, threaded = false)
    @test_call target_modules = (OWN_FRAMES,) get_fourier_operator(wrapped_ksp; threaded = false)
    @test_call target_modules = (OWN_FRAMES,) get_fourier_operator(noncart_info; threaded = false)
    @test_call target_modules = (OWN_FRAMES,) get_sensitivity_map_operator(smaps; is3D = false, threaded = false)
    @test_call target_modules = (OWN_FRAMES,) get_sensitivity_map_operator(wrapped_smaps; threaded = false)
    @test_call target_modules = (OWN_FRAMES,) get_subsampling_operator(rand(ComplexF32, count(mask)), (nx, ny), mask)
    @test_call target_modules = (OWN_FRAMES,) get_encoding_operator(cart_info; threaded = false)
    @test_call target_modules = (OWN_FRAMES,) get_encoding_operator(noncart_info; threaded = false)
    @test_call target_modules = (OWN_FRAMES,) calculate(L2Image(0.1), img; threaded = false)
    @test_call target_modules = (OWN_FRAMES,) build_model(Eye(img), img, L2Image(0.1); threaded = false)
    @test_call target_modules = (OWN_FRAMES,) create_sampling_pattern(UniformRandomSampling(2.0; center_fraction = 0.1), (nx, ny))
    @test_call target_modules = (OWN_FRAMES,) to_displayable_mask((:, trues(ny)), (nx, ny))
    @test_call target_modules = (OWN_FRAMES,) coil_sensitivities((nx, ny), nc)
    @test_call target_modules = (OWN_FRAMES,) simulate_acquisition(img, AcquisitionInfo(nothing; is3D = false, image_size = (nx, ny), sensitivity_maps = smaps); inverse_crime_check = false, keep_sensitivity_maps = true)
    @test_call target_modules = (OWN_FRAMES,) ReconstructionConfig(; verbosity = Silent())
    @test_call target_modules = (OWN_FRAMES,) DirectReconstruction()
    @test_call target_modules = (OWN_FRAMES,) IterativeReconstruction(L2Image(0.01))
    @test_call target_modules = (OWN_FRAMES,) reconstruct(cart_info, IterativeReconstruction(L2Image(0.01); maxit = 2); threaded = false, verbosity = Silent())
    @test_call target_modules = (OWN_FRAMES,) reconstruct(cart_info; threaded = false, verbosity = Silent())
    @test_call target_modules = (OWN_FRAMES,) SequentialExecutor()
    @test_call target_modules = (OWN_FRAMES,) MultiThreadingExecutor()
    @test_call target_modules = (OWN_FRAMES,) BartScaling()
    @test_call target_modules = (OWN_FRAMES,) MeasurementBasedScaling()
    @test_call target_modules = (OWN_FRAMES,) NoScaling()
    @test_call target_modules = (OWN_FRAMES,) QuantileScaling(0.95)
    @test_call target_modules = (OWN_FRAMES,) KSpaceNormScaling(10)
end

@testitem "Benchmark case catalog smoke test" tags = [:quality, :slow] begin
    using Ristretto

    # The case catalog and Ristretto's reconstruction of each method, at the reduced size, one method per
    # case family: this guards against the harness (benchmark/run.jl) and the comparison suite
    # (RistrettoBenchmarking) breaking on an API change, without paying for a benchmark run.
    include(joinpath(pkgdir(Ristretto), "benchmark", "utils", "bench_utils.jl"))
    const BU = BenchUtils
    withenv("RISTRETTO_BENCH_SMALL" => "1", "RISTRETTO_BENCH_REAL_DATA" => "0") do
        for (id, method) in (
                ("shepp_logan_2d_1ch_cartesian", :tv),
                ("shepp_logan_2d_8ch_cartesian", :cgsense),
                ("shepp_logan_2d_8ch_radial", :gridding),
                ("shepp_logan_multislice_8ch_cartesian", :adjoint),
                ("shepp_logan_3d_8ch_cartesian", :adjoint),
                ("torso_cine_8ch_cartesian", :lowrank),
                ("torso_cine_8ch_radial", :gridding),
            )
            c = BU.get_case(id)
            @test method in BU.applicable_methods(c)
            tmin, tmed, x = BU.time_run(BU.ristretto_reconstructor(c, method; maxit = 2); warmup = 0, runs = 1)
            @test tmin > 0
            @test size(parent(x)) == size(c.reference)
            @test isfinite(BU.mag_nrmse(Array(parent(x)), c.reference))
        end
    end
end

@testitem "generic axes" tags = [:quality] begin
    # Every array of a reconstruction is indexed from 1, so each entry point that takes an array
    # refuses offset axes with a message naming the argument. A view keeps 1-based axes and must
    # give the result of the array it shows.
    using Ristretto
    using OffsetArrays
    using Random

    off(a) = OffsetArray(a, ntuple(_ -> -2, ndims(a)))
    # A view of a larger array holding the same values as a.
    function viewof(a)
        big = zeros(eltype(a), size(a) .+ 2)
        big[map(n -> 2:(n + 1), size(a))...] .= a
        return view(big, map(n -> 2:(n + 1), size(a))...)
    end
    msg = "must be indexed from 1"

    rng = Xoshiro(1)
    img = randn(rng, ComplexF64, 16, 16)
    k4 = randn(rng, ComplexF64, 16, 16, 4)
    maps = ComplexF64.(coil_sensitivities((16, 16), 4))
    noise = randn(rng, ComplexF64, 200, 4)
    Ψ = estimate_noise_covariance(noise)
    C = coil_compression_matrix(k4, 2)
    dcf = rand(rng, Float64, 40, 8)
    mag = abs.(img)

    @testset "offset axes are refused" begin
        @test_throws msg estimate_noise_covariance(off(noise))
        @test_throws msg prewhiten(off(k4), Ψ)
        @test_throws msg prewhiten(k4, off(Ψ))
        @test_throws msg coil_compression_matrix(off(k4), 2)
        @test_throws msg compress_coils(off(k4), 2)
        @test_throws msg compress_coils(off(k4), C)
        @test_throws msg compress_coils(k4, off(C))
        @test_throws msg estimate_sensitivities(off(k4))
        @test_throws msg normalize_sensitivity_maps(off(maps))
        @test_throws msg correct_dcf_edges(off(dcf))
        @test_throws msg estimate_snr(off(mag))
        @test_throws msg snr_masks(off(mag))
        @test_throws msg add_noise(off(k4); noise_std = 0.1)
        acq = AcquisitionInfo(nothing; image_size = (16, 16), is3D = false, sensitivity_maps = maps)
        @test_throws msg simulate_acquisition(off(img), acq; inverse_crime_check = false)
        mask = [isodd(i) for i in 1:16]
        @test_throws msg to_displayable_mask((:, off(mask)), (16, 16))
        @test_throws msg PartitionedArray([k4, off(k4)]; ragged_dim = 2)
        for reg in (L1Image(0.1), TotalVariation(0.1), L1Wavelet(0.1))
            @test_throws msg Ristretto.calculate(reg, off(real.(img)))
        end
    end

    @testset "views give the result of the array" begin
        @test estimate_noise_covariance(viewof(noise)) ≈ Ψ
        @test prewhiten(viewof(k4), Ψ) ≈ prewhiten(k4, Ψ)
        @test coil_compression_matrix(viewof(k4), 2) ≈ C
        @test compress_coils(viewof(k4), C) ≈ compress_coils(k4, C)
        @test estimate_sensitivities(viewof(k4)) ≈ estimate_sensitivities(k4)
        @test normalize_sensitivity_maps(viewof(maps)) ≈ normalize_sensitivity_maps(maps)
        @test correct_dcf_edges(viewof(dcf)) ≈ correct_dcf_edges(dcf)
        @test estimate_snr(viewof(mag)) ≈ estimate_snr(mag)
        @test snr_masks(viewof(mag)) == snr_masks(mag)
        @test add_noise(viewof(k4); noise_std = 0.1, rng = Xoshiro(3)) ≈ add_noise(k4; noise_std = 0.1, rng = Xoshiro(3))
        for reg in (L1Image(0.1), TotalVariation(0.1), L1Wavelet(0.1))
            @test Ristretto.calculate(reg, viewof(real.(img))) ≈ Ristretto.calculate(reg, real.(img))
        end
    end
end
