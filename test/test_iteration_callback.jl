using TestItems

@testitem "on_iteration fires once per iteration" tags = [:reconstruction, :minimizer] setup = [IterationCallbackSetup] begin
    acq, _ = square_acquisition()

    calls = NamedTuple[]
    method = IterativeReconstruction(
        L1Image(0.01); algorithm = FISTA(), maxit = 7, reltol = 0,
        on_iteration = info -> push!(calls, info),
    )
    x̂ = reconstruct(acq, method; verbosity = Silent())

    @test length(calls) == 7
    @test [c.iteration for c in calls] == 1:7
    # The last iterate the callback sees is the image `reconstruct` returns, in the same units.
    @test calls[end].x ≈ x̂
    @test issorted([c.elapsed_ns for c in calls])
    @test all(c -> !haskey(c, :slice), calls)
end

@testitem "on_iteration stops early with the solve" tags = [:reconstruction, :minimizer] setup = [IterationCallbackSetup] begin
    acq, _ = square_acquisition()

    counter = Ref(0)
    method = IterativeReconstruction(
        L1Image(0.01); algorithm = FISTA(), maxit = 50, reltol = 1.0e-1,
        on_iteration = _ -> (counter[] += 1),
    )
    reconstruct(acq, method; verbosity = Silent())

    @test 0 < counter[] < 50
end

@testmodule IterationCallbackCases begin
    using Test
    using Ristretto

    export check_iteration_callbacks

    # Each case is `(algorithm, regularization, fidelity, metric keys)`: a six-iteration solve must
    # hand the callback the image it returns and the metrics the algorithm reports.
    function check_iteration_callbacks(acq, cases)
        @testset "$(nameof(typeof(algorithm)))" for (algorithm, regs, fidelity, metric_keys) in cases
            trace = IterationTrace(x -> Float64(sum(abs2, x)))
            method = IterativeReconstruction(;
                regularization = regs, algorithm, fidelity, maxit = 6, reltol = 0,
                on_iteration = trace,
            )
            x̂ = reconstruct(acq, method; verbosity = Silent())

            @test !isempty(trace)
            @test trace.iterations == 1:length(trace)
            @test trace.values[end] ≈ Float64(sum(abs2, x̂))
            @test keys(trace.metrics[1]) == metric_keys
            @test all(isfinite, values(trace.metrics[1]))
        end
        return nothing
    end
end

@testitem "on_iteration works for every default algorithm: Krylov" tags = [:reconstruction, :minimizer] setup = [IterationCallbackSetup, IterationCallbackCases] begin
    acq, _ = square_acquisition()
    check_iteration_callbacks(
        acq, (
            (CG(), (), L2Loss(), (:residual_norm,)),
            (CGNR(), (), L2Loss(), (:residual_norm,)),
        )
    )
end

@testitem "on_iteration works for every default algorithm: proximal gradient, ADMM and DouglasRachford" tags = [:reconstruction, :minimizer, :admm] setup = [IterationCallbackSetup, IterationCallbackCases] begin
    acq, _ = square_acquisition()
    # `DouglasRachford` cannot parse a least-squares fidelity plus an L1 term, so it gets the
    # prox-able fidelity it is actually chosen for; everything else runs the same problem.
    check_iteration_callbacks(
        acq, (
            (
                FISTA(), (L1Image(0.01),), L2Loss(),
                (:objective, :smooth_value, :nonsmooth_value, :stepsize, :fixed_point_residual),
            ),
            (
                ISTA(), (L1Image(0.01),), L2Loss(),
                (:objective, :smooth_value, :nonsmooth_value, :stepsize, :fixed_point_residual),
            ),
            (ADMM(), (L1Image(0.01),), L2Loss(), (:primal_residual, :dual_residual, :iterate_change)),
            (
                DouglasRachford(), (L1Image(0.01),), HardConsistency(),
                (:objective, :smooth_value, :nonsmooth_value, :fixed_point_residual),
            ),
        )
    )
end

@testitem "on_iteration works for every default algorithm: primal-dual and smooth" tags = [:reconstruction, :minimizer] setup = [IterationCallbackSetup, IterationCallbackCases] begin
    acq, _ = square_acquisition()
    check_iteration_callbacks(
        acq, (
            # A primal-dual solver's `solution` is the pair `(x, y)`; the callback gets `x`.
            (ChambollePock(), (TotalVariation(0.01; dims = 2),), L2Loss(), (:primal_change, :dual_change)),
            (VuCondat(), (TotalVariation(0.01; dims = 2),), L2Loss(), ()),
            (NCG(), (EdgePreservingRoughness(0.01; dims = 2),), L2Loss(), (:objective, :stepsize, :gradient_norm)),
            (LBFGS(), (EdgePreservingRoughness(0.01; dims = 2),), L2Loss(), (:objective, :stepsize, :gradient_norm)),
        )
    )
end

@testitem "on_iteration under task splitting tags every slice" tags = [:reconstruction, :minimizer, :integration, :task_splitting] setup = [IterationCallbackSetup] begin
    acq = multislice_acquisition()

    @testset "$(nameof(typeof(executor)))" for executor in
        (Ristretto.SequentialExecutor(), Ristretto.MultiThreadingExecutor())
        trace = IterationTrace(x -> Float64(sum(abs2, x)))
        method = IterativeReconstruction(
            L2Image(0.01); algorithm = FISTA(), maxit = 5, reltol = 0, on_iteration = trace,
        )
        img = reconstruct(acq, method; task_executor = executor, verbosity = Silent())
        @test typeof(img) == ReconImage{ComplexF32, 3, Array{ComplexF32, 3}, Nothing}
        @test size(img) == (16, 16, 4)

        # 4 slabs x 5 iterations, each entry naming the slab it came from. Order is up to the
        # executor, so only the per-slice counts are asserted.
        @test length(trace) == 20
        @test length(trace.slices) == 20
        @test length(unique(trace.slices)) == 4
        @test all(s -> count(==(s), trace.slices) == 5, unique(trace.slices))
    end
end

@testitem "on_iteration on the component path yields a ReconImage with components" tags = [:reconstruction, :minimizer, :components, :recon_image] setup = [IterationCallbackSetup] begin
    acq, _ = square_acquisition()

    trace = IterationTrace()
    method = IterativeReconstruction(
        Component(:sparse, L1Image(0.01)), Component(:smooth, L2Image(0.01));
        algorithm = FISTA(), maxit = 4, reltol = 0, on_iteration = trace,
    )
    img = reconstruct(acq, method; verbosity = Silent())

    @test length(trace) == 4
    @test all(v -> v isa ReconImage && haskey(components(v), :sparse), trace.values)
    @test propertynames(trace.values[end]) == propertynames(img)
    @test total_image(trace.values[end]) ≈ total_image(img)
    @test trace.values[end].sparse ≈ img.sparse
end

@testitem "on_iteration sees the image, not TGV's auxiliary variable" tags = [:reconstruction, :minimizer] setup = [IterationCallbackSetup] begin
    using NamedDims

    # TotalGeneralizedVariation solves for the image and a vector field together, so the
    # solver's iterate spans both; the callback must still receive only the image.
    acq, x_true = square_acquisition()
    trace = IterationTrace()
    method = IterativeReconstruction(
        TotalGeneralizedVariation(0.01; dims = 2); algorithm = ADMM(), maxit = 4, reltol = 0, on_iteration = trace,
    )
    img = reconstruct(acq, method; verbosity = Silent())
    @test length(trace) == 4
    @test size(trace.values[end]) == size(img)
    @test trace.values[end] ≈ img

    # With named dimensions the iterate is wrapped in the image's names; the auxiliary field is not
    # part of it, so the names fit.
    named = simulate_acquisition(
        NamedDimsArray{(:x, :y)}(x_true), CartesianAcquisitionInfo(; is3D = false, image_size = size(x_true)); inverse_crime_check = false, keep_sensitivity_maps = true
    )
    trace = IterationTrace()
    img = reconstruct(named, IterativeReconstruction(TotalGeneralizedVariation(0.01; dims = 2); algorithm = ADMM(), maxit = 4, reltol = 0, on_iteration = trace); verbosity = Silent())
    @test dimnames(trace.values[end]) == dimnames(img)
    @test parent(trace.values[end]) ≈ parent(img)
end

@testitem "on_iteration leaves Verbose output intact" tags = [:reconstruction, :minimizer] setup = [IterationCallbackSetup] begin
    acq, _ = square_acquisition()

    lines = String[]
    trace = IterationTrace()
    method = IterativeReconstruction(
        L1Image(0.01); algorithm = FISTA(), maxit = 6, reltol = 0, on_iteration = trace,
    )
    reconstruct(
        acq, method;
        verbosity = Verbose(; printfunc = (args...) -> push!(lines, string(args...)), freq = 2),
    )

    @test length(trace) == 6
    @test !isempty(lines)
    # The solver's own periodic table is still printed, at the requested frequency.
    @test count(l -> occursin("|", l), lines) >= 3
end

@testitem "on_iteration belongs to the method, not the config" tags = [:reconstruction, :minimizer] setup = [IterationCallbackSetup] begin
    acq, _ = square_acquisition()

    err = try
        reconstruct(acq, IterativeReconstruction(L1Image(0.01)); on_iteration = _ -> nothing)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("IterativeReconstruction", err.msg)
end

@testitem "IterationTrace collects, narrows and resets" tags = [:reconstruction, :minimizer] setup = [IterationCallbackSetup] begin
    trace = IterationTrace(x -> sum(x))

    @test isempty(trace)
    @test occursin("0 iterations", sprint(show, trace))

    for k in 1:3
        trace((; iteration = k, x = fill(Float64(k), 2), elapsed_ns = UInt64(k * 1000), objective = 1.0 / k))
    end

    @test length(trace) == 3
    @test trace.iterations == [1, 2, 3]
    # The reduction returns a scalar, so the collected column is a concrete vector, ready to plot.
    @test trace.values isa Vector{Float64}
    @test trace.values == [2.0, 4.0, 6.0]
    @test trace.times ≈ [1.0e-6, 2.0e-6, 3.0e-6]
    @test [m.objective for m in trace.metrics] == [1.0, 0.5, 1 / 3]
    @test isempty(trace.slices)

    empty!(trace)
    @test isempty(trace)
    @test isempty(trace.metrics)
end

@testitem "IterationTrace is safe to call from several tasks" tags = [:reconstruction, :minimizer] setup = [IterationCallbackSetup] begin
    trace = IterationTrace(x -> Float64(sum(x)))
    n = 200

    @sync for t in 1:4
        Threads.@spawn for k in 1:n
            trace((; iteration = k, x = [1.0], elapsed_ns = UInt64(k), slice = "[:, :, $t]"))
        end
    end

    @test length(trace) == 4n
    @test length(trace.slices) == 4n
    @test all(t -> count(==("[:, :, $t]"), trace.slices) == n, 1:4)
    @test trace.values == fill(1.0, 4n)
end

@testitem "on_iteration reports the smooth value from the residual" tags = [:reconstruction, :minimizer] begin
    using Test
    using Ristretto
    using Random: Xoshiro
    using GeometricMedicalPhantoms

    nx, ny, nc = 32, 32, 4
    img = create_shepp_logan_phantom(nx, ny, :axial; ti = MRISheppLoganIntensities(), eltype = ComplexF32)
    pattern = create_sampling_pattern(UniformRandomSampling(3.0; center_fraction = 0.1), (nx, ny); rng = Xoshiro(1))
    acq = AcquisitionInfo(; is3D = false, sensitivity_maps = coil_sensitivities((nx, ny), nc), subsampling = pattern)
    data = simulate_acquisition(img, acq; inverse_crime_check = false, keep_sensitivity_maps = true)

    # The least-squares term is folded into its normal operator, whose `gradient!` returns the
    # value of an expanded quadratic: in Float32 near the solution that value is rounding noise
    # and goes negative on this problem. The reported value is evaluated from the residual, a sum
    # of squares, and the objective is its sum with the nonsmooth part.
    for algorithm in (FISTA(), POGM())
        calls = NamedTuple[]
        reconstruct(
            data, IterativeReconstruction(L2Image(1.0e-4); algorithm, maxit = 1000, reltol = 0, on_iteration = info -> push!(calls, info));
            verbosity = Silent(),
        )
        @test all(c -> c.smooth_value >= 0, calls)
        @test all(c -> c.objective ≈ c.smooth_value + c.nonsmooth_value, calls)
    end
end
