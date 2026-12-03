using TestItems

@testitem "Verbosity: an uninterpretable value and the per-slice mode" tags = [:reconstruction] begin
    using Test
    using Ristretto

    @test_throws "Cannot interpret 3 as a Verbosity" Ristretto.as_verbosity(3)
    @test_throws "Cannot interpret \"loud\" as a Verbosity" Ristretto.as_verbosity("loud")

    # A slice of a split run prefixes its solver lines with the slice id and drops its own phase
    # messages; every other mode is silent inside a slice.
    lines = String[]
    v = Verbose(; printfunc = (s...) -> push!(lines, string(s...)), freq = 5, timing = true)
    sv = Ristretto.slice_verbosity(v, "z=2"; freq = 3)
    @test sv isa Verbose
    @test sv.freq == 3
    @test !sv.timing
    sv.printfunc("iteration 1")
    @test lines == ["[z=2] iteration 1"]
    @test Ristretto.slice_verbosity(ProgressBar(), "z=2") isa Silent
end

@testitem "Serial BLAS threshold from the environment" tags = [:reconstruction, :threading] begin
    using Test
    using Ristretto

    original = Ristretto.serial_blas_threshold_bytes()
    try
        for bad in ("abc", "-5")
            withenv("RISTRETTO_SERIAL_BLAS_THRESHOLD_BYTES" => bad) do
                @test_logs (:warn, r"malformed") Ristretto._init_serial_blas_threshold!()
            end
            @test Ristretto.serial_blas_threshold_bytes() == original
        end
        withenv("RISTRETTO_SERIAL_BLAS_THRESHOLD_BYTES" => " 4096 ") do
            @test_logs Ristretto._init_serial_blas_threshold!()
        end
        @test Ristretto.serial_blas_threshold_bytes() == 4096
        # Without the variable the threshold is left alone.
        withenv("RISTRETTO_SERIAL_BLAS_THRESHOLD_BYTES" => nothing) do
            Ristretto._init_serial_blas_threshold!()
        end
        @test Ristretto.serial_blas_threshold_bytes() == 4096
    finally
        Ristretto.set_serial_blas_threshold_bytes!(original)
    end
    @test Ristretto.serial_blas_threshold_bytes() == original
end

@testitem "Step timing: durations, lock conflicts and compilation" tags = [:reconstruction] begin
    using Test
    using Ristretto

    g = Base.gc_num()
    no_gc = Base.GC_Diff(g, g)
    stats(; kwargs...) = (;
        time = 2.0, bytes = 0, gctime = 0.0, gcstats = no_gc,
        lock_conflicts = 0, compile_time = 0.0, recompile_time = 0.0, kwargs...,
    )

    s = Ristretto.format_stats(stats(; lock_conflicts = 3, compile_time = 0.5, recompile_time = 0.1))
    @test occursin("3 lock conflicts", s)
    @test occursin("25.0% compilation time", s)
    @test occursin("20.0% of which was recompilation", s)
    s = Ristretto.format_stats(stats(; lock_conflicts = 1))
    @test occursin("1 lock conflict", s) && !occursin("conflicts", s)
    @test !occursin("(", Ristretto.format_stats(stats()))

    t = Ristretto.format_time(2 * 3600 + 3 * 60 + 4.5)
    @test occursin("2 h", t) && occursin("3 min", t) && occursin("4.5 s", t)
    @test occursin("2 min", Ristretto.format_time(125.0))
    @test occursin("µs", Ristretto.format_time(5.0e-4))
end

@testitem "Step timing: a long step is announced before it finishes" tags = [:reconstruction] begin
    using Test
    using Ristretto

    lines = String[]
    config = ReconstructionConfig(; verbosity = Verbose(; printfunc = (s...) -> push!(lines, string(s...)), timing = true))
    # The announcement comes from a timer after one second; the step waits for it.
    Ristretto.@step "Waiting step" config begin
        deadline = time() + 60
        while !any(startswith("Starting"), lines) && time() < deadline
            sleep(0.05)
        end
    end
    Ristretto.@step "Quick step" config nothing
    @test lines[1] == "Starting waiting step..."
    @test startswith(lines[2], "Finished waiting step in")
    @test startswith(lines[3], "Quick step: ")
    @test length(lines) == 3

    # The step's own error reaches the caller, not the task that ran it.
    @test_throws "step failed" Ristretto.@step "Failing step" config error("step failed")
end

@testitem "Task splitting over several batch dimensions" tags = [:reconstruction, :task_splitting] begin
    using Test
    using Ristretto
    using Ristretto: CartesianAcquisitionInfo
    using NamedDims

    acq = CartesianAcquisitionInfo(NamedDimsArray{(:kx, :ky, :z, :echo)}(rand(ComplexF32, 8, 8, 2, 3)); is3D = false)
    plan = Ristretto.get_task_splitting_plan(acq, IterativeReconstruction(L1Image(0.1)), ReconstructionConfig(; verbosity = Silent()))
    @test length(plan) == 6
    printed = repr(plan)
    @test occursin("TaskSplittingPlan", printed)
    @test occursin("_2_", printed) && occursin("_3_", printed)

    lines = String[]
    config = ReconstructionConfig(; verbosity = Verbose(; printfunc = (s...) -> push!(lines, string(s...))))
    Ristretto.maybe_print_task_splitting_info(plan, config)
    @test only(lines) == "Splitting task over dimensions (3, 4) with sizes (2, 3)"
end
