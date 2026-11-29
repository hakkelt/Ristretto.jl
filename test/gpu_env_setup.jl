@testmodule GpuEnvSetup begin
    using Pkg

    # Activating the GPU environment is expensive, so it lives here rather than in
    # `TestUtils`: TestItemRunner evaluates setup modules lazily, only for testitems that
    # survive the filter, so a run that selects no `:gpu` testitem never pays for it.
    #
    # `runtests.jl` sets `ABSTRACTOPERATORS_TEST_GPU` from the filter *before* any setup
    # module is evaluated. Seeing "false" here means a testitem that is not tagged `:gpu`
    # pulled in this setup module — a tagging bug worth surfacing loudly.
    if get(ENV, "ABSTRACTOPERATORS_TEST_GPU", "true") == "false"
        error(
            "GpuEnvSetup was evaluated although the current test filter selected no " *
                ":gpu testitem. A testitem that uses GpuEnvSetup is missing the :gpu tag."
        )
    end

    using GPUEnv
    GPUEnv.activate(; persist = true)

    # FFTW/DCT-specific: only the "DCT/IDCT (GPU)" testitem consumes this. AcceleratedDCTs
    # requires KernelAbstractions 0.9, so it cannot be installed next to a backend that runs on
    # KernelAbstractions 0.10 (CUDA.jl 6.5, JLArrays 0.5); the DCT item then has nothing to test.
    accelerated_dcts_installable = VERSION >= v"1.11"
    if accelerated_dcts_installable && Base.find_package("AcceleratedDCTs") === nothing
        try
            Pkg.add(name = "AcceleratedDCTs", version = "0.4")
        catch err
            err isa Pkg.Resolve.ResolverError || rethrow()
            @warn "AcceleratedDCTs cannot be installed in this environment; the GPU DCT is not tested" exception = err
            global accelerated_dcts_installable = false
        end
    end

end  # @testmodule GpuEnvSetup
