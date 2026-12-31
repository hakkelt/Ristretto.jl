# Installs the packages of the server and compiles them:
#   julia server/install.jl [cuda]
# With `cuda`, the packages for NVIDIA GPUs are added; server/cuda/main.jl then runs the server on one.
# The compiled code is specific to the depot in JULIA_DEPOT_PATH and the processors in JULIA_CPU_TARGET.
const TRACE = joinpath(@__DIR__, "precompile_statements.jl")

function julia(args...; threads = 1, project = @__DIR__)
    executable = joinpath(Sys.BINDIR, Base.julia_exename())
    command = `$executable --startup-file=no --project=$project --threads=$threads $args`
    # The error that `run` throws would show the values of all environment variables.
    process = run(ignorestatus(addenv(command, "JULIA_PKG_PRECOMPILE_AUTO" => "0", "JULIA_LOAD_PATH" => nothing)))
    success(process) || exit(1)
    return
end

all(==("cuda"), ARGS) || error("unknown arguments: $(join(ARGS, " ")); the only one is cuda")

# Must exist when the server is first compiled, for the second time to notice its change.
write(TRACE, "")
# A new depot has no registry to resolve with. An earlier installation can have left a manifest that is
# older than the project file.
julia("-e", "using Pkg; isempty(Pkg.Registry.reachable_registries()) && Pkg.Registry.add(); Pkg.resolve(); Pkg.instantiate()")
julia("-e", "using Pkg; Pkg.precompile(; strict = true)")
statements = tempname()
julia("--trace-compile=$statements", joinpath(@__DIR__, "trace_requests.jl"); threads = clamp(Sys.CPU_THREADS, 2, 8))
mv(statements, TRACE; force = true)
julia("-e", "using Pkg; Pkg.precompile(; strict = true); using RistrettoServer")

if "cuda" in ARGS
    project = joinpath(@__DIR__, "cuda")
    julia("-e", "using Pkg; Pkg.resolve(); Pkg.instantiate()"; project)
    # CUDA.jl chooses its libraries by the driver. Without one, as when a container is built, the choice
    # is CUDA 12.8, which the drivers from version 525 on can run.
    julia("-e", "using CUDA; CUDA.functional() || CUDA.set_runtime_version!(v\"12.8\")"; project)
    julia("-e", "using Pkg; Pkg.instantiate(); Pkg.precompile(; strict = true); using RistrettoServerCUDA"; project)
end
