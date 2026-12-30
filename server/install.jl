# Installs the packages of the server and compiles them:
#   julia server/install.jl
# The compiled code is specific to the depot in JULIA_DEPOT_PATH and the processors in JULIA_CPU_TARGET.
const TRACE = joinpath(@__DIR__, "precompile_statements.jl")

function julia(args...; threads = 1)
    executable = joinpath(Sys.BINDIR, Base.julia_exename())
    command = `$executable --startup-file=no --project=$(@__DIR__) --threads=$threads $args`
    return run(addenv(command, "JULIA_PKG_PRECOMPILE_AUTO" => "0", "JULIA_LOAD_PATH" => nothing))
end

# Must exist when the server is first compiled, for the second time to notice its change.
write(TRACE, "")
julia("-e", "using Pkg; Pkg.instantiate(); Pkg.precompile(; strict = true)")
statements = tempname()
julia("--trace-compile=$statements", joinpath(@__DIR__, "trace_requests.jl"); threads = clamp(Sys.CPU_THREADS, 2, 8))
mv(statements, TRACE; force = true)
julia("-e", "using Pkg; Pkg.precompile(; strict = true); using RistrettoServer")
