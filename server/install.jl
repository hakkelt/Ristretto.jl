# Installs the packages of the server and compiles them:
#   julia server/install.jl [GPU]
# GPU adds support for the GPUs of one vendor: it copies server/gpu to
# server/gpu-installed, whose main.jl runs the server on one. It is one of
#   cuda         NVIDIA
#   amdgpu       AMD; amdgpu:gfx942 for GPUs of this architecture, where the installing computer has none
#   metal        Apple
#   oneapi       Intel
#   auto         the one of this computer
# The compiled code is specific to the depot in JULIA_DEPOT_PATH and the processors in JULIA_CPU_TARGET.
const TRACE = joinpath(@__DIR__, "precompile_statements.jl")
const GPU_PROJECT = joinpath(@__DIR__, "gpu-installed")
const GPU_PACKAGES = Dict("cuda" => "CUDA", "amdgpu" => "AMDGPU", "metal" => "Metal", "oneapi" => "oneAPI")

function julia(args...; threads = 1, project = @__DIR__, output = stdout)
    executable = joinpath(Sys.BINDIR, Base.julia_exename())
    command = `$executable --startup-file=no --project=$project --threads=$threads $args`
    # The error that `run` throws would show the values of all environment variables.
    command = addenv(command, "JULIA_PKG_PRECOMPILE_AUTO" => "0", "JULIA_LOAD_PATH" => nothing)
    process = run(pipeline(ignorestatus(command); stdout = output))
    success(process) || exit(1)
    return
end

function detect_gpu()
    output = IOBuffer()
    mktempdir() do project
        code = """
        using Pkg
        Pkg.add("GPUEnv"; io = stderr)
        using GPUEnv
        print(join(predict_backends(; include_cpu_backends = false, backends_to_test = [:CUDA, :AMDGPU, :Metal, :oneAPI]), " "))
        """
        julia("-e", code; project, output)
    end
    found = split(String(take!(output)))
    isempty(found) && error("found no GPU of NVIDIA, AMD, Apple or Intel on this computer")
    return lowercase(first(found))
end

length(ARGS) <= 1 || error("the only argument is the kind of GPU")
gpu, architecture = [split(isempty(ARGS) ? "" : only(ARGS), ':'; limit = 2); ""]
gpu in ("", "auto", keys(GPU_PACKAGES)...) && (isempty(architecture) || gpu == "amdgpu") ||
    error("unknown GPU $(only(ARGS)); use cuda, amdgpu, amdgpu:ARCHITECTURE, metal, oneapi or auto")
if gpu == "auto"
    gpu = detect_gpu()
    println("Adding support for the GPU of this computer: ", gpu)
end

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

if !isempty(gpu)
    package = GPU_PACKAGES[gpu]
    cp(joinpath(@__DIR__, "gpu"), GPU_PROJECT; force = true)
    julia("-e", "using Pkg; Pkg.add($(repr(package)))"; project = GPU_PROJECT)
    # The packages choose their libraries by the GPU, which is missing where a container is built.
    if gpu == "cuda"
        # CUDA 12.8 runs with the drivers from version 525 on.
        julia("-e", "using CUDA; CUDA.functional() || CUDA.set_runtime_version!(v\"12.8\")"; project = GPU_PROJECT)
    elseif gpu == "amdgpu"
        code = isempty(architecture) ?
            "AMDGPU.functional() || error(\"found no usable AMD GPU; for another computer, add the architecture of its GPU, as in amdgpu:gfx942\")" :
            "AMDGPU.set_rocm_version!(; arch = \"$architecture\")"
        julia("-e", "using AMDGPU; $code"; project = GPU_PROJECT)
    end
    julia("-e", "using Pkg; Pkg.instantiate(); Pkg.precompile(; strict = true); using RistrettoServerGPU"; project = GPU_PROJECT)
end
