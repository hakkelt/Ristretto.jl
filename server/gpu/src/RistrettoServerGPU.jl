"""
The server of `RistrettoServer` with every reconstruction on a GPU.

This package lacks a dependency on the package for the GPU: `server/install.jl` copies it to
`server/gpu-installed` and adds the one for the vendor there.
"""
module RistrettoServerGPU

using PrecompileTools: PrecompileTools
using RistrettoServer: RistrettoServer

const BACKEND = only(filter(name -> !isnothing(Base.identify_package(@__MODULE__, name)), ["CUDA", "AMDGPU", "Metal", "oneAPI"]))

if BACKEND == "CUDA"
    using CUDA: CUDA, CuArray as DeviceArray
    usable() = CUDA.functional()
    device_name() = CUDA.name(CUDA.device())
elseif BACKEND == "AMDGPU"
    using AMDGPU: AMDGPU, ROCArray as DeviceArray
    function usable()
        # This only tells whether the libraries are there.
        AMDGPU.functional() || return false
        try
            return AMDGPU.HIP.ndevices() > 0
        catch e
            e isa AMDGPU.HIP.HIPError || rethrow()
            return false
        end
    end
    device_name() = AMDGPU.HIP.name(AMDGPU.device())
elseif BACKEND == "Metal"
    using Metal: Metal, MtlArray as DeviceArray
    usable() = Metal.functional()
    device_name() = String(Metal.device().name)
else
    using oneAPI: oneAPI, oneArray as DeviceArray
    usable() = oneAPI.functional()
    device_name() = oneAPI.oneL0.properties(oneAPI.device()).name
end

"Run the server; see `RistrettoServer.main`. Throws an error without a usable GPU."
main() = on_gpu(RistrettoServer.main)

"Run the server for MRD streams; see `RistrettoServer.main_mrd`."
main_mrd() = on_gpu(RistrettoServer.main_mrd)

function on_gpu(run_server)
    if !usable()
        BACKEND == "CUDA" && CUDA.functional(true)     # throws an error with the reason
        error("$BACKEND.jl finds no usable GPU")
    end
    return run_server(; device = DeviceArray, device_name = device_name())
end

# Without a GPU, as on many machines that build a container, the first requests are compiled on arrival.
PrecompileTools.@compile_workload begin
    if usable()
        app = RistrettoServer.App(""; device = DeviceArray, device_name = device_name())
        send(message) = RistrettoServer.evaluate_request(app, RistrettoServer.HTTP.Request("POST", "/v1/evaluate", [], message))
        RistrettoServer.exercise(send, 64, 4)
        RistrettoServer.exercise_mrd(scan -> RistrettoServer.serve_scan_bytes(scan; device = DeviceArray), 64, 4)
    end
end

end
