"""
The server of `RistrettoServer` with every reconstruction on an NVIDIA GPU.
"""
module RistrettoServerCUDA

using CUDA: CUDA, CuArray
using PrecompileTools: PrecompileTools
using RistrettoServer: RistrettoServer

settings() = (; device = CuArray, device_name = CUDA.name(CUDA.device()))

"Run the server; see `RistrettoServer.main`. Throws an error that names what is missing without a usable GPU."
main() = on_gpu(RistrettoServer.main)

"Run the server for MRD streams; see `RistrettoServer.main_mrd`."
main_mrd() = on_gpu(RistrettoServer.main_mrd)

function on_gpu(run_server)
    CUDA.functional(true)
    return run_server(; settings()...)
end

# Without a GPU, as on many machines that build a container, the first requests are compiled on arrival.
PrecompileTools.@compile_workload begin
    if CUDA.functional()
        app = RistrettoServer.App(""; settings()...)
        send(message) = RistrettoServer.evaluate_request(app, RistrettoServer.HTTP.Request("POST", "/v1/evaluate", [], message))
        RistrettoServer.exercise(send, 64, 4)
        RistrettoServer.exercise_mrd(scan -> RistrettoServer.serve_scan_bytes(scan; device = CuArray), 64, 4)
    end
end

end
