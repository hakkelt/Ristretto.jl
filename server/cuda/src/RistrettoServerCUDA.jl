"""
The server of `RistrettoServer` with every reconstruction on an NVIDIA GPU.
"""
module RistrettoServerCUDA

using CUDA: CUDA, CuArray
using PrecompileTools: PrecompileTools
using RistrettoServer: RistrettoServer

settings() = (; device = CuArray, device_name = CUDA.name(CUDA.device()))

"Run the server; see `RistrettoServer.main`. Throws an error that names what is missing without a usable GPU."
function main()
    CUDA.functional(true)
    return RistrettoServer.main(; settings()...)
end

# Without a GPU, as on many machines that build a container, the first requests are compiled on arrival.
PrecompileTools.@compile_workload begin
    if CUDA.functional()
        app = RistrettoServer.App(""; settings()...)
        send(message) = RistrettoServer.evaluate_request(app, RistrettoServer.HTTP.Request("POST", "/v1/evaluate", [], message))
        RistrettoServer.exercise(send, 64, 4)
    end
end

end
