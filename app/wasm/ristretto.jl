# Entry points of the WebAssembly module: memory for a request, and its evaluation. The request and the
# response are messages in the format of the server.
include("../src/RistrettoApp.jl")

const REQUEST = Ref(UInt8[])
const RESPONSE = Ref(UInt8[])

"Address of new memory for a request of `n` bytes."
Base.@ccallable function ristretto_request(n::Int64)::Int64
    REQUEST[] = Vector{UInt8}(undef, n)
    return Int64(pointer(REQUEST[]))
end
"Evaluate the request. Returns the size of the response, which is at `ristretto_response()`."
Base.@ccallable function ristretto_evaluate()::Int64
    RESPONSE[] = RistrettoApp.evaluate_message(REQUEST[], 1)
    return length(RESPONSE[])
end
Base.@ccallable ristretto_response()::Int64 = Int64(pointer(RESPONSE[]))
