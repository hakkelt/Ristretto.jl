# Requests a client is likely to send, so that the first ones do not wait for the compiler.
#
# Julia precompiles with one thread, but the types of the operators differ with several, and with the
# size of the image, because small problems are not split over threads. The
# installation (install.jl) therefore runs `trace_requests.jl` with several threads, which writes the signatures
# compiled there to `TRACE`, and precompiles this package again.

const TRACE = joinpath(@__DIR__, "..", "precompile_statements.jl")
isfile(TRACE) && include_dependency(TRACE)

"""
    exercise(send, n, coils)

Send the requests of the workload, on images of `n` × `n` voxels, with `send`, which maps the bytes of a
message to a response.
"""
function exercise(send, n, coils)
    value(kind; entries...) = Dict{String, Any}("kind" => kind, (string(k) => v for (k, v) in entries)...)
    array(i) = value("array"; index = i)
    tuple_of(items...) = value("tuple"; items = collect(Any, items))
    call(name, args...; kwargs...) =
        value("call"; name, args = collect(Any, args), kwargs = Dict{String, Any}(string(k) => v for (k, v) in kwargs))
    function post(content, arrays)
        response = send(write_message(content, arrays))
        response.status == 200 || error(String(response.body))
        return read_message(response.body)
    end
    rng = Xoshiro(1)
    maps = NamedDimsArray{(:x, :y, :coil)}(coil_sensitivities((n, n), coils))
    mask = [isodd(i) || abs(i - n ÷ 2) < 4 for i in 1:n]
    cartesian = Any[NamedDimsArray{(:kx, :ky, :coil)}(randn(rng, ComplexF32, n, count(mask), coils)), maps, mask]
    radial = Any[NamedDimsArray{(:sample, :spoke, :coil)}(randn(rng, ComplexF32, 2n, 16, coils)), maps, radial_trajectory(2n, 16)]
    size = tuple_of(n, n)
    acquisitions = (
        call("AcquisitionInfo", array(0); sensitivity_maps = array(1), subsampling = tuple_of(value("colon"), array(2)), image_size = size) => cartesian,
        call("AcquisitionInfo", array(0); sensitivity_maps = array(1), trajectory = array(2), image_size = size) => radial,
    )
    post(call("coil_sensitivities", size, coils), [])
    for (acquisition, arrays) in acquisitions
        post(acquisition, arrays)
        post(call("reconstruct", acquisition), arrays)
        for term in ("L1Wavelet", "TotalVariation", "TotalGeneralizedVariation", "L2Image")
            post(call("reconstruct", acquisition, call("IterativeReconstruction", call(term, 1.0); maxit = 2)), arrays)
        end
    end
    return
end

PrecompileTools.@compile_workload begin
    app = App("")
    exercise(message -> evaluate_request(app, HTTP.Request("POST", "/v1/evaluate", [], message)), 32, 2)
end

"""
    precompile_traced(file, traced, mod)

Compile the signatures in `file` for the package `mod` that is being precompiled. They are evaluated
in the empty module `traced`, which receives the names of the loaded packages.
"""
function precompile_traced(file, traced, mod)
    for m in (values(Base.loaded_modules)..., mod)
        isdefined(traced, nameof(m)) || Core.eval(traced, :(const $(nameof(m)) = $m))
    end
    for line in eachline(file)
        try
            Core.eval(traced, Meta.parse(line))
        catch e
            # A signature may name a type that exists only in the traced process.
            e isa UndefVarError || rethrow()
        end
    end
    return
end

module Traced end
isfile(TRACE) && precompile_traced(TRACE, Traced, @__MODULE__)
