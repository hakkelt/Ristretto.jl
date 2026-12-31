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

"""
    example_scan(n, coils; settings...)

The bytes an MRD client sends for a scan of noise with two slices of `n` × `n` voxels: a noise measurement
and every second line outside the center, with twofold oversampling of the readout.
"""
function example_scan(n, coils; settings...)
    rng = Xoshiro(1)
    io = IOBuffer()
    write_text(id, text) = write(io, htol(UInt16(id)), htol(UInt32(ncodeunits(text))), text)
    write_text(MRD_CONFIG_TEXT, JSON.json(settings))
    limit(m) = MRIBase.Limit(0, m - 1, m ÷ 2)
    parameters = Dict{String, Any}(
        "trajectory" => "cartesian", "encodedSize" => [2n, n, 1], "reconSize" => [n, n, 1],
        "encodedFOV" => [400.0, 200.0, 5.0], "reconFOV" => [200.0, 200.0, 5.0], "H1resonanceFrequency_Hz" => 127_000_000,
        "enc_lim_kspace_encoding_step_1" => limit(n), "enc_lim_kspace_encoding_step_2" => MRIBase.Limit(0, 0, 0),
        "enc_lim_slice" => MRIBase.Limit(0, 1, 0),
    )
    write_text(MRD_HEADER, string(MRIFiles.GeneralParametersToXML(parameters)))
    function write_profile(samples; flags = 0, line = 0, slice = 0)
        head = MRIBase.AcquisitionHeader(;
            flags, number_of_samples = samples, active_channels = coils, available_channels = coils, center_sample = n,
            read_dir = (1, 0, 0), phase_dir = (0, 1, 0), slice_dir = (0, 0, 1), position = (0, 0, 10slice),
            idx = MRIBase.EncodingCounters(; kspace_encode_step_1 = line, slice),
        )
        write(io, htol(UInt16(MRD_ACQUISITION)))
        write(io, head)
        return write(io, randn(rng, ComplexF32, samples, coils))
    end
    write_profile(256; flags = 1 << 18)     # ACQ_IS_NOISE_MEASUREMENT
    for slice in 0:1, line in 0:(n - 1)
        (iseven(line) || abs(line - n ÷ 2) < 12) && write_profile(2n; line, slice)
    end
    write(io, htol(UInt16(MRD_CLOSE)))
    return take!(io)
end

"""
    exercise_mrd(send, n, coils)

Send scans with each way of reconstruction with `send`, which maps the bytes of a scan to those of the answer.
"""
function exercise_mrd(send, n, coils)
    settings = ((; method = "rss"), (; method = "sense", coils = coils ÷ 2), (; method = "grappa"), (; method = "iterative", iterations = 2))
    for s in settings
        answer = IOBuffer(send(example_scan(n, coils; s...)))
        read_integer(answer, UInt16) == UInt16(MRD_IMAGE) || error("no image: ", String(read(answer)))
    end
    return
end

function serve_scan_bytes(bytes; kwargs...)
    output = IOBuffer()
    serve_scan(IOBuffer(bytes), output; kwargs...)
    return take!(output)
end

PrecompileTools.@compile_workload begin
    app = App("")
    exercise(message -> evaluate_request(app, HTTP.Request("POST", "/v1/evaluate", [], message)), 32, 2)
    exercise_mrd(serve_scan_bytes, 32, 4)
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
