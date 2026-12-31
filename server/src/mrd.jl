# Server for the MRD streaming protocol: a client, such as Gadgetron, sends the profiles of a scan while
# they are measured and receives the images. The protocol has no authentication, and a client selects among
# the parameters in `ScanParameters` only.

@enum MRDMessage::UInt16 begin
    MRD_CONFIG_FILE = 1
    MRD_CONFIG_TEXT = 2
    MRD_HEADER = 3
    MRD_CLOSE = 4
    MRD_TEXT = 5
    MRD_ERROR = 8           # known to Gadgetron only, which in turn does not accept MRD_TEXT
    MRD_ACQUISITION = 1008
    MRD_IMAGE = 1022
    MRD_WAVEFORM = 1026
end

const ACQUISITION_HEADER_BYTES = 340
const WAVEFORM_HEADER_BYTES = 40
const MAX_TEXT_BYTES = 2^26

# Regularizers a client can name, with the λ used when it gives none. They are the starting values in the
# documentation of the regularizers, in units of the noise level.
const SCAN_REGULARIZERS = Dict(
    "L1Wavelet" => (L1Wavelet, 0.2), "TotalVariation" => (TotalVariation, 0.3),
    "TotalGeneralizedVariation" => (TotalGeneralizedVariation, 0.2), "L2Image" => (L2Image, 0.1),
    "L1TemporalFourier" => (L1TemporalFourier, 0.03), "TemporalTotalVariation" => (TemporalTotalVariation, 0.2),
    "LocallyLowRank" => (λ -> LocallyLowRank(λ; block_size = 8), 1.0), "LowRank" => (LowRank, 10.0),
)

"""
    ScanParameters(; method = "rss", regularizer = "L1Wavelet", lambda = nothing, iterations = 30, coils = 0, output = "magnitude")

How a scan received by the MRD server is reconstructed.

- `method`: `rss` (root sum of squares of the coil images), `sense` (combined with estimated sensitivity
  maps), `grappa`, or `iterative` (with sensitivity maps and `regularizer`).
- `lambda`: regularization parameter; by default the starting value for the regularizer.
- `coils`: number of virtual coils the data are compressed to; 0 keeps all coils.
- `output`: `magnitude` or `complex`. A root sum of squares has no phase and is always a magnitude.
"""
Base.@kwdef struct ScanParameters
    method::String = "rss"
    regularizer::String = "L1Wavelet"
    lambda::Union{Nothing, Float64} = nothing
    iterations::Int = 30
    coils::Int = 0
    output::String = "magnitude"
    function ScanParameters(method, regularizer, lambda, iterations, coils, output)
        check_choice("method", method, ("rss", "sense", "grappa", "iterative"))
        check_choice("regularizer", regularizer, sort!(collect(keys(SCAN_REGULARIZERS))))
        check_choice("output", output, ("magnitude", "complex"))
        isnothing(lambda) || lambda >= 0 || throw(ArgumentError("lambda must not be negative"))
        iterations >= 1 || throw(ArgumentError("iterations must be at least 1"))
        coils >= 0 || throw(ArgumentError("coils must not be negative"))
        return new(method, regularizer, lambda, iterations, coils, output)
    end
end

check_choice(name, value, choices) =
    value in choices || throw(ArgumentError("$name must be one of $(join(choices, ", ")), not $(repr(value))"))

parse_setting(::Type{String}, name, x) = string(x)
function parse_setting(::Type{T}, name, x) where {T <: Real}
    value = tryparse(T, string(x))
    isnothing(value) && throw(ArgumentError("$name must be a number, not $(repr(x))"))
    return value
end

# Values can be strings, as in the forms of scanner software and in XML.
function ScanParameters(settings::AbstractDict)
    unknown = setdiff(keys(settings), string.(fieldnames(ScanParameters)))
    isempty(unknown) || throw(
        ArgumentError("unknown parameter $(join(unknown, ", ")); the parameters are $(join(fieldnames(ScanParameters), ", "))")
    )
    values = map(collect(settings)) do (key, value)
        name = Symbol(key)
        name => parse_setting(Base.nonnothingtype(fieldtype(ScanParameters, name)), name, value)
    end
    return ScanParameters(; values...)
end

"What a client sent: the settings, the metadata and the profiles of one scan."
mutable struct Scan
    settings::Dict{String, Any}
    header::String
    profiles::Vector{MRIBase.Profile}
    gadgetron::Bool     # whether the client is a node of a Gadgetron chain
end
Scan() = Scan(Dict{String, Any}(), "", MRIBase.Profile[], false)

read_integer(io, ::Type{T}) where {T} = ltoh(read(io, T))

function read_bytes(io, n)
    bytes = read(io, n)
    length(bytes) == n || throw(EOFError())
    return bytes
end

# Clients differ in whether a text ends with a zero byte.
until_zero(bytes) = String(bytes[1:(something(findfirst(iszero, bytes), length(bytes) + 1) - 1)])
function read_text(io)
    n = read_integer(io, UInt32)
    n <= MAX_TEXT_BYTES || throw(ProtocolError("a text of $n bytes is too long"))
    return until_zero(read_bytes(io, Int(n)))
end

"""
    receive_scan!(scan, io)

Read the messages of a client up to the one that closes the scan. A connection that ends before it is an
error, because the scan is then incomplete.
"""
function receive_scan!(scan::Scan, io::IO)
    while true
        id = read_integer(io, UInt16)
        if id == UInt16(MRD_CLOSE)
            return scan
        elseif id == UInt16(MRD_CONFIG_FILE)
            name = until_zero(read_bytes(io, 1024))
            scan.settings["config"] = first(splitext(name))
        elseif id == UInt16(MRD_CONFIG_TEXT)
            configure!(scan, read_text(io))
        elseif id == UInt16(MRD_HEADER)
            scan.header = read_text(io)
        elseif id == UInt16(MRD_TEXT)
            text = read_text(io)
            startswith(lstrip(text), '{') && configure!(scan, text)
        elseif id == UInt16(MRD_ACQUISITION)
            push!(scan.profiles, read_profile(io))
        elseif id == UInt16(MRD_WAVEFORM)
            header = IOBuffer(read_bytes(io, WAVEFORM_HEADER_BYTES))
            seek(header, 28)
            samples, channels = read_integer(header, UInt16), read_integer(header, UInt16)
            read_bytes(io, 4 * Int(samples) * Int(channels))
        else
            throw(ProtocolError("message $id is not supported; the server takes acquisitions and waveforms"))
        end
    end
    return
end

function read_profile(io)
    head = read(IOBuffer(read_bytes(io, ACQUISITION_HEADER_BYTES)), MRIBase.AcquisitionHeader)
    samples = Int(head.number_of_samples)
    trajectory = read!(io, Matrix{Float32}(undef, Int(head.trajectory_dimensions), samples))
    data = read!(io, Matrix{ComplexF32}(undef, samples, Int(head.active_channels)))
    return MRIBase.Profile(head, isempty(trajectory) ? Matrix{Float32}(undef, 0, 0) : trajectory, data)
end

# The settings are a JSON object, with an entry "parameters" or flat, or XML from Gadgetron: the element
# <configuration> of the node that connects to this server.
function configure!(scan::Scan, text)
    text = strip(text)
    if startswith(text, '{')
        settings = JSON.parse(text)
        merge!(scan.settings, get(settings, "parameters", settings))
    elseif startswith(text, '<')
        document = LightXML.parse_string(text)
        try
            scan.gadgetron = true
            for element in LightXML.child_elements(LightXML.root(document))
                scan.settings[LightXML.name(element)] = strip(LightXML.content(element))
            end
        finally
            LightXML.free(document)
        end
    elseif !isempty(text)
        throw(ProtocolError("the configuration is neither JSON nor XML"))
    end
    return scan
end

"""
    reconstruct_scan(raw, parameters; device = nothing) -> ReconImage

Reconstruct raw MRD data. The channels are decorrelated if the scan has noise measurements, and the image
is cropped to the field of view the header asks for, which removes the oversampling.
"""
function reconstruct_scan(raw::MRIBase.RawAcquisitionData, p::ScanParameters; device = nothing)
    acq = AcquisitionInfo(raw)
    if acq isa Ristretto.NonCartesianAcquisitionInfo && isnothing(acq.dcf)
        acq = density_compensation(acq)
    end
    multicoil = :coil in dimnames(acq.kspace_data)
    isempty(extra_profiles(acq, :noise)) || (acq = prewhiten(acq))
    0 < p.coils < (multicoil ? size(acq.kspace_data, :coil) : 1) && (acq = compress_coils(acq, p.coils))
    multicoil && p.method in ("sense", "iterative") && (acq = scan_sensitivities(acq))
    kwargs = (;)
    method = if p.method == "iterative"
        regularizer, start_value = SCAN_REGULARIZERS[p.regularizer]
        IterativeReconstruction(regularizer(something(p.lambda, start_value)); maxit = p.iterations)
    elseif p.method == "grappa"
        GRAPPA(; calibration = calibration_source(acq))
    elseif p.method == "sense" || !multicoil
        DirectReconstruction()
    else
        DirectReconstruction(RootSumSquares())
    end
    image = isnothing(device) ? reconstruct(acq, method) : reconstruct_on(device, (acq, method), kwargs)
    p.output == "magnitude" && (image = ReconImage(abs.(parent(image)), header(image)))
    return crop_to_header(image, raw.params)
end

calibration_source(acq) = isempty(extra_profiles(acq, :calibration)) ? nothing :
    acq isa Ristretto.CartesianAcquisitionInfo ? :extra_profiles : :kspace

# One set of maps per slice serves all frames, contrasts, repetitions, sets and averages, and is estimated
# from their mean, because one frame alone can have too few lines.
function scan_sensitivities(acq::Ristretto.NonCartesianAcquisitionInfo)
    average_dims = filter(!in((:sample, :readout, :coil, :z)), dimnames(acq.kspace_data))
    return estimate_sensitivities(acq; calibration = calibration_source(acq), average_dims)
end
scan_sensitivities(acq) = estimate_sensitivities(acq; calibration = calibration_source(acq))

function crop_to_header(image, params)
    encoded, wanted = get(params, "encodedFOV", nothing), get(params, "reconFOV", nothing)
    (isnothing(encoded) || isnothing(wanted)) && return image
    ranges = map(filter(in((:x, :y, :z)), dimnames(image))) do name
        # The slices of a 2D scan are a batch axis, not a part of the field of view.
        n = size(image, name)
        axis = findfirst(==(name), (:x, :y, :z))
        is_spatial = axis <= Ristretto._spatial_ndims(image)
        m = is_spatial && encoded[axis] > 0 && wanted[axis] > 0 ? clamp(round(Int, n * wanted[axis] / encoded[axis]), 1, n) : n
        first = n ÷ 2 - m ÷ 2 + 1
        name => first:(first + m - 1)
    end
    return getindex(image; ranges...)
end

function send_images(io::IO, image)
    (; headers, attributes, images) = Base.get_extension(Ristretto, :RistrettoMRIFilesExt).mrd_images(image)
    for (i, data) in enumerate(eachslice(images; dims = ndims(images)))
        write(io, htol(UInt16(MRD_IMAGE)), collect(headers[i]), htol(UInt64(ncodeunits(attributes[i]))), attributes[i])
        write(io, Array(data))
    end
    return
end

function send_error(io::IO, scan::Scan, message)
    if scan.gadgetron
        write(io, htol(UInt16(MRD_ERROR)), htol(UInt64(ncodeunits(message))), message)
    else
        # The first three letters are the severity for clients that follow the FIRE interface of Siemens.
        text = "ERR " * message
        write(io, htol(UInt16(MRD_TEXT)), htol(UInt32(ncodeunits(text))), text)
    end
    return
end

"""
    serve_scan(input, output = input; device = nothing, busy = ReentrantLock())

Receive one scan from `input`, reconstruct it, and send the images or the text of an error to `output`. Scans that share
the lock `busy` are reconstructed one after another.
"""
function serve_scan(input::IO, output::IO = input; device = nothing, busy = ReentrantLock())
    scan = Scan()
    try
        receive_scan!(scan, input)
        # The configuration is judged only now: an answer before the client has sent everything can be lost.
        config = pop!(scan.settings, "config", "ristretto")
        config == "ristretto" || throw(ArgumentError("unknown configuration $config; the only one is ristretto"))
        parameters = ScanParameters(scan.settings)
        isempty(scan.header) && throw(ProtocolError("the scan has no MRD header"))
        isempty(scan.profiles) && throw(ProtocolError("the scan has no acquisitions"))
        raw = MRIBase.RawAcquisitionData(MRIFiles.GeneralParameters(scan.header), scan.profiles)
        image = @lock busy reconstruct_scan(raw, parameters; device)
        send_images(output, image)
    catch e
        e isa EOFError && (e = ProtocolError("the connection ended before the scan was complete"))
        @error "The scan was not reconstructed" exception = (e, catch_backtrace())
        isopen(output) && send_error(output, scan, sprint(showerror, e; context = :limit => true))
    end
    isopen(output) && write(output, htol(UInt16(MRD_CLOSE)))
    return
end

"""
    start_mrd(; host = "127.0.0.1", port = 9002, device = nothing) -> (server, port)

Serve the MRD streaming protocol in the background; port 0 takes a free one. Stop with `close(server)`.
"""
function start_mrd(; host = "127.0.0.1", port::Integer = 9002, device = nothing)
    listener = Sockets.listen(parse(Sockets.IPAddr, host), port)
    busy = ReentrantLock()
    errormonitor(
        Threads.@spawn while isopen(listener)
            connection = try
                Sockets.accept(listener)
            catch
                isopen(listener) && rethrow()
                break
            end
            Threads.@spawn :default try
                serve_scan(connection; device, busy)
            catch e
                # The client went away while its images were being sent.
                e isa Base.IOError || rethrow()
            finally
                close(connection)
            end
        end
    )
    _, actual_port = Sockets.getsockname(listener)
    return listener, Int(actual_port)
end

"""
    main_mrd(; device = nothing, device_name = "")

Run the server for the MRD streaming protocol until it is stopped, at the address given by RISTRETTO_HOST
and RISTRETTO_PORT, by default 127.0.0.1 and 9002.
"""
function main_mrd(; device = nothing, device_name = "")
    host = get(ENV, "RISTRETTO_HOST", "127.0.0.1")
    server, port = start_mrd(; host, port = parse(Int, get(ENV, "RISTRETTO_PORT", "9002")), device)
    on = isempty(device_name) ? "" : ", reconstructing on $device_name"
    println("ristretto-server listening for MRD streams on port ", port, on)
    flush(stdout)
    while isopen(server)
        sleep(1)
    end
    return 0
end
