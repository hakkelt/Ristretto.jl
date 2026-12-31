const CONTENT_TYPE = "application/x-ristretto"

struct App
    token::String
    store::Store
    # One evaluation at a time: a reconstruction already uses every thread.
    busy::ReentrantLock
    device::Any             # array type of the device that reconstructs, or nothing
    device_name::String
end
App(token; device = nothing, device_name = "") = App(token, Store(), ReentrantLock(), device, device_name)

function (app::App)(request::HTTP.Request)
    path = HTTP.URI(request.target).path
    path == "/health" && request.method == "GET" && return json_response(200, Dict("status" => "ok"))
    authorized(app, request) || return json_response(401, Dict("error" => "Unauthorized", "message" => "missing or wrong token"))
    if path == "/v1/evaluate" && request.method == "POST"
        return evaluate_request(app, request)
    elseif path == "/v1/info" && request.method == "GET"
        return json_response(200, server_info(app))
    elseif startswith(path, "/v1/objects/") && request.method == "DELETE"
        release!(app.store, String(last(split(path, '/'))))
        return HTTP.Response(204)
    end
    return json_response(404, Dict("error" => "NotFound", "message" => "no such endpoint"))
end

# Every byte is compared, so the time of the comparison does not tell how many were right.
function authorized(app::App, request)
    given = codeunits(HTTP.header(request, "Authorization"))
    expected = codeunits("Bearer " * app.token)
    length(given) == length(expected) || return false
    return iszero(mapreduce(xor, |, given, expected))
end

function evaluate_request(app::App, request)
    # Computations run in the default thread pool, which leaves the interactive one to the listener.
    task = Threads.@spawn :default try
        content, arrays = read_message(request.body)
        encoder = Encoder(Any[], app.store)
        result = @lock app.busy evaluate(content, Context(arrays, app.store, app.device))
        HTTP.Response(200, ["Content-Type" => CONTENT_TYPE], write_message(encode(result, encoder), encoder.arrays))
    catch e
        error_response(e, catch_backtrace())
    end
    return Base.fetch(task)::HTTP.Response
end

function error_response(e, backtrace)
    client_error = e isa Union{ProtocolError, ArgumentError, DimensionMismatch, MethodError, UndefKeywordError, KeyError, BoundsError}
    client_error || @error "The evaluation failed" exception = (e, backtrace)
    message = sprint(showerror, e; context = :limit => true)
    return json_response(client_error ? 400 : 500, Dict("error" => string(nameof(typeof(e))), "message" => message))
end

json_response(status, content) = HTTP.Response(status, ["Content-Type" => "application/json"], JSON.json(content))

function server_info(app::App)
    exported = filter(names(Ristretto)) do name
        Base.isexported(Ristretto, name) && isdefined(Ristretto, name) && !(getglobal(Ristretto, name) isa Module)
    end
    return Dict(
        "version" => string(pkgversion(Ristretto)), "julia" => string(VERSION), "threads" => Threads.nthreads(:default),
        "gpu" => isnothing(app.device) ? nothing : app.device_name,
        "names" => sort!(vcat(collect(string.(exported)), collect(keys(EXTRA_NAMES)))),
    )
end

"""
    start(; host = "127.0.0.1", port = 0, token, device = nothing, device_name = "") -> (server, port)

Serve requests in the background; port 0 takes a free one. Stop with `close(server)`. With an array type
as `device`, such as `CuArray`, reconstructions run where such arrays live.
"""
function start(;
        host = "127.0.0.1", port::Integer = 0, token::AbstractString, device = nothing, device_name = "",
    )
    length(token) >= 16 || throw(ArgumentError("the token must have at least 16 characters"))
    listener = Sockets.listen(parse(Sockets.IPAddr, host), port)
    _, actual_port = Sockets.getsockname(listener)
    server = HTTP.serve!(App(token; device, device_name); server = listener, verbose = -1)
    return server, Int(actual_port)
end

"""
    main(; device = nothing, device_name = "")

Run the server until it is stopped. The settings come from the environment: RISTRETTO_TOKEN
(required), RISTRETTO_HOST, RISTRETTO_PORT and RISTRETTO_DATA_DIR. Once the server accepts
requests, it prints a line with `ristretto-server listening on port <port>`.
"""
function main(; device = nothing, device_name = "")
    token = get(ENV, "RISTRETTO_TOKEN", "")
    length(token) >= 16 || return (println(stderr, "RISTRETTO_TOKEN must hold a token of at least 16 characters"); 1)
    host = get(ENV, "RISTRETTO_HOST", "127.0.0.1")
    server, port = start(; host, port = parse(Int, get(ENV, "RISTRETTO_PORT", "0")), token, device, device_name)
    println("ristretto-server listening on port ", port)
    flush(stdout)
    # A client that starts the server holds its standard input open; the server ends with the client.
    if get(ENV, "RISTRETTO_EXIT_WITH_STDIN", "0") == "1"
        read(stdin)
        close(server)
    else
        wait(server)
    end
    return 0
end
