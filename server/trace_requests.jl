# Sends the requests of the precompile workload to a server. install.jl runs it with several threads and
# with --trace-compile, to record the signatures that are compiled for them.
using RistrettoServer
using RistrettoServer: HTTP
using RistrettoServer.Sockets

token = "0123456789abcdef"
server, port = RistrettoServer.start(; token)
send(message) = HTTP.post("http://127.0.0.1:$port/v1/evaluate", ["Authorization" => "Bearer $token"], message)
for (n, coils) in ((64, 8), (256, 8))
    RistrettoServer.exercise(send, n, coils)
end
close(server)

server, port = RistrettoServer.start_mrd(; port = 0)
function send_scan(bytes)
    connection = connect(ip"127.0.0.1", port)
    write(connection, bytes)
    return read(connection)
end
for (n, coils) in ((64, 8), (256, 8))
    RistrettoServer.exercise_mrd(send_scan, n, coils)
end
close(server)
