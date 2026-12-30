# Sends the requests of the precompile workload to a server. install.jl runs it with several threads and
# with --trace-compile, to record the signatures that are compiled for them.
using RistrettoServer
using RistrettoServer: HTTP

token = "0123456789abcdef"
server, port = RistrettoServer.start(; token)
send(message) = HTTP.post("http://127.0.0.1:$port/v1/evaluate", ["Authorization" => "Bearer $token"], message)
for (n, coils) in ((64, 8), (256, 8))
    RistrettoServer.exercise(send, n, coils)
end
close(server)
