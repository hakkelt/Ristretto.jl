# Writes the signatures compiled for the requests of the precompile workload to
# precompile_statements.jl. Run by container/install.sh with several threads:
#   julia --threads 8 --project=server --trace-compile=server/precompile_statements.jl server/trace_requests.jl
using RistrettoServer
using RistrettoServer: HTTP

token = "0123456789abcdef"
server, port = RistrettoServer.start(; token)
send(message) = HTTP.post("http://127.0.0.1:$port/v1/evaluate", ["Authorization" => "Bearer $token"], message)
for (n, coils) in ((64, 8), (256, 8))
    RistrettoServer.exercise(send, n, coils)
end
close(server)
