using HTTP, JSON, Random, Ristretto, RistrettoServer, Test
using RistrettoServer: read_message, write_message

const TOKEN = "0123456789abcdef"
arr(i) = Dict("kind" => "array", "index" => i)
sym(s) = Dict("kind" => "symbol", "name" => s)
tup(x...) = Dict("kind" => "tuple", "items" => collect(Any, x))
call(name, args...; kwargs...) = Dict("kind" => "call", "name" => name, "args" => collect(Any, args), "kwargs" => Dict(string(k) => v for (k, v) in kwargs))

server, port = RistrettoServer.start(; token = TOKEN)
url(path) = "http://127.0.0.1:$port$path"
auth = ["Authorization" => "Bearer $TOKEN"]
function post(content, arrays = []; headers = auth)
    r = HTTP.post(url("/v1/evaluate"), headers, write_message(content, arrays); status_exception = false)
    return r.status == 200 ? (200, read_message(r.body)...) : (r.status, JSON.parse(String(r.body)), [])
end

@testset "RistrettoServer" begin
    @testset "messages" begin
        a = [reshape(collect(1.0f0:6.0f0), 2, 3), NamedDimsArray{(:x,)}(ComplexF32[1, 2im]), Bool[1, 0, 1], zeros(Int64, 0, 2)]
        c, b = read_message(write_message(Dict("k" => 1), a))
        @test c["k"] == 1 && b == a && dimnames(b[2]) == (:x,) && eltype.(b) == eltype.(a)
        m = write_message(1, a)
        @test_throws "incomplete" read_message(m[1:(end - 60)])
        @test_throws "magic" read_message(zeros(UInt8, 32))
    end
    @testset "access" begin
        @test HTTP.get(url("/health")).status == 200
        @test post(1; headers = [])[1] == 401
        @test post(1; headers = ["Authorization" => "Bearer 0123456789abcdeX"])[1] == 401
        for name in ("eval", "run", "WT.eval", "Ristretto.eval", "ProximalAlgorithms.eval", "StructuredOptimization", "Base.run", "WT")
            status, e, _ = post(call(name))
            @test status == 400 && occursin("no exported name", e["message"])
        end
        @test post(Dict("kind" => "nonsense"))[1] == 400
        @test "TotalGeneralizedVariation" in JSON.parse(String(HTTP.get(url("/v1/info"), auth).body))["names"]
    end
    smaps = coil_sensitivities((32, 32), 4)
    pattern = create_sampling_pattern(VariableDensitySampling(GaussianDistribution(), 2), (32, 32); rng = Xoshiro(1))
    ksp = rand(Xoshiro(2), ComplexF32, 32, count(pattern[2]), 4)
    names_k, names_s = (:kx, :ky, :coil), (:x, :y, :coil)
    data = [NamedDimsArray{names_k}(ksp), NamedDimsArray{names_s}(smaps), collect(Bool, pattern[2])]
    acq = call("AcquisitionInfo", arr(0); sensitivity_maps = arr(1), subsampling = tup(Dict("kind" => "colon"), arr(2)), image_size = tup(32, 32))
    direct = AcquisitionInfo(data[1]; sensitivity_maps = data[2], subsampling = pattern, image_size = (32, 32))
    @testset "reconstruction" begin
        for (term, reg) in (
                call("TotalVariation", 0.01) => TotalVariation(0.01),
                call("TotalGeneralizedVariation", 0.01) => TotalGeneralizedVariation(0.01),
                call("L1Wavelet", 0.01; wavelet = Dict("kind" => "name", "name" => "WT.db2")) => L1Wavelet(0.01; wavelet = WT.db2),
            )
            status, r, a = post(call("reconstruct", acq, call("IterativeReconstruction", term; maxit = 10)), data)
            @test status == 200 && r["kind"] == "image"
            status == 200 || (println(r); continue)
            x = reconstruct(direct, IterativeReconstruction(reg; maxit = 10))
            @test a[1] ≈ parent(x) && dimnames(a[1]) == dimnames(x)
        end
    end
    @testset "ASCII keywords" begin
        method = call("IterativeReconstruction", call("L1Image", 0.01); maxit = 1)
        start = fill(1.0f0 + 0im, 32, 32)
        _, _, a = post(call("reconstruct", acq, method; x0 = arr(3)), [data; [NamedDimsArray{(:x, :y)}(start)]])
        x = reconstruct(direct, IterativeReconstruction(L1Image(0.01); maxit = 1); x₀ = NamedDimsArray{(:x, :y)}(start))
        @test a[1] ≈ parent(x)
        @test !(a[1] ≈ parent(reconstruct(direct, IterativeReconstruction(L1Image(0.01); maxit = 1))))
    end
    @testset "objects" begin
        _, h, _ = post(acq, data)
        @test h["type"] == "CartesianAcquisitionInfo"
        handle = Dict("kind" => "object", "handle" => h["handle"])
        status, _, a = post(call("reconstruct", handle))
        @test status == 200 && a[1] ≈ parent(reconstruct(direct))
        _, _, a = post(Dict("kind" => "property", "of" => handle, "name" => "sensitivity_maps"))
        @test a[1] == data[2]
        @test HTTP.delete(url("/v1/objects/" * h["handle"]), auth).status == 204
        @test post(call("reconstruct", handle))[1] == 400
    end
    @testset "errors and files" begin
        @test post(call("TotalVariation"))[2]["error"] == "MethodError"
        @test occursin("no data directory", post(call("load_mrd", "x.h5"))[2]["message"])
        mktempdir() do dir
            withenv("RISTRETTO_DATA_DIR" => dir) do
                @test occursin("leaves the data directory", post(call("load_mrd", "../../../../../../etc/passwd"))[2]["message"])
                img = call("ReconImage", arr(0), Dict("kind" => "namedtuple", "items" => Dict("fov" => tup(200.0, 200.0))))
                @test post(call("save_image", "a.nii", img), [rand(Float32, 8, 8)])[1] == 200
                @test isfile(joinpath(dir, "a.nii"))
            end
        end
    end
end
close(server)
