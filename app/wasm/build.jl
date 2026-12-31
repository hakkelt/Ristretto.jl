# Compiles the WebAssembly module of the JavaScript client into lib/javascript/dist, on Linux x86-64:
#   julia --project=app/wasm -e 'using Pkg; Pkg.instantiate()'
#   julia --project=app/wasm app/wasm/build.jl
#
# The Julia release must be one that Whisk has a WebAssembly runtime for, such as 1.13.4 or 1.13.5.
using Whisk

const DIST = joinpath(@__DIR__, "..", "..", "lib", "javascript", "dist")

mktempdir() do dir
    exports = ["ristretto_request", "ristretto_evaluate", "ristretto_response"]
    Whisk.build(joinpath(@__DIR__, "ristretto.jl"), dir; exports, project = @__DIR__)
    mkpath(DIST)
    for name in ("ristretto.wasm", "whisk.mjs")
        cp(joinpath(dir, name), joinpath(DIST, name); force = true)
    end
end
cp(joinpath(pkgdir(Whisk), "LICENSE"), joinpath(DIST, "LICENSE-Whisk"); force = true)
cp(joinpath(pkgdir(Whisk), "substrate", "THIRD_PARTY.md"), joinpath(DIST, "THIRD_PARTY.md"); force = true)
