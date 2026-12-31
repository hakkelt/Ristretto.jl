# Compiles the WebAssembly module of the JavaScript client into lib/javascript/dist, on Linux x86-64:
#   julia --project=app/wasm -e 'using Pkg; Pkg.instantiate()'
#   julia --project=app/wasm app/wasm/build.jl
#
# The Julia release must be one that Whisk has a WebAssembly runtime for, such as 1.13.4 or 1.13.5.
using Whisk

include("../package_licenses.jl")

const DIST = joinpath(@__DIR__, "..", "..", "lib", "javascript", "dist")

mktempdir() do dir
    exports = ["ristretto_request", "ristretto_evaluate", "ristretto_response"]
    Whisk.build(joinpath(@__DIR__, "ristretto.jl"), dir; exports, project = @__DIR__)
    mkpath(DIST)
    for name in ("ristretto.wasm", "whisk.mjs")
        cp(joinpath(dir, name), joinpath(DIST, name); force = true)
    end
end
write(joinpath(DIST, "LICENSE-PACKAGES.txt"), package_licenses(without = ["Whisk"]))
# THIRD_PARTY.md lists the libraries that Whisk links; these are the texts of their licenses.
libraries = [
    joinpath.("..", "licenses", ["LGPL-3.0.txt", "GPL-3.0.txt", "LLVM-libunwind.txt", "flisp.txt", "utf8proc.md", "PCRE2.md", "LAPACK.txt", "zstd.txt"])
    joinpath.("licenses", ["BLIS.txt", "musl.txt", "cloudlibc.txt"])
]
write(joinpath(DIST, "LICENSE-LIBRARIES.txt"), join((read(joinpath(@__DIR__, path), String) for path in libraries), "\n\n"))
cp(joinpath(pkgdir(Whisk), "LICENSE"), joinpath(DIST, "LICENSE-Whisk"); force = true)
cp(joinpath(pkgdir(Whisk), "substrate", "THIRD_PARTY.md"), joinpath(DIST, "THIRD_PARTY.md"); force = true)
