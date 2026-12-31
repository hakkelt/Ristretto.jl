# Compiles the command-line application into app/build, with Julia 1.13:
#   julia --project=app -e 'using Pkg; Pkg.instantiate()'
#   JULIA_CPU_TARGET=haswell julia --project=app app/build.jl
# The processor target is for x86-64. Without FMA in it (as in x86-64-v3) the Fourier transforms are 1.7 times
# slower. On a Mac leave it out: the default is the first Apple processor, because the Fourier transforms use
# its complex-number instructions, which a generic ARM target lacks.
using JuliaC

include("package_licenses.jl")

cd(@__DIR__)
rm("build"; recursive = true, force = true)

img = ImageRecipe(
    output_type = "--output-exe",
    file = "main.jl",
    project = dirname(Base.active_project()),
    cpu_target = get(ENV, "JULIA_CPU_TARGET", Sys.isapple() && Sys.ARCH === :aarch64 ? "apple-m1" : nothing),
    # Leaves out unreachable code. Fails if a call cannot be resolved statically.
    trim_mode = "safe",
    add_ccallables = false,
)
link = LinkRecipe(
    image_recipe = img,
    outname = "build/bin/ristretto",
    rpath = "@bundle",
    ld_flags = Sys.islinux() ? ["-Wl,--no-as-needed", "-lm"] : ["-lm"],
)
bun = BundleRecipe(link_recipe = link, output_dir = "build")

compile_products(img)
link_products(link)
bundle_products(bun)
# The bundle includes the artifacts of all packages in the project, also of this tool that only JuliaC uses.
if JuliaC.LIEF_Patchelf_jll.is_available()
    rm(joinpath("build", "share", "julia", "artifacts", basename(JuliaC.LIEF_Patchelf_jll.artifact_dir)); recursive = true, force = true)
end

licenses = joinpath("build", "share", "licenses")
cp("licenses", licenses)
write(joinpath(licenses, "PACKAGES.txt"), package_licenses(without = ["JuliaC"]))
