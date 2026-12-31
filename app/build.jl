# Compiles the command-line application into app/build, with Julia 1.13:
#   julia --project=app -e 'using Pkg; Pkg.instantiate()'
#   JULIA_CPU_TARGET=haswell julia --project=app app/build.jl
# The processor target is for x86-64; leave it out on other processors. Without FMA in the processor target (as in x86-64-v3) the Fourier transforms are 1.7 times slower.
using JuliaC

cd(@__DIR__)
rm("build"; recursive = true, force = true)

img = ImageRecipe(
    output_type = "--output-exe",
    file = "main.jl",
    project = dirname(Base.active_project()),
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
