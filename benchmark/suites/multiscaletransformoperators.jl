# MultiscaleTransformOperators benchmarks.
#
# Standalone: julia --project=benchmark benchmark/suites/multiscaletransformoperators.jl
isdefined(Main, :BENCH_COMMON_LOADED) || include(joinpath(@__DIR__, "..", "bench_common.jl"))

function ms_transform_state(t)
    rng = make_rng()
    op = MSTransformOp(t, (BENCH_MULTISCALE_N, BENCH_MULTISCALE_N))
    x = randn(rng, BENCH_MULTISCALE_N, BENCH_MULTISCALE_N)
    y = op * x
    z = zeros(BENCH_MULTISCALE_N, BENCH_MULTISCALE_N)
    return (op = op, adj = op', x = x, y = y, z = z)
end

if HAS_MULTISCALE
    for (name, T) in (("CT", Contourlets.CT), ("NSCT", Contourlets.NSCT))
        t = T(scales = BENCH_MULTISCALE_J, direction_levels = Contourlets.parabolic_levels(BENCH_MULTISCALE_J))
        multiscale[name] = BenchmarkGroup()
        multiscale[name]["forward"] = @benchmarkable mul!(state.y, state.op, state.x) setup = (state = ms_transform_state($t))
        multiscale[name]["adjoint"] = @benchmarkable mul!(state.z, state.adj, state.y) setup = (state = ms_transform_state($t))
    end
end

run_suite_if_standalone(@__FILE__, "multiscaletransformoperators")
