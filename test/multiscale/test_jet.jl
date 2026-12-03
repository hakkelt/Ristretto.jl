@testitem "@test_opt MultiscaleTransformOperators mul!" tags = [:jet, :multiscale] begin
    using JET, Contourlets, MultiscaleTransformOperators, AbstractOperators

    n = 16
    for t in (NSCT(scales = 2, direction_levels = [1, 2]), CT(scales = 2, direction_levels = [1, 2]))
        x = randn(n, n)
        op = MSTransformOp(t, Float64, (n, n))
        y = op * x
        @test_opt target_modules = (MultiscaleTransformOperators,) mul!(y, op, x)
        @test_opt target_modules = (MultiscaleTransformOperators,) mul!(x, AdjointOperator(op), y)
    end
end

@testitem "@test_call MultiscaleTransformOperators" tags = [:jet, :multiscale] begin
    using JET, Contourlets, MultiscaleTransformOperators
    n = 16
    t = NSCT(scales = 2, direction_levels = [1, 2])

    @test_call target_modules = (MultiscaleTransformOperators,) MSTransformOp(t, Float64, (n, n))
    @test_call target_modules = (MultiscaleTransformOperators,) MSTransformOp(t, (n, n); array_type = Array{Float32})
    @test_call target_modules = (MultiscaleTransformOperators,) MSTransformOp(t, randn(n, n))
end

@testitem "JET test_package MultiscaleTransformOperators" tags = [:jet, :multiscale] begin
    using JET, MultiscaleTransformOperators
    JET.test_package(MultiscaleTransformOperators; target_modules = (MultiscaleTransformOperators,))
end
