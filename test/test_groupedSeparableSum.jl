using Test
using Random
using LinearAlgebra
using ProximalOperators
using RecursiveArrayTools

Random.seed!(4321)

@testset "GroupedSeparableSum" begin
    a, b, c = randn(4), randn(3) .+ im .* randn(3), randn(5)
    x = ArrayPartition(a, b, c)
    f, g = SqrNormL2(0.7), NormL1(0.3)
    h = GroupedSeparableSum(SeparableSum(f, g), (2, 1))
    ab = ArrayPartition(a, b)

    @test h(x) ≈ f(ab) + g(c)
    @test ProximalOperators.is_convex(h) && ProximalOperators.is_proximable(h)
    @test !ProximalOperators.is_smooth(h)

    γ = 1.3
    y, fy = prox(h, x, γ)
    yab, fab = prox(f, ab, γ)
    yc, fc = prox(g, c, γ)
    @test y isa ArrayPartition && length(y.x) == 3
    @test y.x[1] ≈ yab.x[1] && y.x[2] ≈ yab.x[2] && y.x[3] ≈ yc
    @test fy ≈ fab + fc

    # in place: the grouped output wraps the caller's blocks
    y2 = ArrayPartition(similar(a), similar(b), similar(c))
    prox!(y2, h, x, γ)
    @test y2.x[1] ≈ yab.x[1] && y2.x[3] ≈ yc

    # one step size per flat block; a group's scalar step sizes must agree
    y3 = similar(x)
    fy3 = prox!(y3, h, x, (γ, γ, 0.4))
    @test y3.x[2] ≈ yab.x[2]
    @test y3.x[3] ≈ prox(g, c, 0.4)[1]
    @test_throws "equal scalar step sizes" prox!(y3, h, x, (γ, 0.5, 0.4))

    # array step sizes of a group become one ArrayPartition
    wa, wb = rand(4) .+ 0.5, rand(3) .+ 0.5
    y4 = similar(x)
    prox!(y4, h, x, (wa, wb, 0.4))
    yab4, _ = prox(f, ab, ArrayPartition(wa, wb))
    @test y4.x[1] ≈ yab4.x[1] && y4.x[2] ≈ yab4.x[2]

    # gradient of smooth groups
    hs = GroupedSeparableSum(SeparableSum(SqrNormL2(), SqrNormL2(2.0)), (1, 2))
    gr, fx = gradient(hs, x)
    @test fx ≈ SqrNormL2()(a) + SqrNormL2(2.0)(ArrayPartition(b, c))
    @test gr.x[1] ≈ a && gr.x[2] ≈ 2 .* b && gr.x[3] ≈ 2 .* c

    # preallocation keeps the grouping
    hp = ProximalOperators.preallocate(h, x)
    @test hp isa GroupedSeparableSum && hp(x) ≈ h(x)

    @test_throws "one group size per function" GroupedSeparableSum(SeparableSum(f, g), (1, 1, 1))
    @test_throws "positive" GroupedSeparableSum(SeparableSum(f, g), (0, 3))
end
