using TestItems

@testitem "JointSparsity regularization" tags = [:regularization] setup = [RegTestSetup] begin
    using LinearAlgebra

    l21(x, dim) = sum(sqrt.(sum(abs2, x; dims = dim)))

    @testset "Constructor" begin
        reg = JointSparsity(0.1; group_dim = 3)
        @test reg.λ == 0.1
        @test reg.group_dim == 3
        @test JointSparsity(0.1; group_dim = :echo).group_dim == :echo
        @test_throws ArgumentError JointSparsity(0.1; group_dim = 0)
        @test_throws ArgumentError JointSparsity(rand(2, 2); group_dim = 1)
    end

    @testset "materialize - group dimension is last" for threaded in [false, true]
        x = randn(5, 4, 3)
        λ = 0.3
        @test Ristretto.calculate(JointSparsity(λ; group_dim = 3), x; threaded) ≈ λ * l21(x, 3)
    end

    @testset "materialize - group dimension in the middle" for threaded in [false, true]
        x = randn(4, 3, 2)
        λ = 0.7
        @test Ristretto.calculate(JointSparsity(λ; group_dim = 2), x; threaded) ≈ λ * l21(x, 2)
    end

    @testset "materialize - group dimension is first" begin
        x = randn(3, 4, 2)
        λ = 0.2
        @test Ristretto.calculate(JointSparsity(λ; group_dim = 1), x; threaded = false) ≈ λ * l21(x, 1)
    end

    @testset "complex data" begin
        x = randn(ComplexF64, 4, 3, 2)
        λ = 0.5
        @test Ristretto.calculate(JointSparsity(λ; group_dim = 2), x; threaded = false) ≈ λ * l21(x, 2)
    end

    @testset "NamedDimsArray input" begin
        x = NamedDimsArray{(:x, :y, :echo)}(randn(4, 4, 3))
        reg = JointSparsity(0.25; group_dim = :echo)
        op = get_operator(reg, x; threaded = false)
        @test op isa Ristretto.NamedDimsOp
        @test Ristretto.calculate(reg, x; threaded = false) ≈ 0.25 * l21(unname(x), 3)
    end

    @testset "get_affected_dims" begin
        @test Ristretto.get_affected_dims(JointSparsity(0.1f0; group_dim = 3), 1:3) == (3,)
        @test Ristretto.get_affected_dims(
            JointSparsity(0.1f0; group_dim = :echo), (:x, :y, :echo)
        ) == (:echo,)
    end

    @testset "scale_regularization" begin
        reg = Ristretto.scale_regularization(JointSparsity(0.2; group_dim = 3), 2.5)
        @test reg.λ ≈ 0.5
        @test reg.group_dim == 3
    end

    @testset "errors name group_dim" begin
        @test_throws "JointSparsity: group_dim must be given as an index for an unnamed image" Ristretto.get_operator(
            JointSparsity(0.1; group_dim = :echo), randn(4, 4, 3); threaded = false
        )
        @test_throws "JointSparsity: group_dim :echo is not a dimension of the image (:x, :y, :time)" Ristretto.get_affected_dims(
            JointSparsity(0.1; group_dim = :echo), (:x, :y, :time)
        )
        @test_throws "JointSparsity: group_dim = 4 is out of bounds for an image with 3 dimensions" Ristretto.get_affected_dims(
            JointSparsity(0.1; group_dim = 4), 1:3
        )
    end
end
