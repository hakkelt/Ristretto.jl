using TestItems

@testitem "L1TemporalFourier regularization" tags = [:regularization] setup = [RegTestSetup] begin

    @testset "Constructor" begin
        reg = L1TemporalFourier(0.1)
        @test reg.λ == 0.1
        @test isnothing(reg.time_dim)

        reg2 = L1TemporalFourier(0.2; time_dim = 3)
        @test reg2.time_dim == 3

        reg3 = L1TemporalFourier(0.3; time_dim = :time)
        @test reg3.time_dim == :time

        @test_throws ArgumentError L1TemporalFourier(0.1; time_dim = -1)
    end

    @testset "get_operator" for threaded in [false, true]
        x = randn(Float32, 8, 8, 10)
        reg = L1TemporalFourier(0.1f0; time_dim = 3)
        op = get_operator(reg, x; threaded)
        @test size(op, 1) == size(x)
        @test size(op, 2) == size(x)
        result = op * x
        @test size(result) == size(x)
    end

    @testset "materialize" begin
        x = Variable(randn(Float32, 8, 8, 10))
        reg = L1TemporalFourier(0.1f0; time_dim = 3)
        term = Ristretto.materialize(reg, x; threaded = false)
        @test term isa StructuredOptimization.Term
        coefficients = get_operator(reg, ~x; threaded = false) * ~x
        @test term.lambda * term.f(coefficients) ≈ 0.1f0 * sum(abs, coefficients)
    end

    @testset "get_affected_dims" begin
        reg = L1TemporalFourier(0.1f0; time_dim = 3)
        dims = Ristretto.get_affected_dims(reg, 1:3)
        @test dims == (3,)

        # Named image dims must yield Symbols so that task splitting can
        # setdiff them against Symbol batch dims.
        reg_named = L1TemporalFourier(0.1f0; time_dim = :time)
        dims_named = Ristretto.get_affected_dims(reg_named, (:x, :y, :time))
        @test dims_named == (:time,)
    end
end

@testitem "L1TemporalFourier operator on a named image with batch dimensions" tags = [:regularization] setup = [RegTestSetup] begin
    using FFTW: fft

    x = NamedDimsArray{(:x, :y, :time, :echo)}(rand(ComplexF32, 4, 4, 5, 2))
    op = get_operator(L1TemporalFourier(0.1; time_dim = :time), x; threaded = false)
    @test op isa Ristretto.NamedDimsOp
    @test dimnames(op) == ((:x, :y, :frequency, :echo), (:x, :y, :time, :echo))
    y = op * x
    @test dimnames(y) == (:x, :y, :frequency, :echo)
    @test unname(y) ≈ fft(unname(x), 3)
end
