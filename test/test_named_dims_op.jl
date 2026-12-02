using TestItems

@testitem "NamedDimsOp: dimension names are checked on application" tags = [:encoding, :operators] begin
    using Test
    using Ristretto
    using Ristretto: NamedDimsOp
    using Ristretto.AbstractOperators
    using NamedDims
    using LinearAlgebra: mul!

    L = NamedDimsOp{(:x, :y), (:kx, :ky)}(DiagOp(Float64, (3, 4), 2.0))
    b = NamedDimsArray{(:x, :y)}(rand(3, 4))
    y = NamedDimsArray{(:kx, :ky)}(zeros(3, 4))

    mul!(y, L, b)
    @test unname(y) ≈ 2 .* unname(b)
    z = zeros(3, 4)
    mul!(z, L', y)
    @test z ≈ 4 .* unname(b)
    # Unnamed inputs are not checked.
    z = zeros(3, 4)
    mul!(z, L, unname(b))
    @test z ≈ 2 .* unname(b)
    mul!(z, L', unname(b))
    @test z ≈ 2 .* unname(b)

    other = NamedDimsArray{(:a, :b)}(zeros(3, 4))
    @test_throws "dimnames of b must match domain of operator L" mul!(y, L, other)
    @test_throws "dimnames of y must match codomain of operator L" mul!(other, L, b)
    @test_throws "dimnames of b must match codomain of operator L" mul!(zeros(3, 4), L', b)
    @test_throws "dimnames of y must match domain of operator L" mul!(other, L', y)
end

@testitem "NamedDimsOp: names of an operator, its adjoint and its array types" tags = [:encoding, :operators] begin
    using Test
    using Ristretto
    using Ristretto: NamedDimsOp
    using Ristretto.AbstractOperators
    using Ristretto.AbstractOperators: domain_array_type, codomain_array_type, allocate_in_domain, allocate_in_codomain
    using NamedDims

    L = NamedDimsOp{(:x, :y), (:kx, :ky)}(DiagOp(Float64, (3, 4), 2.0))
    @test dimnames(L) == ((:kx, :ky), (:x, :y))
    @test dimnames(L, 1) == (:kx, :ky) && dimnames(L, 2) == (:x, :y)
    @test dimnames(L') == ((:x, :y), (:kx, :ky))
    @test dimnames(L', 1) == (:x, :y) && dimnames(L', 2) == (:kx, :ky)

    @test domain_array_type(L) <: NamedDimsArray
    @test codomain_array_type(L) <: NamedDimsArray
    # The allocated arrays are instances of the declared array types.
    @test allocate_in_domain(L) isa domain_array_type(L)
    @test allocate_in_codomain(L) isa codomain_array_type(L)
    @test allocate_in_domain(L') isa codomain_array_type(L)

    # A codomain without names (a partitioned k-space) keeps the inner operator's array type.
    U = NamedDimsOp{(:x, :y), nothing}(DiagOp(Float64, (3, 4), 2.0))
    @test codomain_array_type(U) == codomain_array_type(DiagOp(Float64, (3, 4), 2.0))
end

@testitem "NamedDimsOp: composition, scaling and displacement keep the names" tags = [:encoding, :operators] begin
    using Test
    using Ristretto
    using Ristretto: NamedDimsOp
    using Ristretto.AbstractOperators
    using Ristretto.AbstractOperators: combine, remove_displacement, displacement
    using NamedDims

    L = NamedDimsOp{(:x, :y), (:kx, :ky)}(DiagOp(Float64, (3, 4), 2.0))
    M = NamedDimsOp{(:kx, :ky), (:p, :q)}(DiagOp(Float64, (3, 4), 3.0))
    b = NamedDimsArray{(:x, :y)}(rand(3, 4))

    ML = M * L
    @test ML isa NamedDimsOp
    @test dimnames(ML) == ((:p, :q), (:x, :y))
    @test unname(ML * b) ≈ 6 .* unname(b)
    @test dimnames(L' * M') == ((:x, :y), (:p, :q))
    @test_throws "must match the codomain dimensions" L * L

    # Two diagonal operators merge into one; a matrix and a diagonal operator are composed.
    c = combine(M, L)
    @test c isa NamedDimsOp && dimnames(c) == ((:p, :q), (:x, :y))
    @test unname(c * b) ≈ 6 .* unname(b)
    Q = rand(3, 3)
    N = NamedDimsOp{(:kx, :ky), (:p, :q)}(MatrixOp(Q, 4))
    c = combine(N, L)
    @test dimnames(c) == ((:p, :q), (:x, :y))
    @test unname(c * b) ≈ Q * (2 .* unname(b))
    @test_throws "must match the codomain dimensions" combine(L, L)

    S = AbstractOperators.Scale(2.0, L)
    @test S isa NamedDimsOp && dimnames(S) == dimnames(L)
    @test unname(S * b) ≈ 4 .* unname(b)
    Sa = AbstractOperators.Scale(2.0, L')
    @test dimnames(Sa) == ((:x, :y), (:kx, :ky))

    A = NamedDimsOp{(:x, :y), (:kx, :ky)}(AffineAdd(DiagOp(Float64, (3, 4), 2.0), ones(3, 4)))
    R = remove_displacement(A)
    @test R isa NamedDimsOp && dimnames(R) == dimnames(A)
    @test displacement(R) == 0
    @test unname(R * b) ≈ 2 .* unname(b)
end
