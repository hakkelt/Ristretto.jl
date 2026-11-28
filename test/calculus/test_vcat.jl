@testitem "VCAT: basic mul" tags = [:calculus, :VCAT] setup = [TestUtils] begin
    using Random, AbstractOperators
    Random.seed!(0)

    m1, m2, n = 4, 7, 5
    A1 = randn(m1, n)
    A2 = randn(m2, n)
    opA1 = MatrixOp(A1)
    opA2 = MatrixOp(A2)
    opV = VCAT(opA1, opA2)
    x1 = randn(n)
    y1 = test_op(opV, x1, ArrayPartition(randn(m1), randn(m2)), verb)
    @test norm(y1 - ArrayPartition(A1 * x1, A2 * x1)) .<= 1.0e-12

    m1, m2, m3, n = 4, 7, 3, 5
    A1 = randn(m1, n)
    A2 = randn(m2, n)
    A3 = randn(m3, n)
    opA1 = MatrixOp(A1)
    opA2 = MatrixOp(A2)
    opA3 = MatrixOp(A3)
    opV = VCAT(opA1, opA2, opA3)
    x1 = randn(n)
    y1 = test_op(opV, x1, ArrayPartition(randn(m1), randn(m2), randn(m3)), verb)
    @test norm(y1 - ArrayPartition(A1 * x1, A2 * x1, A3 * x1)) .<= 1.0e-12

    # VCAT of VCAT (flattening)
    opVV = VCAT(opV, opA3)
    y1 = test_op(opVV, x1, ArrayPartition(randn(m1), randn(m2), randn(m3), randn(m3)), verb)
    @test norm(y1 .- ArrayPartition(A1 * x1, A2 * x1, A3 * x1, A3 * x1)) <= 1.0e-12
end

@testitem "VCAT: properties" tags = [:calculus, :VCAT] setup = [TestUtils] begin
    using Random, AbstractOperators
    Random.seed!(0)

    m1, m2, m3, n = 4, 7, 3, 5
    op = VCAT(MatrixOp(randn(m1, n)), MatrixOp(randn(m2, n)), MatrixOp(randn(m3, n)))
    @test is_linear(op) == true
    @test is_null(op) == false
    @test is_eye(op) == false
    @test is_diagonal(op) == false
    @test is_AcA_diagonal(op) == false
    @test is_AAc_diagonal(op) == false
    @test is_orthogonal(op) == false
    @test is_invertible(op) == false
    @test is_full_row_rank(op) == false
    @test is_full_column_rank(op) == true

    d = randn(5) .+ im .* randn(5)
    op2 = VCAT(DiagOp(d), Eye(ComplexF64, 5))
    @test is_AcA_diagonal(op2) == true
    @test diag_AcA(op2) == d .* conj(d) .+ 1

    m1, m2, n = 4, 7, 5
    A1 = MatrixOp(randn(m1, n))
    A2 = MatrixOp(randn(m2, n))
    op3 = VCAT(A1, A2)
    @test domain_array_type(op3) !== nothing
    @test codomain_array_type(op3) !== nothing
    @test is_thread_safe(op3) == false
end

@testitem "VCAT: displacement" tags = [:calculus, :VCAT] setup = [TestUtils] begin
    using Random, AbstractOperators
    Random.seed!(0)

    m1, m2, n = 4, 7, 5
    A1 = randn(m1, n)
    A2 = randn(m2, n)
    d1 = randn(m1)
    d2 = randn(m2)
    opV = VCAT(AffineAdd(MatrixOp(A1), d1), AffineAdd(MatrixOp(A2), d2))
    x1 = randn(n)
    @test norm(opV * x1 - ArrayPartition(A1 * x1 + d1, A2 * x1 + d2)) <= 1.0e-12
    @test norm(remove_displacement(opV) * x1 - ArrayPartition(A1 * x1, A2 * x1)) <= 1.0e-12

    A1b = MatrixOp(randn(m1, n))
    A2b = MatrixOp(randn(m2, n))
    op = VCAT(A1b, A2b)
    @test remove_displacement(op) == op
    opd = VCAT(AffineAdd(A1b, d1), AffineAdd(A2b, d2))
    opd_removed = remove_displacement(opd)
    @test remove_displacement(opd_removed) == opd_removed
end

@testitem "VCAT: nonlinear operators" tags = [:calculus, :VCAT] setup = [TestUtils] begin
    using Random, AbstractOperators
    Random.seed!(0)

    n, m = 4, 3
    x = randn(m)
    r = ArrayPartition(randn(n), randn(m))
    A = randn(n, m)
    B = Sigmoid(Float64, (m,), 2)
    op = VCAT(MatrixOp(A), B)
    y, grad = test_NLop(op, x, r, verb)
    @test norm(ArrayPartition(A * x, B * x) - y) < 1.0e-8
end

@testitem "VCAT: slicing utilities" tags = [:calculus, :VCAT] setup = [TestUtils] begin
    using Random, AbstractOperators
    Random.seed!(0)

    n = 10
    g1 = GetIndex(Float64, (n,), (1:5,))
    g2 = GetIndex(Float64, (n,), (6:10,))
    Vs = VCAT(g1, g2)
    @test is_sliced(Vs) == true
    exprs = AbstractOperators.get_slicing_expr(Vs)
    @test exprs[1] == (1:5,) && exprs[2] == (6:10,)
    @test !is_sliced(AbstractOperators.remove_slicing(Vs))

    # remove_slicing second branch: VCAT of HCATs with GetIndex of different output sizes
    # Forces the elseif branch where new_ops have different domain sizes after remove_slicing
    g3 = GetIndex(Float64, (5,), (1:3,))  # 5-dim → 3-dim
    g4 = GetIndex(Float64, (5,), (1:4,))  # 5-dim → 4-dim
    z3 = Zeros(Float64, (5,), Float64, (3,))  # domain (5,), codomain (3,)
    z4 = Zeros(Float64, (5,), Float64, (4,))  # domain (5,), codomain (4,)
    H1 = HCAT(g3, z3)  # 3×(5+5), both ops have codomain (3,)
    H2 = HCAT(z4, g4)  # 4×(5+5), both ops have codomain (4,)
    Vs2 = VCAT(H1, H2)  # 7×10
    @test is_sliced(Vs2)
    rs2 = AbstractOperators.remove_slicing(Vs2)
    @test rs2 isa VCAT
    @test !is_sliced(rs2)
    # Result should act like DCAT(Eye(3), Eye(4)): maps (x1, x2) → (x1, x2) with no-op zeros
    b3 = randn(3)
    b4 = randn(4)
    b_domain = ArrayPartition(b3, b4)
    y_codomain = ArrayPartition(randn(3), randn(4))
    mul!(y_codomain, rs2, b_domain)
    @test y_codomain.x[1] ≈ b3
    @test y_codomain.x[2] ≈ b4

    # fun_name and equality
    A1 = Eye(3)
    A2 = Eye(3)
    A3 = Eye(3)
    V2 = VCAT(A1, A2)
    V3 = VCAT(A1, A2, A3)
    name2 = AbstractOperators.fun_name(V2)
    @test occursin("[", name2) || occursin("]", name2)
    @test AbstractOperators.fun_name(V3) == "VCAT"
    # Use different operators for equality/inequality test
    Aeq1 = MatrixOp(randn(3, 4))
    Aeq2 = MatrixOp(randn(5, 4))
    @test VCAT(Aeq1, Aeq2) == VCAT(Aeq1, Aeq2)
    @test VCAT(Aeq1, Aeq2) != VCAT(Aeq2, Aeq1)
end

@testitem "VCAT (GPU)" tags = [:gpu, :calculus, :VCAT] setup = [TestUtils, GpuEnvSetup] begin
    using Random, AbstractOperators, GPUEnv

    for backend in gpu_backends()
        Random.seed!(0)

        n = 4
        opV = VCAT(DiagOp(gpu_ones(backend, Float64, n)), DiagOp(to_gpu(backend, 2 .* ones(n))))
        test_op(opV, gpu_randn(backend, n), ArrayPartition(gpu_randn(backend, n), gpu_randn(backend, n)), false)

        m1, m2, n = 4, 7, 5
        A1 = gpu_randn(backend, m1, n)
        A2 = gpu_randn(backend, m2, n)
        opV2 = VCAT(MatrixOp(A1), MatrixOp(A2))
        test_op(opV2, gpu_randn(backend, n), ArrayPartition(gpu_randn(backend, m1), gpu_randn(backend, m2)), false)

        # Blocks of `GetIndex`es, whose adjoint accumulates through `add_mul!`.
        x = gpu_zeros(backend, Float64, 6, 3)
        g1 = GetIndex(x, (1:2:5, :))
        g2 = GetIndex(x, (2:3, 2))
        opG = VCAT(g1, g2)
        yh = ArrayPartition(randn(3, 3), randn(2))
        y = ArrayPartition(to_gpu(backend, yh.x[1]), to_gpu(backend, yh.x[2]))
        hg1 = GetIndex(zeros(6, 3), (1:2:5, :))
        hg2 = GetIndex(zeros(6, 3), (2:3, 2))
        @test Array(opG' * y) ≈ hg1' * yh.x[1] .+ hg2' * yh.x[2]
        z = to_gpu(backend, ones(6, 3))
        AbstractOperators.add_mul!(z, g2', y.x[2], similar(z))
        @test Array(z) ≈ ones(6, 3) .+ hg2' * yh.x[2]
        test_op(opG, gpu_randn(backend, 6, 3), y, false)
    end
end

@testitem "VCAT: constructor errors" tags = [:calculus, :VCAT] setup = [TestUtils] begin
    using Random, AbstractOperators
    Random.seed!(0)

    # Line 49: domain dimension mismatch → DimensionMismatch
    @test_throws DimensionMismatch VCAT(MatrixOp(randn(3, 4)), MatrixOp(randn(3, 5)))

    # Line 52: domain type mismatch → generic error (throw(error(...)))
    @test_throws Exception VCAT(MatrixOp(randn(3, 4)), MatrixOp(ones(ComplexF64, 2, 4)))
end

@testitem "VCAT remove_slicing: unsupported VCAT error (line 200)" tags = [:calculus, :VCAT] setup = [TestUtils] begin
    using AbstractOperators
    n = 8
    # VCAT of HCATs with no null operators: both removal branches fail → error at line 200
    g1 = GetIndex(Float64, (n,), (1:4,))
    g2 = GetIndex(Float64, (n,), (3:6,))
    g3 = GetIndex(Float64, (n,), (5:8,))
    H1 = HCAT(g1, g2)
    H2 = HCAT(g2, g3)
    Vs = VCAT(H1, H2)
    @test AbstractOperators.is_sliced(Vs)
    @test_throws ErrorException AbstractOperators.remove_slicing(Vs)
end

@testitem "VCAT: copy_operator" tags = [:calculus, :VCAT] setup = [TestUtils] begin
    using Random, AbstractOperators
    Random.seed!(4)

    n, m1, m2 = 8, 5, 6
    opV = VCAT(MatrixOp(randn(m1, n)), MatrixOp(randn(m2, n)))
    opV2 = copy_operator(opV)
    @test opV2 isa VCAT
    x = randn(n)
    y1 = opV * x
    y2 = opV2 * x
    @test collect(y1) ≈ collect(y2)
    # Verify independence: forward into opV2 alone
    x2 = randn(n)
    @test collect(opV2 * x2) ≈ collect(opV * x2)
end

@testitem "VCAT: adjoint accumulates without a full-domain buffer per block" tags = [:calculus, :VCAT, :GetIndex] setup = [TestUtils] begin
    using Random, AbstractOperators
    using LinearAlgebra: dot
    Random.seed!(0)

    # A stack of `GetIndex`es over disjoint parts of one domain -- the per-frame subsampling
    # shape. Each block's adjoint touches only its own samples, so `add_mul!` accumulates into
    # `y` directly instead of writing a full-domain buffer and adding it; the generic path made
    # this loop quadratic in the number of blocks.
    n, T = 16, 6
    masks = [BitVector(mod(i + f, 3) == 0 for i in 1:n) for f in 1:T]
    dom = (n, n, T)
    blocks = [GetIndex(Float64, dom, (Colon(), masks[f], f)) for f in 1:T]
    opV = VCAT(blocks...)

    x = randn(dom...)
    y = opV * x
    @test all(y.x[f] ≈ x[:, masks[f], f] for f in 1:T)

    # the adjoint is the scatter of every block, summed
    ref = zeros(dom...)
    for f in 1:T
        ref[:, masks[f], f] .+= y.x[f]
    end
    adj = opV' * y
    @test adj ≈ ref
    # and it is the mathematical adjoint of the forward map
    b = ArrayPartition((randn(size(y.x[f])...) for f in 1:T)...)
    @test dot(opV * x, b) ≈ dot(x, opV' * b)

    # `add_mul!` itself: the specialized path and the generic buffer path must agree
    G = blocks[2]
    yb = randn(dom...)
    y_specialized = copy(yb)
    AbstractOperators.add_mul!(y_specialized, G', y.x[2], zeros(dom...))
    y_generic = copy(yb) .+ (G' * y.x[2])
    @test y_specialized ≈ y_generic
end

@testitem "VCAT: adjoint of a self-adjoint block does not need an AdjointOperator wrapper" tags = [:calculus, :VCAT] setup = [TestUtils] begin
    using Random, AbstractOperators
    using LinearAlgebra: dot
    Random.seed!(0)

    # `AdjointOperator(::Eye) = L` (Eye.jl) short-circuits construction, so `H.A[i]'` for an
    # `Eye` block is a bare `Eye`, not an `AdjointOperator{Eye}`. `add_mul!`'s `AdjointOperator`
    # method does not match that; a bare-operator fallback must, or a VCAT/AffineAdd stack with
    # an `Eye` block (a plain regularization term next to a linear map, say) fails to construct
    # its adjoint at all.
    n = 5
    opV = VCAT(MatrixOp(randn(3, n)), Eye(n))
    @test AbstractOperators.is_eye(opV.A[2]')

    x = randn(n)
    y = opV * x
    adj = opV' * y
    @test adj ≈ opV.A[1]' * y.x[1] + y.x[2]
    b = ArrayPartition(randn(size(y.x[1])...), randn(size(y.x[2])...))
    @test dot(opV * x, b) ≈ dot(x, opV' * b)
end

@testitem "VCAT: a block whose codomain is an ArrayPartition" tags = [:calculus, :VCAT] setup = [TestUtils] begin
    using Random, AbstractOperators, LinearAlgebra
    Random.seed!(0)

    # A Compose ending in a VCAT has a two-part codomain; it is not flattened, so it takes two
    # consecutive slots of the outer VCAT's codomain.
    n, m1, m2, m3 = 5, 4, 7, 3
    A1, A2, A3 = randn(m1, n), randn(m2, n), randn(m3, n)
    W1, W2 = randn(m1, m1), randn(m2, m2)
    block = DCAT(MatrixOp(W1), MatrixOp(W2)) * VCAT(MatrixOp(A1), MatrixOp(A2))
    @test ndoms(block, 1) == 2
    x = randn(n)
    for (V, expected, sizes) in (
            (VCAT(block, MatrixOp(A3)), ArrayPartition(W1 * A1 * x, W2 * A2 * x, A3 * x), ((m1,), (m2,), (m3,))),
            (VCAT(MatrixOp(A3), block), ArrayPartition(A3 * x, W1 * A1 * x, W2 * A2 * x), ((m3,), (m1,), (m2,))),
        )
        @test ndoms(V, 1) == 3
        @test size(V) == (sizes, (n,))
        @test codomain_type(V) == (Float64, Float64, Float64)
        y = test_op(V, x, ArrayPartition(map(s -> randn(s), sizes)...), verb)
        @test y ≈ expected
        # The accumulating forms reach every part of the multi-part block.
        z = ArrayPartition(map(s -> randn(s), sizes)...)
        z0 = copy(z)
        mul!(z, V, x, 2.0, 0.5)
        @test z ≈ 2 .* expected .+ 0.5 .* z0
        b = ArrayPartition(map(s -> randn(s), sizes)...)
        u = randn(n)
        u0 = copy(u)
        mul!(u, V', b, 2.0, 0.5)
        @test u ≈ 2 .* (V' * b) .+ 0.5 .* u0
    end
end
