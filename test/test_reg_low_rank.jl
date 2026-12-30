using TestItems

@testitem "LowRank regularization" tags = [:regularization, :low_rank] setup = [RegTestSetup] begin
    using LinearAlgebra
    using Ristretto.ProximalOperators: prox!, preallocate
    @testset "Constructor" begin
        reg = LowRank(0.1)
        @test reg.λ == 0.1
        @test isnothing(reg.column_dim)

        reg2 = LowRank(0.2; column_dim = 3)
        @test reg2.column_dim == 3

        @test_throws ArgumentError LowRank(0.1; column_dim = -1)

        @test reg.max_rank === nothing
        @test_throws "LowRank requires exactly one of `λ` (penalty) or `max_rank` (constraint)" LowRank()
        @test_throws "LowRank requires exactly one of" LowRank(0.1; max_rank = 2)
        @test_throws "max_rank must be positive" LowRank(; max_rank = 0)

        constraint = LowRank(; max_rank = 2, column_dim = :time)
        @test constraint.λ === nothing
        @test Ristretto.scale_regularization(constraint, 10.0) === constraint
        bound = Ristretto.bind_dimensions(constraint, (:x, :y, :time))
        @test bound.max_rank == 2 && bound.column_dim == 3 && bound.λ === nothing
        @test Ristretto.scale_regularization(LowRank(0.1; column_dim = 3), 10.0).λ ≈ 1.0
        @test Ristretto.scale_regularization(LowRank(0.2), 2.0).λ ≈ 0.4
        @test_throws "LowRank requires a scalar λ" LowRank(fill(0.1, 3))
    end

    @testset "get_operator" for threaded in [false, true]
        x = randn(Float64, 8, 8, 10)
        reg = LowRank(0.1; column_dim = 3)
        op = get_operator(reg, x; threaded)
        # Should reshape to Casorati matrix: (8*8, 10)
        @test size(op, 1) == (64, 10)
        @test size(op, 2) == size(x)
        result = op * x
        @test size(result) == (64, 10)
    end

    @testset "get_operator with batch dims" for threaded in [false, true]
        x = randn(Float64, 8, 8, 10, 3)
        reg = LowRank(0.1; column_dim = 3)
        op = get_operator(reg, x; threaded)
        @test size(op, 1) == (64, 10, 3)
        result = op * x
        @test size(result) == (64, 10, 3)
    end

    @testset "materialize" begin
        x = Variable(randn(8, 8, 10))
        reg = LowRank(0.1; column_dim = 3)
        term = Ristretto.materialize(reg, x; threaded = false)
        @test term isa StructuredOptimization.Term
        casorati = get_operator(reg, ~x; threaded = false) * ~x
        @test term.lambda * term.f(casorati) ≈ 0.1 * sum(svdvals(reshape(~x, 64, 10)))
    end

    # With dimensions after `column_dim` the penalty is one nuclear norm per batch index, so
    # `NuclearNorm` is only ever handed a Casorati matrix, never the whole `(space, time, batch...)` array.
    @testset "batch dims: one Casorati matrix per batch index" for threaded in [false, true]
        x = randn(ComplexF64, 6, 5, 4, 3, 2)
        casorati(k...) = reshape(x[:, :, :, k...], 30, 4)
        expected = 0.1 * sum(sum(svdvals(casorati(k...))) for k in Iterators.product(1:3, 1:2))
        @test Ristretto.calculate(LowRank(0.1; column_dim = 3), x; threaded) ≈ expected
        f = Ristretto.materialize(LowRank(0.1; column_dim = 3), Variable(copy(x)); threaded).f
        X = Ristretto.get_operator(LowRank(0.1; column_dim = 3), x; threaded) * x
        # Both the allocating prox and the preallocated one a solver uses, whose buffers
        # `NuclearNorm` sizes for one slice.
        for g in (f, preallocate(f, X))
            Y = similar(X)
            @test prox!(Y, g, X, 1.0) ≈ 0.1 * sum(sum(max.(svdvals(casorati(k...)) .- 0.1, 0)) for k in Iterators.product(1:3, 1:2))
            for k in Iterators.product(1:3, 1:2)
                F = svd(casorati(k...))
                @test Y[:, :, k...] ≈ F.U * Diagonal(max.(F.S .- 0.1, 0)) * F.Vt
            end
        end
        r = Ristretto.materialize(LowRank(; max_rank = 1, column_dim = 3), Variable(copy(x)); threaded).f
        R = similar(X)
        prox!(R, preallocate(r, X), X, 1.0)
        @test all(rank(R[:, :, k...]; atol = 1.0e-8) == 1 for k in Iterators.product(1:3, 1:2))
    end

    @testset "batch dims: reconstruct with a coupled batch dimension" begin
        # A temporal term along the batch dimension keeps it from being split into tasks, so the
        # low-rank term sees the batch dimension itself.
        x = rand(ComplexF32, 8, 8, 4, 3)
        acq = AcquisitionInfo(is3D = false, image_size = (8, 8), subsampling = (:, trues(8)))
        data = simulate_acquisition(x, acq; inverse_crime_check = false, keep_sensitivity_maps = true)
        regs = (LowRank(0.01; column_dim = 3), TemporalTotalVariation(0.01; time_dim = 4))
        rec = reconstruct(data, IterativeReconstruction(regs...; maxit = 5); verbosity = Silent())
        @test size(rec) == size(x)
    end

    @testset "get_affected_dims" begin
        reg = LowRank(0.1; column_dim = 3)
        @test Ristretto.get_affected_dims(reg, 1:4) == 1:3

        reg_named = LowRank(0.1; column_dim = :time)
        dims_named = Ristretto.get_affected_dims(reg_named, (:x, :y, :time, :coil))
        @test dims_named == (:x, :y, :time)
    end

    @testset "row_dims and column_dim" begin
        @test_throws "`row_dims` must be positive" LowRank(0.1; row_dims = 0)
        @test_throws "`row_dims` lists a dimension twice" LowRank(0.1; row_dims = (:x, :x))
        @test_throws "is also among `row_dims" LowRank(0.1; row_dims = (:x, :time), column_dim = :time)
        @test_throws "`row_dims` must be nothing" LowRank(0.1; row_dims = (:x, 2))

        # In `reconstruct` the rows default to the spatial dimensions, so a dimension between
        # them and the column is a batch dimension.
        reg = Ristretto.default_spatial_dims(LowRank(0.1; column_dim = :time), 2)
        @test reg.row_dims == 2
        @test Ristretto.get_affected_dims(reg, (:x, :y, :echo, :time)) == (:x, :y, :time)
        joint = LowRank(0.1; row_dims = (:x, :y, :echo), column_dim = :time)
        @test Ristretto.default_spatial_dims(joint, 2) === joint
        @test Ristretto.get_affected_dims(joint, (:x, :y, :echo, :time)) == (:x, :y, :echo, :time)

        # A dimension between the rows and the column is moved behind them.
        x = NamedDimsArray{(:x, :y, :echo, :time)}(rand(ComplexF32, 4, 4, 2, 3))
        op = get_operator(reg, x; threaded = false)
        @test size(op, 1) == (16, 3, 2)
        @test dimnames(op * x) == (:space, :time, :echo)
        @test (op * x)[:, :, 2] == reshape(parent(x)[:, :, 2, :], 16, 3)
        @test op' * (op * x) ≈ x
        op = get_operator(joint, x; threaded = false)
        @test size(op, 1) == (32, 3)
        @test Ristretto.bind_dimensions(joint, dimnames(x)).row_dims == (1, 2, 3)
        @test Ristretto.bind_dimensions(reg, dimnames(x)).column_dim == 4
    end

    @testset "a dimension before column_dim is split into tasks" begin
        # A multi-echo cine with the echoes before the frames is solved as one task per echo, the
        # same model as with the echoes after the frames.
        img = NamedDimsArray{(:x, :y, :echo, :time)}(rand(ComplexF32, 12, 12, 2, 5))
        smaps = NamedDimsArray{(:x, :y, :coil)}(rand(ComplexF32, 12, 12, 3))
        sim(im) = simulate_acquisition(
            im, AcquisitionInfo(is3D = false, sensitivity_maps = smaps);
            inverse_crime_check = false, keep_sensitivity_maps = true
        )
        inner = sim(img)
        outer = sim(NamedDimsArray{(:x, :y, :time, :echo)}(permutedims(parent(img), (1, 2, 4, 3))))
        method = IterativeReconstruction(LowRank(0.05f0; column_dim = :time); maxit = 10)
        plan = Ristretto.get_task_splitting_plan(inner, method, ReconstructionConfig(; verbosity = Silent()))
        @test plan !== nothing && plan.variable_batch_dims == (3,)
        rec_inner = reconstruct(inner, method; verbosity = Silent())
        rec_outer = reconstruct(outer, method; verbosity = Silent())
        @test dimnames(rec_inner) == (:x, :y, :echo, :time)
        @test parent(rec_inner) ≈ permutedims(parent(rec_outer), (1, 2, 4, 3)) rtol = 1.0e-3
    end

    @testset "a batch dimension before column_dim: split, unsplit, named or not" begin
        # Of rank 2 per echo, so that the projection onto the rank ball is well conditioned; its
        # truncated SVD starts from a random vector, hence the tolerance.
        img = stack(reshape(rand(ComplexF32, 64, 2) * rand(ComplexF32, 2, 5), 8, 8, 5) for _ in 1:2; dims = 3)
        smaps = rand(ComplexF32, 8, 8, 3)
        sim(im, maps) = simulate_acquisition(
            im, AcquisitionInfo(is3D = false, image_size = (8, 8), sensitivity_maps = maps);
            inverse_crime_check = false, keep_sensitivity_maps = true
        )
        plain = sim(img, smaps)
        named = sim(NamedDimsArray{(:x, :y, :echo, :time)}(img), NamedDimsArray{(:x, :y, :coil)}(smaps))
        rec(acq, regs...; kwargs...) = unname(
            reconstruct(
                acq, IterativeReconstruction(regs...; algorithm = Ristretto.ProximalAlgorithms.ForwardBackward(), maxit = 40, reltol = 0);
                verbosity = Silent(), scaling = NoScaling(), kwargs...
            )
        )
        for term in (
                column_dim -> LowRank(0.5f0; column_dim),
                column_dim -> LowRank(; max_rank = 2, column_dim),
                column_dim -> LocallyLowRank(0.5f0; block_size = 4, column_dim),
                column_dim -> MultiScaleLowRank(0.5f0; block_sizes = (4, 8), column_dim),
            )
            split = rec(named, term(:time))
            @test rec(named, term(4)) ≈ split rtol = 1.0e-3
            @test rec(plain, term(4)) ≈ split rtol = 1.0e-3
            @test rec(named, term(:time); disable_task_splitting = true) ≈ split rtol = 1.0e-3
            @test rec(plain, term(4); disable_task_splitting = true) ≈ split rtol = 1.0e-3
        end
        for (term, by_name) in (
                (TemporalTotalVariation(0.1f0; time_dim = 4), TemporalTotalVariation(0.1f0)),
                (L1TemporalFourier(0.1f0; time_dim = 4), L1TemporalFourier(0.1f0)),
                (JointSparsity(0.1f0; group_dim = 4), JointSparsity(0.1f0; group_dim = :time)),
            )
            method(t) = IterativeReconstruction(t; algorithm = ADMM(), maxit = 5)
            @test unname(reconstruct(plain, method(term); verbosity = Silent())) ≈
                unname(reconstruct(named, method(by_name); verbosity = Silent()))
        end
        # Components and a temporal subspace carry dimension indices of their own.
        components(d) = (Component(:l, LowRank(0.5f0; column_dim = d)), Component(:s, L1TemporalFourier(0.1f0; time_dim = d)))
        @test rec(plain, components(4)...) ≈ rec(named, components(:time)...)
        basis = ComplexF32.(Matrix(qr(rand(5, 2)).Q)[:, 1:2])
        subspace(acq, d) = unname(
            reconstruct(
                acq, IterativeReconstruction(L2Image(0.01f0); signal_model = TemporalBasis(basis; time_dim = d), maxit = 5);
                verbosity = Silent()
            )
        )
        @test subspace(plain, 4) ≈ subspace(named, :time)
    end

    @testset "row_dims and coil_dim given as indices follow a split" begin
        # Dimension 3 is dropped.
        reg = Ristretto._drop_dims(LowRank(0.1; row_dims = (1, 2, 4), column_dim = 5), (3,))
        @test reg.row_dims == (1, 2, 3) && reg.column_dim == 4
        block = LocallyLowRank(0.1; block_size = 4, row_dims = 2, column_dim = 4, coil_dim = 3)
        @test Ristretto._drop_dims(block, (3,)).coil_dim === nothing
        @test Ristretto._drop_dims(block, (3,)).row_dims == 2
        @test Ristretto._drop_dims(LowRank(0.1; column_dim = :time), (3,)).column_dim == :time
    end

    @testset "LowRank prevents task splitting across time" begin
        nx, ny, nt = 8, 8, 5
        ksp = NamedDimsArray{(:kx, :ky, :time)}(rand(ComplexF32, nx, ny, nt))
        acq = AcquisitionInfo(ksp)
        config = ReconstructionConfig(; verbosity = Silent())

        plan_noreg = Ristretto.get_task_splitting_plan(acq, DirectReconstruction(), config)
        @test !isnothing(plan_noreg) # :time is a batch dim without regularization

        reg = LowRank(0.1; column_dim = :time)
        plan = Ristretto.get_task_splitting_plan(acq, IterativeReconstruction(reg), config)
        @test isnothing(plan) # LowRank couples the time dimension
    end
end

@testitem "LowRank rank constraint" tags = [:regularization, :low_rank] setup = [RegTestSetup] begin
    @testset "Constructor" begin
        reg = LowRank(; max_rank = 5)
        @test reg.max_rank == 5
        @test isnothing(reg.column_dim)

        @test_throws ArgumentError LowRank(; max_rank = 0)
        @test_throws ArgumentError LowRank(; max_rank = -1)
    end

    @testset "a zero matrix satisfies the constraint" begin
        @test calculate(LowRank(; max_rank = 1, column_dim = 3), zeros(4, 4, 3)) == 0
        @test calculate(LowRank(; max_rank = 1, column_dim = 3), zeros(ComplexF32, 4, 4, 3)) == 0
    end

    @testset "get_operator" for threaded in [false, true]
        x = randn(Float64, 8, 8, 10)
        reg = LowRank(; max_rank = 3, column_dim = 3)
        op = get_operator(reg, x; threaded)
        @test size(op, 1) == (64, 10)
        @test size(op, 2) == size(x)
    end

    @testset "materialize" begin
        x = Variable(Float64, 8, 8, 10)
        reg = LowRank(; max_rank = 3, column_dim = 3)
        term = Ristretto.materialize(reg, x; threaded = false)
        @test term isa StructuredOptimization.Term
        # The indicator of the rank ball: zero on a rank-3 Casorati matrix, infinite on a full-rank one.
        op = get_operator(reg, randn(8, 8, 10); threaded = false)
        rank3 = reshape(randn(64, 3) * randn(3, 10), 8, 8, 10)
        @test term.f(op * rank3) == 0
        @test term.f(op * randn(8, 8, 10)) == Inf
    end

    @testset "reconstruct end-to-end" begin
        # The rank constraint parses only as a proximable term (`IndBallRank` has an exact prox);
        # otherwise no solver accepts the problem.
        using NamedDims
        x = NamedDimsArray{(:x, :y, :time)}(rand(ComplexF32, 16, 16, 6))
        acq = AcquisitionInfo(is3D = false, image_size = (16, 16), subsampling = (:, trues(16)))
        data = simulate_acquisition(x, acq; inverse_crime_check = false, keep_sensitivity_maps = true)
        rec = reconstruct(data, IterativeReconstruction(LowRank(; max_rank = 2, column_dim = :time); maxit = 5); verbosity = Silent())
        @test size(rec) == size(x)
    end
end

@testitem "LocallyLowRank regularization" tags = [:regularization, :low_rank] setup = [RegTestSetup, ProxOf] begin
    using LinearAlgebra
    using Random: Xoshiro

    function reference_llr(x, λ, block_size, nt)
        value = 0.0
        for i in 1:block_size[1]:size(x, 1), j in 1:block_size[2]:size(x, 2)
            irange = i:min(i + block_size[1] - 1, size(x, 1))
            jrange = j:min(j + block_size[2] - 1, size(x, 2))
            M = reshape(x[irange, jrange, :], length(irange) * length(jrange), nt)
            value += λ * sum(svdvals(M))
        end
        return value
    end

    @testset "Constructor" begin
        reg = LocallyLowRank(0.1; block_size = 4)
        @test reg.λ == 0.1
        @test reg.block_size == 4
        @test isnothing(reg.column_dim)
        @test LocallyLowRank(0.1; block_size = (4, 2), column_dim = 3).block_size == (4, 2)
        @test_throws ArgumentError LocallyLowRank(0.1; block_size = 0)
        @test_throws ArgumentError LocallyLowRank(0.1; block_size = 4, column_dim = -1)
    end

    @testset "row_dims default and the coil axis" begin
        reg = Ristretto.default_spatial_dims(LocallyLowRank(0.1; block_size = 4, column_dim = :time), 2)
        # A coil axis before the column joins the rows; a slice axis is a batch dimension.
        @test Ristretto.get_affected_dims(reg, (:x, :y, :coil, :time)) == (:x, :y, :coil, :time)
        @test Ristretto.get_affected_dims(reg, (:x, :y, :z, :time)) == (:x, :y, :time)
        @test Ristretto.get_affected_dims(reg, (:x, :y, :time, :coil)) == (:x, :y, :time)
        mslr = Ristretto.default_spatial_dims(MultiScaleLowRank(0.1; block_sizes = (2, 4), column_dim = :time), 2)
        @test Ristretto.get_affected_dims(mslr, (:x, :y, :z, :time)) == (:x, :y, :time)
    end

    @testset "get_operator" for threaded in [false, true]
        x = randn(8, 8, 4)
        op = get_operator(LocallyLowRank(0.1; block_size = 4, column_dim = 3), x; threaded)
        @test op isa Eye
        @test op * x ≈ x
    end

    @testset "materialize matches blockwise nuclear norms" for threaded in [false, true]
        x = randn(ComplexF64, 8, 6, 4)
        λ = 0.1
        reg = LocallyLowRank(λ; block_size = (4, 3), column_dim = 3)
        @test Ristretto.calculate(reg, x; threaded) ≈ reference_llr(x, λ, (4, 3), 4)
    end

    @testset "incomplete boundary blocks" begin
        x = randn(7, 5, 3)
        λ = 0.2
        reg = LocallyLowRank(λ; block_size = 4, column_dim = 3)
        @test Ristretto.calculate(reg, x; threaded = false) ≈ reference_llr(x, λ, (4, 4), 3)
    end

    @testset "batch dimensions are handled independently" begin
        x = randn(4, 4, 3, 2)
        λ = 0.15
        reg = LocallyLowRank(λ; block_size = 4, column_dim = 3)
        expected = reference_llr(x[:, :, :, 1], λ, (4, 4), 3) + reference_llr(x[:, :, :, 2], λ, (4, 4), 3)
        @test Ristretto.calculate(reg, x; threaded = false) ≈ expected
    end

    @testset "prox is exact blockwise singular value thresholding" for threaded in [false, true]
        x = randn(ComplexF64, 8, 4, 3)
        λ, γ = 0.1, 0.7
        reg = LocallyLowRank(λ; block_size = 4, column_dim = 3)
        var = Variable(x)
        term = Ristretto.materialize(reg, var; threaded)
        f = SO.weighted_function(term)
        y = similar(x)
        fy = PC.prox!(y, f, x, γ)

        expected = similar(x)
        expected_value = 0.0
        for i in 1:4:8, j in 1:4:4
            M = reshape(x[i:(i + 3), j:min(j + 3, 4), :], :, 3)
            F = svd(M)
            σ = max.(0.0, F.S .- λ * γ)
            expected[i:(i + 3), j:min(j + 3, 4), :] = reshape(F.U * Diagonal(σ) * F.Vt, 4, :, 3)
            expected_value += λ * sum(σ)
        end
        @test y ≈ expected
        @test fy ≈ expected_value
    end

    @testset "NamedDimsArray input" begin
        x = NamedDimsArray{(:x, :y, :time)}(randn(4, 4, 3))
        reg = LocallyLowRank(0.1; block_size = 2, column_dim = :time)
        op = get_operator(reg, x; threaded = false)
        @test op isa Ristretto.NamedDimsOp
        @test Ristretto.calculate(reg, x; threaded = false) ≈
            reference_llr(unname(x), 0.1, (2, 2), 3)
    end

    @testset "get_affected_dims couples space and time" begin
        reg = LocallyLowRank(0.1f0; block_size = 4, column_dim = 3)
        @test Ristretto.get_affected_dims(reg, 1:3) == 1:3
        reg_named = LocallyLowRank(0.1f0; block_size = 4, column_dim = :time)
        @test Ristretto.get_affected_dims(reg_named, (:x, :y, :time)) == (:x, :y, :time)
    end

    @testset "block size validation" begin
        x = Variable(randn(4, 4, 2))
        reg = LocallyLowRank(0.1; block_size = 8, column_dim = 3)
        @test_throws ArgumentError Ristretto.materialize(reg, x; threaded = false)
        reg_wrong_rank = LocallyLowRank(0.1; block_size = (4, 4, 4), column_dim = 3)
        @test_throws ArgumentError Ristretto.materialize(reg_wrong_rank, x; threaded = false)
    end

    @testset "coil axis is stacked jointly, not split into blocks" begin
        bs = Ristretto._llr_block_size
        # the coil axis (3) always gets one full-extent block; the requested size names the other axes
        @test bs(8, (80, 80, 1), 3) == (8, 8, 1)
        @test bs(8, (80, 80, 4), 3) == (8, 8, 4)
        @test bs((8, 4), (80, 80, 4), 3) == (8, 4, 4)
        @test bs((8, 8, 1), (80, 80, 4), 3) == (8, 8, 1)   # full tuple taken as given: per-coil blocks
        @test_throws ArgumentError bs(8, (80, 80, 4))      # without a coil axis every dimension is spatial
        @test_throws ArgumentError bs((8,), (80, 80, 4), 3)

        named = (:x, :y, :coil, :time)
        reg = bind_dimensions(LocallyLowRank(0.3; block_size = 4), named)
        @test reg.coil_dim == 3
        @test bind_dimensions(LocallyLowRank(0.3; block_size = 4), (:x, :y, :time)).coil_dim === nothing
        x = randn(ComplexF64, 8, 8, 5, 6)
        # joint: every 4×4 tile stacks its voxels of all 5 coils into one Casorati matrix
        (y, f) = prox_of(reg, x, 0.7)
        (y_ref, f_ref) = prox_of(LocallyLowRank(0.3; block_size = (4, 4, 5), column_dim = 4, coil_dim = nothing), x, 0.7)
        @test y ≈ y_ref
        @test f ≈ f_ref
        # batched: an explicit coil entry of 1 regularizes every coil on its own
        reg_b = bind_dimensions(LocallyLowRank(0.3; block_size = (4, 4, 1)), named)
        (y_b, f_b) = prox_of(reg_b, x, 0.7)
        per_coil = [prox_of(LocallyLowRank(0.3; block_size = 4, column_dim = 3), x[:, :, c, :], 0.7) for c in 1:5]
        @test y_b ≈ permutedims(cat((first(p) for p in per_coil)...; dims = 4), (1, 2, 4, 3))
        @test f_b ≈ sum(last, per_coil)
        # single coil: identical to the image without a coil axis
        x1 = x[:, :, 1:1, :]
        (y1, f1) = prox_of(reg, x1, 0.7)
        (y2, f2) = prox_of(LocallyLowRank(0.3; block_size = 4, column_dim = 3), x[:, :, 1, :], 0.7)
        @test dropdims(y1; dims = 3) ≈ y2
        @test f1 ≈ f2
        # a shifted grid wraps the coil block onto itself, which only reorders rows
        # (same draws as an explicit full-extent coil block)
        reg_s = bind_dimensions(LocallyLowRank(0.3; block_size = 4, shift = :fixed, rng = Xoshiro(5)), named)
        ref_s = LocallyLowRank(
            0.3; block_size = (4, 4, 5), column_dim = 4, coil_dim = nothing, shift = :fixed, rng = Xoshiro(5)
        )
        @test first(prox_of(reg_s, x, 0.7)) ≈ first(prox_of(ref_s, x, 0.7))
        @test calculate(reg, NamedDimsArray{named}(x)) ≈ calculate(
            LocallyLowRank(0.3; block_size = (4, 4, 5), column_dim = 4, coil_dim = nothing), x
        )
    end

    @testset "scale_regularization" begin
        reg = Ristretto.scale_regularization(
            LocallyLowRank(0.2; block_size = 4, column_dim = 3), 2.5
        )
        @test reg.λ ≈ 0.5
        @test reg.block_size == 4
        @test reg.column_dim == 3
        @test reg.shift == :none
    end
end

@testitem "LocallyLowRank regularization: device runs" tags = [:regularization, :gpu, :low_rank, :slow] setup = [RegTestSetup, ProxOf, GpuEnvSetup, GpuHelpers] begin
    using Random: Xoshiro

    # The device prox gathers every block at once and thresholds them in one batch; blocks of
    # edge 4 do not tile 12 × 10, so the zero-padded edge blocks are covered too.
    @testset "on a device" begin
        x = randn(ComplexF32, 12, 10, 6, 2)
        # Each call builds its own regularizer so that a shifted grid draws the same origin on
        # the host and on the device.
        for make_reg in (
                () -> LocallyLowRank(0.3f0; block_size = 4, column_dim = 3),
                () -> LocallyLowRank(0.3f0; block_size = (2, 5), column_dim = 3, shift = :fixed, rng = Xoshiro(3)),
                () -> LocallyLowRank(0.3f0; block_size = 2, column_dim = 3),
            )
            test_on_devices(x -> prox_of(make_reg(), x, 0.7f0), x; backends = all_backends())
        end
    end

    # A CUDA device picks its batched solver by slice shape: a full SVD of slices up to 32 × 32,
    # an eigendecomposition of the short side's Gram matrix when only one side fits, and the
    # generic device path otherwise. Every shape must agree with the host. The CPU backends take
    # the generic path whatever the shape, so they run one complex and one real case.
    @testset "batched singular value thresholding on a device: $(size(A))" for (A, backends) in (
            (randn(ComplexF32, 16, 6, 5), all_backends()), (randn(Float32, 64, 6, 5), all_backends()),
            (randn(ComplexF32, 6, 64, 5), fft_backends()), (randn(ComplexF32, 40, 36, 2), fft_backends()),
        )
        # The thresholded slices, then the thresholded and the plain nuclear norms, on A's storage.
        function svt(A)
            B = copy(A)
            thresholded = Ristretto.ProximalOperators.batched_svt!(B, 1.0f0)
            nuclear = Ristretto.ProximalOperators.batched_nuclear_norm(A)
            return vcat(vec(B), copyto!(similar(B, 2), eltype(A)[thresholded, nuclear]))
        end
        test_on_devices(svt, A; backends)
    end
end

@testitem "LocallyLowRank grid shifts" tags = [:regularization, :low_rank] setup = [RegTestSetup, ProxOf] begin
    using LinearAlgebra
    using Random

    @testset "Constructor" begin
        @test LocallyLowRank(0.1; block_size = 4).shift == :none
        @test LocallyLowRank(0.1; block_size = 4, shift = :random).shift == :random
        @test_throws "shift must be :none, :fixed or :random, got :sometimes" LocallyLowRank(0.1; block_size = 4, shift = :sometimes)
    end

    @testset "a shifted grid is exactly the unshifted grid on a circularly shifted image" begin
        x = randn(MersenneTwister(11), ComplexF64, 8, 8, 5)
        unshifted = LocallyLowRank(0.3; block_size = 4, column_dim = 3)
        shifted = LocallyLowRank(0.3; block_size = 4, column_dim = 3, shift = :fixed, rng = MersenneTwister(7))
        f = functions_of(shifted, x)
        offset = f.offset[]
        @test offset != (0, 0)   # the seed above must actually produce a shift for this test to mean anything

        y = similar(x)
        PC.prox!(y, f, x, 1.0)
        # The wrapped tiling is still a permutation of the voxels, so shifting the image by -offset,
        # applying the unshifted prox and shifting back must reproduce it bit for bit.
        rolled = circshift(x, (-offset[1], -offset[2], 0))
        expected = circshift(first(prox_of(unshifted, rolled)), (offset[1], offset[2], 0))
        @test y ≈ expected
    end

    @testset "a shifted grid needs a divisible image" begin
        x = Variable(randn(7, 8, 3))
        reg = LocallyLowRank(0.1; block_size = 4, column_dim = 3, shift = :fixed)
        @test_throws ArgumentError Ristretto.materialize(reg, x; threaded = false)
    end

    @testset "shift=:random redraws the origin on every prox call" begin
        x = randn(MersenneTwister(3), 8, 8, 4)
        reg = LocallyLowRank(0.3; block_size = 4, column_dim = 3, shift = :random, rng = MersenneTwister(5))
        f = functions_of(reg, x)
        y = similar(x)
        offsets = map(1:12) do _
            PC.prox!(y, f, x, 1.0)
            f.offset[]
        end
        @test length(unique(offsets)) > 1
    end

    @testset "scale_regularization keeps the shift policy" begin
        reg = Ristretto.scale_regularization(
            LocallyLowRank(0.2; block_size = 4, column_dim = 3, shift = :random), 2.0
        )
        @test reg.λ ≈ 0.4
        @test reg.shift == :random
    end
end

@testitem "MultiScaleLowRank regularization" tags = [:regularization, :low_rank] setup = [RegTestSetup, ProxOf] begin
    using LinearAlgebra

    @testset "Constructor" begin
        reg = MultiScaleLowRank(0.1; block_sizes = (4, 8))
        @test reg.λ == 0.1
        @test reg.block_sizes == (4, 8)
        @test reg.weights === nothing
        @test_throws ArgumentError MultiScaleLowRank(0.1; block_sizes = ())
        @test_throws ArgumentError MultiScaleLowRank(0.1; block_sizes = (4, 0))
        @test_throws ArgumentError MultiScaleLowRank(0.1; block_sizes = (4, 8), weights = [1.0])
        @test_throws "shift must be :none, :fixed or :random, got :maybe" MultiScaleLowRank(0.1; block_sizes = (4,), shift = :maybe)

        reg_vec = MultiScaleLowRank([0.1, 0.2]; block_sizes = (4, 8))
        @test reg_vec.λ == [0.1, 0.2]
        @test_throws ArgumentError MultiScaleLowRank([0.1, 0.2, 0.3]; block_sizes = (4, 8))
        @test_throws ArgumentError MultiScaleLowRank("bogus"; block_sizes = (4, 8))

        @test_throws "weights must be non-negative" MultiScaleLowRank(0.1; block_sizes = (2, 4), weights = (1.5, -0.5))
        @test_throws "weights must sum to 1" MultiScaleLowRank(0.1; block_sizes = (2, 4), weights = (0.5, 0.6))
        @test MultiScaleLowRank(0.1; block_sizes = (2, 4), weights = (0.25, 0.75)).weights == (0.25, 0.75)
    end

    @testset "per-scale λ gives each scale its own threshold" for threaded in [false, true]
        x = randn(ComplexF64, 8, 8, 5)
        scales = (4, 8)
        λs = [0.1, 0.4]
        mslr = MultiScaleLowRank(λs; block_sizes = scales, column_dim = 3)
        expected_value = sum(
            Ristretto.calculate(LocallyLowRank(λ; block_size = b, column_dim = 3), x) / 2
                for (λ, b) in zip(λs, scales)
        )
        @test Ristretto.calculate(mslr, x; threaded) ≈ expected_value

        expected_prox = sum(
            (1 / 2) .* first(prox_of(LocallyLowRank(λ; block_size = b, column_dim = 3), x, 0.7))
                for (λ, b) in zip(λs, scales)
        )
        @test first(prox_of(mslr, x, 0.7)) ≈ expected_prox

        # A uniform vector must match the scalar form exactly.
        mslr_uniform_vec = MultiScaleLowRank(fill(0.3, length(scales)); block_sizes = scales, column_dim = 3)
        mslr_scalar = MultiScaleLowRank(0.3; block_sizes = scales, column_dim = 3)
        @test Ristretto.calculate(mslr_uniform_vec, x; threaded) ≈
            Ristretto.calculate(mslr_scalar, x; threaded)
    end

    @testset "get_operator" begin
        x = randn(8, 8, 4)
        reg = MultiScaleLowRank(0.1; block_sizes = (4, 8), column_dim = 3)
        op = get_operator(reg, x; threaded = false)
        @test op isa AbstractOperators.Eye
        @test size(op) == (size(x), size(x))
    end

    @testset "a single scale reduces to LocallyLowRank" for threaded in [false, true]
        x = randn(ComplexF64, 8, 8, 5)
        mslr = MultiScaleLowRank(0.3; block_sizes = (4,), column_dim = 3)
        llr = LocallyLowRank(0.3; block_size = 4, column_dim = 3)
        @test Ristretto.calculate(mslr, x; threaded) ≈
            Ristretto.calculate(llr, x; threaded)
        @test first(prox_of(mslr, x)) ≈ first(prox_of(llr, x))
    end

    @testset "coil axis is stacked jointly at every scale" begin
        x = randn(ComplexF64, 8, 8, 3, 4)
        reg = bind_dimensions(MultiScaleLowRank(0.3; block_sizes = (2, 4)), (:x, :y, :coil, :time))
        ref = MultiScaleLowRank(0.3; block_sizes = ((2, 2, 3), (4, 4, 3)), column_dim = 4, coil_dim = nothing)
        (y, f), (y_ref, f_ref) = prox_of(reg, x, 0.7), prox_of(ref, x, 0.7)
        @test y ≈ y_ref
        @test f ≈ f_ref
    end

    @testset "the prox is the weighted average of the per-scale proxes" begin
        x = randn(ComplexF64, 8, 8, 5)
        scales = (2, 4, 8)
        weights = [0.2, 0.5, 0.3]
        mslr = MultiScaleLowRank(0.3; block_sizes = scales, column_dim = 3, weights)
        expected = sum(
            w .* first(prox_of(LocallyLowRank(0.3; block_size = b, column_dim = 3), x, 0.7))
                for (w, b) in zip(weights, scales)
        )
        @test first(prox_of(mslr, x, 0.7)) ≈ expected
    end

    @testset "the value is the weighted average of the per-scale penalties" begin
        x = randn(8, 8, 4)
        scales = (4, 8)
        mslr = MultiScaleLowRank(0.2; block_sizes = scales, column_dim = 3)
        expected = sum(
            Ristretto.calculate(LocallyLowRank(0.2; block_size = b, column_dim = 3), x) / 2
                for b in scales
        )
        @test Ristretto.calculate(mslr, x) ≈ expected
    end

    @testset "get_affected_dims couples space and time" begin
        reg = MultiScaleLowRank(0.1; block_sizes = (2, 4), column_dim = 3)
        @test Ristretto.get_affected_dims(reg, 1:4) == 1:3
    end

    @testset "scale_regularization" begin
        reg = Ristretto.scale_regularization(
            MultiScaleLowRank(0.2; block_sizes = (4, 8), column_dim = 3), 2.5
        )
        @test reg.λ ≈ 0.5
        @test reg.block_sizes == (4, 8)

        reg_vec = Ristretto.scale_regularization(
            MultiScaleLowRank([0.2, 0.4]; block_sizes = (4, 8), column_dim = 3), 2.5
        )
        @test reg_vec.λ ≈ [0.5, 1.0]
        @test reg_vec.block_sizes == (4, 8)
    end
end

@testitem "Low-rank terms leave the user's rng untouched" tags = [:regularization, :low_rank] setup = [RegTestSetup] begin
    using Random
    using Ristretto.StructuredOptimization
    using Ristretto.ProximalCore: prox!
    x = randn(8, 8, 4)
    for reg in (
            LocallyLowRank(0.3; block_size = 4, column_dim = 3, shift = :random, rng = Xoshiro(5)),
            MultiScaleLowRank(0.3; block_sizes = (2, 4), column_dim = 3, shift = :random, rng = Xoshiro(5)),
        )
        before = copy(reg.rng)
        f = Ristretto.materialize(reg, Variable(copy(x)); threaded = false).f
        prox!(similar(x), f, x, 1.0)
        @test reg.rng == before
    end
end

@testitem "POGM is refused with a randomly shifted block grid" tags = [:regularization, :reconstruction, :low_rank] begin
    using Ristretto
    llr = LocallyLowRank(0.1; block_size = 4, column_dim = 3, shift = :random)
    mslr = MultiScaleLowRank(0.1; block_sizes = (2, 4), column_dim = 3, shift = :random)
    for reg in (llr, mslr)
        @test_throws "pass `algorithm = FISTA()`" IterativeReconstruction(reg; algorithm = POGM())
        @test_throws "POGM is among the default algorithms" IterativeReconstruction(reg)
        @test_throws "POGM" IterativeReconstruction(Component(:lowrank, reg); algorithm = POGM())
        @test IterativeReconstruction(reg; algorithm = FISTA()).algorithm isa typeof(FISTA())
    end
    @test IterativeReconstruction(LocallyLowRank(0.1; block_size = 4, shift = :fixed); algorithm = POGM()) isa IterativeReconstruction
end
