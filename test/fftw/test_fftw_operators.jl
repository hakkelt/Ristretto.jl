@testitem "DCT" tags = [:fftw, :DCT] setup = [TestUtils] begin
    using AbstractOperators
    using FFTW, LinearAlgebra, Random, FFTWOperators
    using AbstractOperators: is_linear, is_null, is_eye, is_diagonal, is_AcA_diagonal, is_AAc_diagonal, is_orthogonal, is_invertible, is_full_row_rank, is_full_column_rank

    n = 4
    op = DCT(Float64, (n,))
    x1 = randn(n)
    y1 = test_op(op, x1, randn(n), verb)
    y2 = dct(x1)

    @test all(norm.(y1 .- y2) .<= 1.0e-12)

    # other constructors
    op = DCT((n,))
    op = DCT(n, n)
    op = DCT(Complex{Float64}, n, n)

    #properties
    @test is_linear(op) == true
    @test is_null(op) == false
    @test is_eye(op) == false
    @test is_diagonal(op) == false
    @test is_AcA_diagonal(op) == true
    @test is_AAc_diagonal(op) == true
    @test is_orthogonal(op) == true
    @test is_invertible(op) == true
    @test is_full_row_rank(op) == true
    @test is_full_column_rank(op) == true

    m = 10
    op = DCT(n, m)
    x1 = randn(n, m)

    @test norm(op' * (op * x1) - x1) <= 1.0e-12
    @test diag_AAc(op) == 1.0
    @test diag_AcA(op) == 1.0
end

@testitem "IDCT" tags = [:fftw, :IDCT] setup = [TestUtils] begin
    using AbstractOperators
    using FFTW, LinearAlgebra, Random, FFTWOperators
    using AbstractOperators: is_linear, is_null, is_eye, is_diagonal, is_AcA_diagonal, is_AAc_diagonal, is_orthogonal, is_invertible, is_full_row_rank, is_full_column_rank

    n = 4
    op = IDCT(Float64, (n,))
    x1 = randn(n)
    y1 = test_op(op, x1, randn(n), verb)
    y2 = idct(x1)

    @test all(norm.(y1 .- y2) .<= 1.0e-12)

    # other constructors
    op = IDCT((n,))
    op = IDCT(n, n)
    op = IDCT(Complex{Float64}, n, n)

    #properties
    @test is_linear(op) == true
    @test is_null(op) == false
    @test is_eye(op) == false
    @test is_diagonal(op) == false
    @test is_AcA_diagonal(op) == true
    @test is_AAc_diagonal(op) == true
    @test is_orthogonal(op) == true
    @test is_invertible(op) == true
    @test is_full_row_rank(op) == true
    @test is_full_column_rank(op) == true

    m = 10
    op = IDCT(n, m)
    x1 = randn(n, m)

    @test norm(op' * (op * x1) - x1) <= 1.0e-12
    @test diag_AAc(op) == 1.0
    @test diag_AcA(op) == 1.0
end

@testitem "DFT" tags = [:fftw, :DFT] setup = [TestUtils] begin
    using AbstractOperators
    using FFTW, LinearAlgebra, Random, FFTWOperators
    using AbstractOperators: is_linear, is_null, is_eye, is_diagonal, is_AcA_diagonal, is_AAc_diagonal, is_orthogonal, is_invertible, is_full_row_rank, is_full_column_rank

    n, m = 4, 7

    op = DFT(Float64, (n,))
    x1 = randn(n)
    y1 = test_op(op, x1, fft(randn(n)), verb)
    y2 = fft(x1)

    @test all(norm.(y1 .- y2) .<= 1.0e-12)

    op = DFT(Complex{Float64}, (n,))
    x1 = randn(n) + im * randn(n)
    y1 = test_op(op, x1, fft(randn(n)), verb)
    y2 = fft(x1)

    @test all(norm.(y1 .- y2) .<= 1.0e-12)

    op = DFT(Float64, (n,))
    x1 = randn(n)
    y1 = test_op(op, x1, fft(randn(n)), verb)
    y2 = fft(x1)

    @test all(norm.(y1 .- y2) .<= 1.0e-12)

    op = DFT(Complex{Float64}, (n,))
    x1 = randn(n) + im * randn(n)
    y1 = test_op(op, x1, fft(randn(n)), verb)
    y2 = fft(x1)

    @test all(norm.(y1 .- y2) .<= 1.0e-12)

    op = DFT(Float64, (n,), 1)
    x1 = randn(n)
    y1 = test_op(op, x1, fft(randn(n)), verb)
    y2 = fft(x1, 1)

    @test all(norm.(y1 .- y2) .<= 1.0e-12)

    op = DFT(Complex{Float64}, (n,), 1)
    x1 = randn(n) + im * randn(n)
    y1 = test_op(op, x1, fft(randn(n)), verb)
    y2 = fft(x1, 1)

    @test all(norm.(y1 .- y2) .<= 1.0e-12)

    op = DFT(Float64, (n, m))
    x1 = randn(n, m)
    y1 = test_op(op, x1, fft(randn(n, m)), verb)
    y2 = fft(x1)

    @test all(norm.(y1 .- y2) .<= 1.0e-12)

    op = DFT(Complex{Float64}, (n, m))
    x1 = randn(n, m) + im * randn(n, m)
    y1 = test_op(op, x1, fft(randn(n, m)), verb)
    y2 = fft(x1)

    @test all(norm.(y1 .- y2) .<= 1.0e-12)

    op = DFT(Float64, (m, n), 1)
    x1 = randn(m, n)
    y1 = test_op(op, x1, fft(randn(m, n)), verb)
    y2 = fft(x1, 1)

    @test all(norm.(y1 .- y2) .<= 1.0e-12)

    op = DFT(Complex{Float64}, (n, m), 2)
    x1 = randn(n, m) + im * randn(n, m)
    y1 = test_op(op, x1, fft(randn(n, m)), verb)
    y2 = fft(x1, 2)

    @test all(norm.(y1 .- y2) .<= 1.0e-12)

    # other constructors
    op = DFT((n,))
    op = DFT(n, n)
    op = DFT(Complex{Float64}, n, n)

    #properties
    @test is_linear(op) == true
    @test is_null(op) == false
    @test is_eye(op) == false
    @test is_diagonal(op) == false
    @test is_AcA_diagonal(op) == true
    @test is_AAc_diagonal(op) == true
    @test is_orthogonal(op) == false
    @test is_invertible(op) == true
    @test is_full_row_rank(op) == true
    @test is_full_column_rank(op) == true

    op = DFT(n, m)
    x1 = randn(n, m)
    y1 = op * x1
    @test norm(op' * (op * x1) - diag_AcA(op) * x1) <= 1.0e-12
    @test norm(op * (op' * y1) - diag_AAc(op) * y1) <= 1.0e-12

    # Planning never writes to its input: the planner keywords of FFTW.jl are accepted and
    # change nothing.
    x = randn(ComplexF64, 1 << 16)
    x0 = copy(x)
    DFT(x)
    @test x == x0
    op = DFT(x; flags = FFTW.MEASURE, timelimit = 1.0)
    @test x == x0
    @test op * x ≈ FFTW.fft(x)
end

@testitem "DFT normal operators" tags = [:fftw, :DFT] begin
    using AbstractOperators, FFTWOperators
    using AbstractOperators: get_normal_op, domain_type, codomain_type

    # The normal operators act on (and keep) the domain's element type. A bare `Eye(size)` is a
    # Float64 operator that rejects the complex image of a complex DFT (and the complex codomain of
    # a real one), which makes ADMM's `BᴴB` fail on `L1TemporalFourier`.
    n, m = 4, 7
    for (T, x) in ((ComplexF64, randn(ComplexF64, n, m)), (Float64, randn(n, m)))
        op = DFT(T, n, m)
        N = get_normal_op(op)
        @test domain_type(N) == T
        @test N * x ≈ op' * (op * x)
        y = op * x
        Nc = get_normal_op(op')
        @test domain_type(Nc) == codomain_type(op)
        @test Nc * y ≈ op * (op' * y)
    end
end

@testitem "DFT ORTHO normalization" tags = [:fftw, :DFT] setup = [TestUtils] begin
    using AbstractOperators, FFTW, LinearAlgebra, Random, FFTWOperators
    Random.seed!(0)
    n = 8
    op = DFT(Float64, (n,); normalization = FFTWOperators.ORTHO)
    x1 = randn(n)
    y1 = op * x1
    y2 = fft(x1) ./ sqrt(n)
    @test norm(y1 .- y2) <= 1.0e-12
    # Adjoint applies ORTHO scaling too
    z1 = op' * y1
    @test norm(z1 .- x1) <= 1.0e-12
end

@testitem "IDFT" tags = [:fftw, :IDFT] setup = [TestUtils] begin
    using AbstractOperators
    using FFTW, LinearAlgebra, Random, FFTWOperators
    using AbstractOperators: is_linear, is_null, is_eye, is_diagonal, is_AcA_diagonal, is_AAc_diagonal, is_orthogonal, is_invertible, is_full_row_rank, is_full_column_rank

    n, m = 5, 6

    @test_throws AssertionError IDFT(Float64, (n,))

    op = IDFT(Complex{Float64}, (n,))
    x1 = randn(ComplexF64, n)
    @test op * x1 ≈ ifft(x1)

    @test_throws AssertionError IDFT(Float64, (n,), 1)

    op = IDFT(Complex{Float64}, (n,), 1)
    x1 = randn(ComplexF64, n)
    @test op * x1 ≈ ifft(x1, 1)

    @test_throws AssertionError IDFT(Float64, (n, m))

    op = IDFT(Complex{Float64}, (n, m))
    x1 = randn(ComplexF64, n, m)
    @test op * x1 ≈ ifft(x1)

    @test_throws AssertionError IDFT(Float64, (m, n), 1)

    op = IDFT(Complex{Float64}, (n, m), 2)
    x1 = randn(ComplexF64, n, m)
    @test op * x1 ≈ ifft(x1, 2)

    n, m, l = 4, 19, 5
    op = IDFT(Complex{Float64}, (n, m, l), 2)
    x1 = fft(randn(n, m, l), 2)
    @test op * x1 ≈ ifft(x1, 2)

    n, m, l = 4, 18, 5
    op = IDFT(Complex{Float64}, (n, m, l), (1, 2))
    x1 = fft(randn(n, m, l), (1, 2))
    @test op * x1 ≈ ifft(x1, (1, 2))

    op = IDFT(Complex{Float64}, (n, m, l), (3, 2))
    x1 = fft(randn(n, m, l), (3, 2))
    @test op * x1 ≈ ifft(x1, (3, 2))

    # other constructors
    op = IDFT((n,))
    op = IDFT(n, n)
    op = IDFT(Complex{Float64}, n, n)

    #properties
    @test is_linear(op) == true
    @test is_null(op) == false
    @test is_eye(op) == false
    @test is_diagonal(op) == false
    @test is_AcA_diagonal(op) == true
    @test is_AAc_diagonal(op) == true
    @test is_orthogonal(op) == false
    @test is_invertible(op) == true
    @test is_full_row_rank(op) == true
    @test is_full_column_rank(op) == true

    n, m = 4, 10
    op = IDFT(n, m)
    x1 = randn(ComplexF64, n, m)
    y1 = op * x1
    @test norm(op' * (op * x1) - diag_AcA(op) * x1) <= 1.0e-12
    @test norm(op * (op' * y1) - diag_AAc(op) * y1) <= 1.0e-12
end

@testitem "RDFT" tags = [:fftw, :RDFT] setup = [TestUtils] begin
    using AbstractOperators
    using FFTW, LinearAlgebra, Random, FFTWOperators
    using AbstractOperators: is_linear, is_null, is_eye, is_diagonal, is_AcA_diagonal, is_AAc_diagonal, is_orthogonal, is_invertible, is_full_row_rank, is_full_column_rank

    n = 4
    op = RDFT(Float64, (n,))
    x1 = randn(n)
    y1 = test_op(op, x1, rfft(x1), verb)
    y2 = rfft(x1)

    @test all(norm.(y1 .- y2) .<= 1.0e-12)

    n, m, l = 4, 8, 5
    op = RDFT(Float64, (n, m, l), 2)
    x1 = randn(n, m, l)
    y1 = test_op(op, x1, rfft(x1, 2), verb)
    y2 = rfft(x1, 2)

    @test all(norm.(y1 .- y2) .<= 1.0e-12)

    # other constructors
    op = RDFT((n,))
    op = RDFT(n, n)

    #properties
    @test is_linear(op) == true
    @test is_null(op) == false
    @test is_eye(op) == false
    @test is_diagonal(op) == false
    @test is_AcA_diagonal(op) == false
    @test is_AAc_diagonal(op) == false
    @test is_orthogonal(op) == false
    @test is_invertible(op) == true
    @test is_full_row_rank(op) == true
    @test is_full_column_rank(op) == false
end

@testitem "IRDFT" tags = [:fftw, :IRDFT] setup = [TestUtils] begin
    using AbstractOperators
    using FFTW, LinearAlgebra, Random, FFTWOperators
    using AbstractOperators: is_linear, is_null, is_eye, is_diagonal, is_AcA_diagonal, is_AAc_diagonal, is_orthogonal, is_invertible, is_full_row_rank, is_full_column_rank

    n = 12
    op = IRDFT(Complex{Float64}, (div(n, 2) + 1,), n)
    x1 = rfft(randn(n))
    y1 = test_op(op, x1, irfft(randn(div(n, 2) + 1), n), verb)
    y2 = irfft(x1, n)

    @test all(norm.(y1 .- y2) .<= 1.0e-12)

    n = 11
    op = IRDFT(Complex{Float64}, (div(n, 2) + 1,), n)
    x1 = rfft(randn(n))
    y1 = test_op(op, x1, irfft(randn(div(n, 2) + 1), n), verb)
    y2 = irfft(x1, n)

    @test all(norm.(y1 .- y2) .<= 1.0e-12)

    n, m, l = 4, 19, 5
    op = IRDFT(Complex{Float64}, (n, div(m, 2) + 1, l), m, 2)
    x1 = rfft(randn(n, m, l), 2)
    y1 = test_op(op, x1, irfft(x1, m, 2), verb)
    y2 = irfft(x1, m, 2)

    @test all(norm.(y1 .- y2) .<= 1.0e-12)

    n, m, l = 4, 18, 5
    op = IRDFT(Complex{Float64}, (n, div(m, 2) + 1, l), m, 2)
    x1 = rfft(randn(n, m, l), 2)
    y1 = test_op(op, x1, irfft(x1, m, 2), verb)
    y2 = irfft(x1, m, 2)

    @test all(norm.(y1 .- y2) .<= 1.0e-12)

    n, m, l = 5, 18, 5
    op = IRDFT(Complex{Float64}, (div(n, 2) + 1, m, l), n, 1)
    x1 = rfft(randn(n, m, l), 1)
    y1 = test_op(op, x1, irfft(x1, n, 1), verb)
    y2 = irfft(x1, n, 1)

    @test all(norm.(y1 .- y2) .<= 1.0e-12)

    ## other constructors
    op = IRDFT((10,), 19)

    #properties
    @test is_linear(op) == true
    @test is_null(op) == false
    @test is_eye(op) == false
    @test is_diagonal(op) == false
    @test is_AcA_diagonal(op) == false
    @test is_AAc_diagonal(op) == false
    @test is_orthogonal(op) == false
    @test is_invertible(op) == true
    @test is_full_row_rank(op) == true
    @test is_full_column_rank(op) == false
end

@testitem "plan-time thread count follows the size policy" tags = [:fftw, :threading] begin
    using FFTWOperators
    using FFTWOperators: _fftw_num_threads, fftw_threading_threshold

    # Checked on the policy function rather than on constructed operators: one operator per
    # cell at these sizes would cost far more than a contract test is worth.
    nt = Threads.nthreads()
    # Every kind shares one threshold. A regression here means the provenance table was edited
    # without the constant, or the reverse.
    @test fftw_threading_threshold(:c2c) == fftw_threading_threshold(:r2r) ==
        fftw_threading_threshold(:r2c) == 2^16

    # The policy reads only the length, the dimension count and the storage of its array, so a
    # two-dimensional host array of `Bool` that is never written stands in for a transform of
    # `n` elements.
    host(n) = Matrix{Bool}(undef, n, 1)
    for kind in (:c2c, :r2r, :r2c)
        t0 = fftw_threading_threshold(kind)
        # Below the threshold nothing is threaded, whatever `threaded` says.
        @test _fftw_num_threads(kind, nothing, true, host(t0 - 1)) == 1
        # At and above it the whole pool is used -- no intermediate step (see the docstring
        # for the measurements that rejected one).
        @test _fftw_num_threads(kind, nothing, true, host(t0)) == nt
        @test _fftw_num_threads(kind, nothing, true, host(64 * t0)) == nt
        # `threaded = false` still vetoes, and an explicit `num_threads` still wins over both.
        @test _fftw_num_threads(kind, nothing, false, host(4 * t0)) == 1
        @test _fftw_num_threads(kind, 3, false, host(t0 - 1)) == 3
    end
    # A one-dimensional r2r transform stays serial at any size unless `num_threads` asks.
    @test _fftw_num_threads(:r2r, nothing, true, Vector{Bool}(undef, 2^20)) == 1
    @test _fftw_num_threads(:r2r, 3, true, Vector{Bool}(undef, 2^20)) == 3
    @test _fftw_num_threads(:c2c, nothing, true, Vector{Bool}(undef, 2^20)) == nt
end

@testitem "FFT operators: copies own their plans and run concurrently" tags = [:fftw, :threading] setup = [TestUtils] begin
    using AbstractOperators, FFTWOperators, LinearAlgebra, Random
    using AbstractOperators: is_thread_safe, copy_operator
    Random.seed!(0)

    # An FFTL plan keeps its work buffers, so no operator here may be shared between tasks; a
    # copy replans, keeps the thread count, and can run beside the original.
    ops = (
        DFT(ComplexF64, (64, 48)), DFT(Float32, (64, 48), (2,)), IDFT(ComplexF32, (30, 7)),
        RDFT(Float64, (64, 48)), IRDFT(ComplexF64, (33, 48), 64),
        DCT(Float64, (64, 48)), IDCT(ComplexF32, (30, 7)),
    )
    for op in ops
        @test !is_thread_safe(op)
        inner = op isa AdjointOperator ? op.A : op
        c = copy_operator(op)
        @test (c isa AdjointOperator ? c.A : c).A !== inner.A
        @test is_threaded(c) == is_threaded(op)
        @test is_threaded(copy_operator(op; threaded = false)) == false

        xs = [randn(domain_type(op), size(op, 2)) for _ in 1:(2 * Threads.nthreads())]
        bs = [randn(codomain_type(op), size(op, 1)) for _ in xs]
        ref = [op * x for x in xs]
        ref_adj = [op' * b for b in bs]
        copies = [copy_operator(op) for _ in xs]
        ys = Vector{Any}(undef, length(xs))
        zs = Vector{Any}(undef, length(xs))
        Threads.@threads for i in eachindex(xs)
            for _ in 1:10
                ys[i] = copies[i] * xs[i]
                zs[i] = copies[i]' * bs[i]
            end
        end
        @test all(ys .≈ ref)
        @test all(zs .≈ ref_adj)

        # Neither direction writes to its input.
        x, b = xs[1], bs[1]
        x0, b0 = copy(x), copy(b)
        op * x
        op' * b
        @test x == x0
        @test b == b0
    end
end

@testitem "DCT/IDCT (GPU)" tags = [:gpu, :fftw, :DCT, :IDCT] setup = [TestUtils, GpuEnvSetup] begin
    using AbstractOperators, FFTW, FFTWOperators, GPUEnv, Random

    # FFTL plans the device DCT through KernelAbstractions, on every backend GPUEnv loads.
    for backend in gpu_backends()
        Random.seed!(0)
        for T in (Float32, ComplexF32), dims in ((8, 10), (7, 5, 3))
            x_cpu = randn(T, dims...)
            x_gpu = to_gpu(backend, x_cpu)

            dct_op = DCT(x_gpu)
            @test !is_threaded(dct_op)
            y_gpu = similar(x_gpu)
            mul!(y_gpu, dct_op, x_gpu)
            @test y_gpu isa typeof(x_gpu)
            @test collect(y_gpu) ≈ dct(x_cpu) rtol = 1.0e-4 atol = 1.0e-4
            @test collect(x_gpu) == x_cpu

            idct_op = IDCT(x_gpu)
            x_rec_gpu = similar(x_gpu)
            mul!(x_rec_gpu, idct_op, y_gpu)
            @test collect(x_rec_gpu) ≈ x_cpu rtol = 1.0e-4 atol = 1.0e-4

            x_adj_gpu = similar(x_gpu)
            mul!(x_adj_gpu, dct_op', y_gpu)
            @test collect(x_adj_gpu) ≈ x_cpu rtol = 1.0e-4 atol = 1.0e-4
            mul!(x_adj_gpu, idct_op', x_gpu)
            @test collect(x_adj_gpu) ≈ dct(x_cpu) rtol = 1.0e-4 atol = 1.0e-4
        end
    end
end

@testitem "DFT/RDFT/IRDFT (GPU)" tags = [:gpu, :fftw, :DFT, :RDFT, :IRDFT] setup = [TestUtils, GpuEnvSetup] begin
    using FFTW, FFTWOperators, GPUEnv, LinearAlgebra, Random, AbstractOperators

    for backend in gpu_backends(; supports_fftw = true)
        Random.seed!(0)
        n, m = 8, 6

        x_cpu = randn(Float64, n, m)
        op = DFT(to_gpu(backend, x_cpu))
        @test op isa DFT
        x_gpu = to_gpu(backend, x_cpu)
        y_gpu = similar(x_gpu, Complex{Float64})
        mul!(y_gpu, op, x_gpu)
        @test Array(y_gpu) ≈ fft(x_cpu)
        r_gpu = similar(x_gpu, Float64)
        mul!(r_gpu, op', y_gpu)
        @test Array(r_gpu) ≈ real.(bfft(Array(y_gpu)))

        xc_cpu = randn(ComplexF64, n, m)
        opc = DFT(to_gpu(backend, xc_cpu))
        @test opc isa DFT
        xc_gpu = to_gpu(backend, xc_cpu)
        yc_gpu = similar(xc_gpu)
        mul!(yc_gpu, opc, xc_gpu)
        @test Array(yc_gpu) ≈ fft(xc_cpu)

        opr = RDFT(to_gpu(backend, x_cpu))
        yr_gpu = similar(x_gpu, Complex{Float64}, n ÷ 2 + 1, m)
        mul!(yr_gpu, opr, x_gpu)
        @test Array(yr_gpu) ≈ rfft(x_cpu, 1)

        opir = IRDFT(to_gpu(backend, Array(yr_gpu)), n)
        out_gpu = similar(x_gpu)
        mul!(out_gpu, opir, yr_gpu)
        @test Array(out_gpu) ≈ x_cpu rtol = 1.0e-12
    end
end

@testitem "DFT/RDFT/IRDFT (GPU): never report CPU threads" tags = [
    :gpu, :fftw, :threading, :DFT, :RDFT, :IRDFT,
] setup = [TestUtils, GpuEnvSetup] begin
    using FFTWOperators, GPUEnv, AbstractOperators

    # Above the CPU thread gates; a device plan has no CPU thread count.
    n = 1 << 16
    for backend in gpu_backends(; supports_fftw = true)
        x = to_gpu(backend, zeros(Float32, n))
        xc = to_gpu(backend, zeros(ComplexF32, n ÷ 2 + 1))
        @test is_threaded(DFT(x)) == false
        @test is_threaded(RDFT(x)) == false
        @test is_threaded(RDFT(x; num_threads = 4)) == false
        @test is_threaded(IRDFT(xc, n)) == false
    end
end
