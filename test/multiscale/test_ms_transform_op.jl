# A transform of the AbstractMultiscaleTransforms interface that is not a contourlet: one level of
# the orthonormal Haar transform along the first dimension of an array of any rank, with the
# lowpass in the first half of that dimension and the highpass in the second. It is orthogonal,
# so its synthesis is the adjoint of its analysis.
@testmodule MSHaar begin
    using AbstractMultiscaleTransforms: AbstractMultiscaleTransforms, AbstractMultiscaleTransform

    export Haar, Modulate

    struct Haar <: AbstractMultiscaleTransform end

    _halves(c) = (h = size(c, 1) ÷ 2; (selectdim(c, 1, 1:h), selectdim(c, 1, (h + 1):(2h))))
    _pairs(x) = (h = size(x, 1) ÷ 2; (selectdim(x, 1, 1:2:(2h)), selectdim(x, 1, 2:2:(2h))))

    AbstractMultiscaleTransforms.similar_coefficients(::Haar, x::AbstractArray) = similar(x, float(eltype(x)))
    AbstractMultiscaleTransforms.subband_layout(::Haar, ::Dims) = [(band = :low,), (band = :high,)]
    AbstractMultiscaleTransforms.subband(::Haar, c::AbstractArray, i::Integer) = _halves(c)[i]
    AbstractMultiscaleTransforms.signal_size(::Haar, c::AbstractArray) = size(c)
    AbstractMultiscaleTransforms.preserves_real(::Haar) = true

    function AbstractMultiscaleTransforms.analyze!(c::AbstractArray, ::Haar, x::AbstractArray; workspace = nothing, threaded = nothing)
        lo, hi = _halves(c)
        a, b = _pairs(x)
        lo .= (a .+ b) ./ sqrt(2)
        hi .= (a .- b) ./ sqrt(2)
        return c
    end

    function AbstractMultiscaleTransforms.synthesize!(x::AbstractArray, ::Haar, c::AbstractArray; workspace = nothing, threaded = nothing)
        lo, hi = _halves(c)
        a, b = _pairs(x)
        a .= (lo .+ hi) ./ sqrt(2)
        b .= (lo .- hi) ./ sqrt(2)
        return x
    end

    # A transform with complex filters: subband k is the data times cis(2πk/n)/√n. The weights
    # have unit norm, so the synthesis inverts the analysis; real data gives complex coefficients.
    struct Modulate <: AbstractMultiscaleTransform
        n::Int
    end

    _weight(t::Modulate, k) = cis(2π * k / t.n) / sqrt(t.n)

    AbstractMultiscaleTransforms.preserves_real(::Modulate) = false
    AbstractMultiscaleTransforms.similar_coefficients(t::Modulate, x::AbstractArray) =
        similar(x, complex(float(eltype(x))), (size(x)..., t.n))
    AbstractMultiscaleTransforms.subband_layout(t::Modulate, ::Dims) = collect(1:t.n)
    AbstractMultiscaleTransforms.subband(::Modulate, c::AbstractArray, i::Integer) = selectdim(c, ndims(c), i)
    AbstractMultiscaleTransforms.signal_size(::Modulate, c::AbstractArray) = size(c)[1:(end - 1)]

    function AbstractMultiscaleTransforms.analyze!(c::AbstractArray, t::Modulate, x::AbstractArray; workspace = nothing, threaded = nothing)
        for k in 1:t.n
            selectdim(c, ndims(c), k) .= _weight(t, k) .* x
        end
        return c
    end

    function AbstractMultiscaleTransforms.synthesize!(x::AbstractArray, t::Modulate, c::AbstractArray; workspace = nothing, threaded = nothing)
        s = sum(k -> conj(_weight(t, k)) .* selectdim(c, ndims(c), k), 1:t.n)
        x .= eltype(x) <: Real ? real.(s) : s
        return x
    end
end

# The contourlet transforms are not tight frames: `'` is their synthesis, the inverse of the
# analysis but not its adjoint, so these items check the reconstruction and compare with the
# transform called directly instead of using `TestUtils.test_op`.

@testitem "MSTransformOp: stacked coefficients (NSCT)" tags = [:multiscale, :MSTransformOp] setup = [TestUtils] begin
    using Contourlets, MultiscaleTransformOperators, LinearAlgebra, Random, AbstractOperators

    n = 32
    t = NSCT(scales = 2, direction_levels = [1, 2])
    op = MSTransformOp(t, Float64, (n, n))
    nb = nsubbands(t, (n, n))

    @test size(op) == ((n, n, nb), (n, n))
    @test domain_type(op) == Float64
    @test codomain_type(op) == Float64
    @test domain_array_type(op) == Array{Float64}
    @test codomain_array_type(op) == Array{Float64}
    @test !is_invertible(op)
    @test is_full_column_rank(op)
    @test !is_thread_safe(op)
    @test occursin("NSCT", sprint(show, op))

    x1 = randn(n, n)
    y = op * x1
    @test y isa Array{Float64, 3}
    @test y ≈ analyze(t, x1)
    y2 = similar(y)
    mul!(y2, op, x1)
    @test y2 == y

    x_rec = op' * y
    x_rec2 = similar(x_rec)
    mul!(x_rec2, AdjointOperator(op), y)
    @test x_rec2 == x_rec
    assert_cpu_approx(x_rec, x1)
end

@testitem "MSTransformOp: subbands of different sizes (CT)" tags = [:multiscale, :MSTransformOp] setup = [TestUtils] begin
    using Contourlets, MultiscaleTransformOperators, LinearAlgebra, Random, AbstractOperators

    n = 32
    t = CT(scales = 2, direction_levels = [1, 2])
    op = MSTransformOp(t, (n, n))
    c = analyze(t, randn(n, n))

    @test size(op, 1) == (length(c),)
    @test codomain_array_type(op) == Array{Float64}

    x1 = randn(n, n)
    y = op * x1
    @test y isa Vector{Float64}
    c1 = analyze(t, x1)
    @test y ≈ parent(c1)
    @test subband(SubbandVector(y, c1.layout), 2) ≈ subband(c1, 2)

    assert_cpu_approx(op' * y, x1)
end

@testitem "MSTransformOp: element types" tags = [:multiscale, :MSTransformOp] setup = [TestUtils] begin
    using Contourlets, MultiscaleTransformOperators, LinearAlgebra, Random, AbstractOperators

    n = 32
    t = NSCT(scales = 2, direction_levels = [1, 2])
    for T in (Float32, ComplexF32, ComplexF64)
        op = MSTransformOp(t, T, (n, n))
        @test domain_type(op) == T
        @test codomain_type(op) == T
        x1 = randn(T, n, n)
        y = op * x1
        @test eltype(y) == T
        @test op' * y ≈ x1 rtol = 10 * sqrt(eps(real(T)))
    end
    # An integer element type runs in floating point.
    @test domain_type(MSTransformOp(t, Int, (n, n))) == Float64
    # The array form takes the element type, size and array type of its argument.
    x = randn(Float32, n, n)
    op = MSTransformOp(t, x)
    @test domain_type(op) == Float32 && size(op, 2) == (n, n)
    @test domain_type(MSTransformOp(t, view(x, :, :))) == Float32
    # Wrapped arrays give the array type of the storage they wrap.
    for w in (reshape(vec(x), n, n), PermutedDimsArray(x, (2, 1)), view(reshape(vec(x), n, n), :, :))
        opw = MSTransformOp(t, w)
        @test domain_array_type(opw) == Array{Float32}
        @test opw * collect(w) ≈ analyze(t, collect(w))
    end
end

@testitem "MSTransformOp: any AbstractMultiscaleTransforms transform" tags = [:multiscale, :MSTransformOp] setup = [TestUtils, MSHaar] begin
    using MultiscaleTransformOperators, LinearAlgebra, Random, AbstractOperators

    # Arrays of any rank; an orthogonal transform passes the adjoint test.
    for dims in ((8,), (8, 6), (4, 3, 2))
        op = MSTransformOp(Haar(), dims)
        @test size(op) == (dims, dims)
        @test is_invertible(op)
        @test AbstractOperators.fun_name(op) == "Haar"
        x1 = randn(dims...)
        y1 = randn(dims...)
        test_op(op, x1, y1)
        assert_cpu_approx(op' * (op * x1), x1)
    end
end

@testitem "MSTransformOp: complex coefficients of real data" tags = [:multiscale, :MSTransformOp] setup = [TestUtils, MSHaar] begin
    using MultiscaleTransformOperators, LinearAlgebra, Random, AbstractOperators

    n = 8
    op = MSTransformOp(Modulate(3), (n, n))
    @test domain_type(op) == Float64
    @test codomain_type(op) == ComplexF64
    @test size(op) == ((n, n, 3), (n, n))
    x1 = randn(n, n)
    y = op * x1
    @test y isa Array{ComplexF64, 3}
    x2 = op' * y
    @test x2 isa Array{Float64, 2}
    @test x2 ≈ x1
    # On a real domain, the real part of the synthesis is the adjoint for the real inner product.
    y1 = randn(ComplexF64, n, n, 3)
    @test real(dot(op * x1, y1)) ≈ dot(x1, op' * y1)

    # Complex data: the operator is linear over the complex numbers.
    opc = MSTransformOp(Modulate(3), ComplexF64, (n, n))
    @test codomain_type(opc) == ComplexF64
    z = randn(ComplexF64, n, n)
    @test opc * z ≈ op * real(z) .+ im .* (op * imag(z))
    @test opc' * (opc * z) ≈ z
end

@testitem "MSTransformOp: threading" tags = [:multiscale, :MSTransformOp] setup = [TestUtils] begin
    using Contourlets, MultiscaleTransformOperators, LinearAlgebra, Random, AbstractOperators

    n = 32
    x1 = randn(ComplexF64, n, n)
    reference = analyze(NSCT(scales = 2, direction_levels = [1, 2]), x1)
    for threaded in (true, false, nothing)
        op = MSTransformOp(NSCT(scales = 2, direction_levels = [1, 2]), ComplexF64, (n, n); threaded)
        @test op.threaded === threaded
        @test is_threaded(op) == (threaded !== false)
        @test op * x1 ≈ reference
        assert_cpu_approx(op' * (op * x1), x1)
    end
    # A copy for a threaded batch loop runs serially and owns its workspace.
    op = MSTransformOp(NSCT(scales = 2, direction_levels = [1, 2]), ComplexF64, (n, n); threaded = true)
    @test supports_threading(op)
    serial = adapt_operator(op; threaded = false)
    @test !is_threaded(serial)
    @test serial.workspace !== op.workspace
    @test serial * x1 ≈ reference
    @test copy_operator(op).threaded === true
    batch = BatchOp(op, (3,); threaded = true)
    xb = repeat(x1, 1, 1, 3)
    @test batch * xb ≈ repeat(reference, 1, 1, 1, 3)
end

@testitem "MSTransformOp (GPU)" tags = [:gpu, :multiscale, :MSTransformOp] setup = [TestUtils, MSHaar] begin
    using MultiscaleTransformOperators, LinearAlgebra, Random, AbstractOperators, GPUEnv

    for backend in gpu_backends()
        Random.seed!(0)
        n = 16
        op = MSTransformOp(Haar(), Float64, (n, n); array_type = gpu_wrapper(backend, Float64, n, n))
        @test domain_array_type(op) <: backend.array_type
        @test codomain_array_type(op) <: backend.array_type
        x1 = gpu_randn(backend, n, n)
        y = op * x1
        @test y isa backend.array_type
        assert_cpu_approx(op' * y, x1)
    end
end

@testitem "MSTransformOp check() errors" tags = [:multiscale, :MSTransformOp] setup = [TestUtils] begin
    using Contourlets, MultiscaleTransformOperators, AbstractOperators

    n = 32
    S = MSTransformOp(NSCT(scales = 2, direction_levels = [1, 2]), (n, n))
    C = MSTransformOp(CT(scales = 2, direction_levels = [1, 2]), (n, n))
    for op in (S, C)
        @test_throws DimensionMismatch op * randn(n + 1, n)
        @test_throws ArgumentError op * randn(Float32, n, n)
        @test_throws DimensionMismatch op' * randn(n, n)
    end
end
