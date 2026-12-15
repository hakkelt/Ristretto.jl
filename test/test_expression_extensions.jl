@testitem "conv, xcorr, filt, dct and idct of an expression come with DSP and FFTW" tags = [:extension] begin
    using DSP, FFTW
    using Ristretto.StructuredOptimization
    using LinearAlgebra: norm
    DSPOps, FFTWOps = Ristretto.DSPOperators, Ristretto.FFTWOperators
    n = 5
    h = randn(n)
    x = Variable(randn(n))
    cases = (
        (conv(x, h), DSPOps.Conv(Float64, (n,), h)),
        (xcorr(x, h), DSPOps.Xcorr(Float64, (n,), h)),
        (filt(x, h), DSPOps.Filt(Float64, (n,), h)),
        (dct(x), FFTWOps.DCT(Float64, (n,))),
        (idct(x), FFTWOps.IDCT(Float64, (n,))),
    )
    for (ex, op) in cases
        @test norm(operator(ex) * (~x) - op * (~x)) < 1.0e-12
    end
end

@testitem "using Ristretto loads neither DSP nor FFTW" tags = [:extension, :quality] begin
    code = """
    using Ristretto
    ids = (
        Base.PkgId(Base.UUID("717857b8-e6f2-59f4-9121-6e50c889abd2"), "DSP"),
        Base.PkgId(Base.UUID("7a1cc6ca-52ef-59f5-83cd-3a7055c09341"), "FFTW"),
    )
    print(join((id.name for id in ids if haskey(Base.loaded_modules, id)), ","))
    """
    cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $code`
    @test read(cmd, String) == ""
end

@testitem "using Ristretto loads neither SparseArrays nor SuiteSparse" tags = [:extension, :quality] begin
    code = """
    using Ristretto
    using Libdl: dllist
    ids = (
        Base.PkgId(Base.UUID("2f01184e-e22b-5df5-ae63-d93ebab69eaf"), "SparseArrays"),
        Base.PkgId(Base.UUID("bea87d4a-7f5b-5778-9afe-8cc45184846c"), "SuiteSparse_jll"),
    )
    libraries = filter(l -> occursin(r"cholmod|umfpack|spqr|suitesparse"i, l), basename.(dllist()))
    print(join([[id.name for id in ids if haskey(Base.loaded_modules, id)]; libraries], ","))
    """
    cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $code`
    @test read(cmd, String) == ""
end

@testitem "proximal operators of sparse matrices come with SparseArrays" tags = [:extension] begin
    using SparseArrays: sprandn, SparseMatrixCSC
    using LinearAlgebra: I
    using Random: Xoshiro
    PO = Ristretto.ProximalOperators
    rng = Xoshiro(0)
    n = 30
    B = sprandn(rng, n, n, 0.2)
    Q = SparseMatrixCSC(B' * B + I)
    q = randn(rng, n)
    x = randn(rng, n)
    for f in (PO.Quadratic(Q, q), PO.LeastSquares(B + I, q), PO.IndAffine(B[1:5, :] + [I zeros(5, n - 5)], q[1:5]))
        y, fy = PO.prox(f, x, 0.7)
        y_naive, fy_naive = PO.prox_naive(f, x, 0.7)
        @test y ≈ y_naive rtol = 1.0e-8
        @test fy ≈ fy_naive rtol = 1.0e-8 atol = 1.0e-10
    end
    g = PO.IndGraph(B[1:10, :])
    @test g isa PO.IndGraphSparse
    c, d = randn(rng, n), randn(rng, 10)
    xg, yg = zeros(n), zeros(10)
    PO.prox!((xg, yg), g, (c, d), 1.0)
    @test B[1:10, :] * xg ≈ yg
end
