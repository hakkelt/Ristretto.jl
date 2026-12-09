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
