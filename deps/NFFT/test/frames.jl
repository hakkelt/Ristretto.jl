# Frames with nodes of their own (`frames`): every slice has to agree with a plan of the nodes of
# its frame, in parallel (nthreads = 8) and one after the other (nthreads = 1); the frames are the
# slowest of the batch dimensions after dims.

@testset "Frames" begin
  rng = Xoshiro(7)
  J = 60
  cases = [((3, 18, 20, 4), 2:3, 4), ((18, 20, 2, 6), 1:2, 3), ((18, 20, 6), 1:2, 6), ((2, 40, 8), 2, 2),
           ((10, 8, 9, 2, 3), 1:3, 3)]
  for (N, dims, F) in cases, nthreads in (1, 8)
    Dd = length(dims)
    k = rand(rng, Dd, J * F) .- 0.5
    p = plan_nfft(k, N; dims, frames=F, reltol=1e-9, nthreads)
    @test p.strategy == :frames
    @test size_out(p) == (N[1:first(dims)-1]..., J, N[last(dims)+1:end]...)
    f = randn(rng, ComplexF64, N)
    fHat = randn(rng, ComplexF64, size_out(p))
    L1 = prod(N[1:first(dims)-1]; init=1); L3 = prod(N[last(dims)+1:end]; init=1)
    fr = reshape(f, L1, N[dims]..., L3); gr = reshape(fHat, L1, J, L3)
    ref = similar(gr); refadj = similar(fr)
    for b in 1:L3
      t = (b - 1) ÷ (L3 ÷ F) + 1
      q = plan_nfft(k[:, (t-1)*J+1:t*J], N[dims]; reltol=1e-9)
      for a in 1:L1
        ref[a, :, b] = q * fr[a, ntuple(_ -> Colon(), Dd)..., b]
        refadj[a, ntuple(_ -> Colon(), Dd)..., b] = adjoint(q) * gr[a, :, b]
      end
    end
    @test reshape(p * f, size(ref)) ≈ ref
    @test reshape(adjoint(p) * fHat, size(refadj)) ≈ refadj
    c = copy(p)
    @test c * f == p * f
    k2 = rand(rng, Dd, (J + 10) * F) .- 0.5
    nodes!(c, k2)
    @test c.strategy == :frames
    @test c * f ≈ plan_nfft(k2, N; dims, frames=F, reltol=1e-9, nthreads) * f
  end
  k = rand(rng, 2, 30) .- 0.5
  @test_throws "cannot be split into 4 frames" plan_nfft(k, (8, 8, 4); dims=1:2, frames=4)
  @test_throws "must divide the product 3" plan_nfft(k, (8, 8, 3); dims=1:2, frames=2)
  @test_throws "supported for the NFFT only" plan_nfct(k, (8, 8, 2); dims=1:2, frames=2)
end
