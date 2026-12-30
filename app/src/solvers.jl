function lipschitz(E, g::Img, q::Img, nt)
    fill!(q.a, 1); L = 1.0f0; scale!(q.a, 1 / Float32(norm2(q.a, nt)), nt)
    for _ in 1:20
        gradient!(g, E, q, 0.0f0); L = Float32(norm2(g.a, nt)); c = 1 / L; G = g.a; Q = q.a
        eblocks(length(Q), nt) do _, is
            @inbounds @simd ivdep for i in is
                Q[i] = c * G[i]
            end
        end
    end
    return L
end
# FISTA for terms with K'K = I
function fista!(x::Img, E, K, p, sz, maxit::Int, nt::Int)
    nf = length(x.f); n = prod(sz)
    g = Img(sz, nf); z = Img(sz, nf); xn = Img(sz, nf); u = zeros(CF, n, 1, nf)
    γ = 0.95f0 / lipschitz(E, g, z, nt); fill!(z.a, 0); t = 1.0f0
    for _ in 1:maxit
        gradient!(g, E, z, 1.0f0); G = g.a; Z = z.a
        eblocks(length(G), nt) do _, is
            @inbounds @simd ivdep for i in is
                G[i] = Z[i] - γ * G[i]
            end
        end
        K!(u, K, g, nt); prox!(u, p, γ, nt); Kt!(xn, K, u, nt)
        tn = (1 + sqrt(1 + 4 * t^2)) / 2; β = (t - 1) / tn; t = tn; X = x.a; N = xn.a
        eblocks(length(G), nt) do _, is
            @inbounds @simd ivdep for i in is
                v = N[i]; Z[i] = v + β * (v - X[i]); X[i] = v
            end
        end
    end
    return x
end
# Condat-Vu otherwise. The step ratio follows the conditioning of the encoding: radial data
# without density compensation need a longer primal step.
pdratio(::Cart) = 0.5f0
pdratio(::NonCart) = 0.05f0
function primal_dual!(x::Img, E, K, p, sz, maxit::Int, nt::Int)
    nf = length(x.f); n = prod(sz)
    g = Img(sz, nf); q = Img(sz, nf); u = zeros(CF, n, ncomp(K), nf); w = similar(u)
    L = lipschitz(E, g, q, nt); β = pdratio(E); σ = β * L / knorm2(K); τ = 0.99f0 / (L * (0.5f0 + β))
    for _ in 1:maxit
        gradient!(g, E, x, 1.0f0); Kt!(q, K, u, nt); X = x.a; G = g.a; Q = q.a
        eblocks(length(X), nt) do _, is
            @inbounds @simd ivdep for i in is
                v = X[i] - τ * (G[i] + Q[i]); Q[i] = 2 * v - X[i]; X[i] = v
            end
        end
        K!(w, K, q, nt)
        eblocks(length(u), nt) do _, is
            @inbounds @simd ivdep for i in is
                u[i] += σ * w[i]
            end
        end
        dual!(u, p, nt)
    end
    return x
end
solve!(x, E, K::Union{Id, Wav, TFT}, p, sz, it, nt) = fista!(x, E, K, p, sz, it, nt)
solve!(x, E, K::Union{Diff, Diff2, TDiff}, p, sz, it, nt) = primal_dual!(x, E, K, p, sz, it, nt)
