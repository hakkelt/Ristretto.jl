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
# x += a y
function axpy!(x::Vector{CF}, a::Float32, y::Vector{CF}, nt::Int)
    return eblocks(length(x), nt) do _, is
        @inbounds @simd ivdep for i in is
            x[i] += a * y[i]
        end
    end
end

# Solvers of the minimum of ‖A x - y‖²/2 + ridge ‖x‖²/2 plus the terms.

# Conjugate gradients without terms
function cg!(x::Img, E, ridge::Float32, sz, maxit::Int, nt::Int)
    nf = length(x.f)
    r = backproject(E, sz, nf); p = Img(sz, nf); q = Img(sz, nf)
    copyto!(p.a, r.a); fill!(x.a, 0)
    ρ = norm2(r.a, nt)^2; stop = ρ * 1.0e-12
    for _ in 1:maxit
        ρ > stop || break
        gradient!(q, E, p, 0.0f0); axpy!(q.a, ridge, p.a, nt)
        α = Float32(ρ / real(inner(p.a, q.a)))
        axpy!(x.a, α, p.a, nt); axpy!(r.a, -α, q.a, nt)
        ρ₁ = norm2(r.a, nt)^2; β = Float32(ρ₁ / ρ); ρ = ρ₁
        P = p.a; R = r.a
        eblocks(length(P), nt) do _, is
            @inbounds @simd ivdep for i in is
                P[i] = R[i] + β * P[i]
            end
        end
    end
    return x
end
function inner(a::Vector{CF}, b::Vector{CF})
    s = 0.0im
    for i in eachindex(a, b)
        s += conj(ComplexF64(a[i])) * b[i]
    end
    return s
end

# FISTA for one term with a unitary transform
function fista!(x::Img, E, o::Operator, ridge::Float32, sz, maxit::Int, nt::Int)
    nf = length(x.f)
    g = Img(sz, nf); z = Img(sz, nf); xn = Img(sz, nf); u = coefficients(o, nf)
    γ = 0.95f0 / (lipschitz(E, g, z, nt) + ridge); fill!(z.a, 0); t = 1.0f0
    for _ in 1:maxit
        gradient!(g, E, z, 1.0f0); G = g.a; Z = z.a
        eblocks(length(G), nt) do _, is
            @inbounds @simd ivdep for i in is
                G[i] = Z[i] - γ * (G[i] + ridge * Z[i])
            end
        end
        apply!(u, o, g, nt); proximal!(u, o, γ, nt); adjoint!(xn, o, u, nt)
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
# The term for the primal variable, 0 without one
function primal_index(terms::Vector{<:Operator})
    index = 0
    for i in eachindex(terms)
        terms[i].transform == IDENTITY || continue
        terms[i].penalty == BOX && return i
        index == 0 && (index = i)
    end
    return index
end
function primal_dual!(x::Img, E, terms::Vector{Operator{D}}, ridge::Float32, sz, maxit::Int, nt::Int) where {D}
    nf = length(x.f)
    # One term in the image itself is applied to the primal variable; a constraint then holds exactly.
    i = primal_index(terms)
    primal = Operator{D}[]; duals = Operator{D}[]
    for j in eachindex(terms)
        push!(j == i ? primal : duals, terms[j])
    end
    v = isempty(primal) ? zeros(CF, 0, 0, 0) : coefficients(primal[1], nf)
    us = [coefficients(o, nf) for o in duals]; ws = [similar(u) for u in us]
    g = Img(sz, nf); q = Img(sz, nf)
    L = lipschitz(E, g, q, nt) + ridge; β = pdratio(E); τ = 0.99f0 / (L * (0.5f0 + β))
    for _ in 1:maxit
        gradient!(g, E, x, 1.0f0); axpy!(g.a, ridge, x.a, nt)
        for j in eachindex(duals)
            adjoint!(q, duals[j], us[j], nt); axpy!(g.a, 1.0f0, q.a, nt)
        end
        copyto!(q.a, x.a); axpy!(x.a, -τ, g.a, nt)
        for o in primal
            apply!(v, o, x, nt); proximal!(v, o, τ, nt); adjoint!(x, o, v, nt)
        end
        X = x.a; Q = q.a
        eblocks(length(X), nt) do _, is
            @inbounds @simd ivdep for i in is
                Q[i] = 2 * X[i] - Q[i]
            end
        end
        for j in eachindex(duals)
            o = duals[j]; u = us[j]; w = ws[j]
            # The squared norms of the scaled transforms add up to less than β L.
            σ = β * L / (length(duals) * norm2_bound(o))
            step_extra!(o, τ, nt); apply!(w, o, q, nt)
            eblocks(length(u), nt) do _, is
                @inbounds @simd ivdep for i in is
                    u[i] += σ * w[i]
                end
            end
            conjugate_proximal!(u, o, σ, w, nt)
        end
    end
    return x
end

function solve!(x::Img, E, terms::Vector{Operator{D}}, ridge::Float32, sz::NTuple{D, Int}, maxit::Int, nt::Int) where {D}
    isempty(terms) && return cg!(x, E, ridge, sz, maxit, nt)
    length(terms) == 1 && is_unitary(terms[1]) && return fista!(x, E, terms[1], ridge, sz, maxit, nt)
    return primal_dual!(x, E, terms, ridge, sz, maxit, nt)
end
