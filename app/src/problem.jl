# A reconstruction problem and its settings, independent of where they come from: the options and
# files of the command line, or a message.

struct UnsupportedError <: Exception
    message::String
end
# For what Ristretto can do and this program cannot.
unsupported(what::String) = throw(UnsupportedError(what))

struct Term
    name::String                # one of REGULARIZERS
    weight::Float64
    levels::Int                 # of a wavelet transform
    block::Int                  # block size of the locally low-rank term
end

struct Problem
    size::Vector{Int}           # 2 or 3 numbers
    frames::Int
    kspace::Vector{CF}          # scaled as by the unitary transform; Cartesian: the full grid, zero where not sampled
    maps::Matrix{CF}            # voxels, coils
    trajectory::Array{Float32, 3}   # cycles per voxel; dimension, sample, frame. Empty for Cartesian data.
end

struct Settings
    term::Term
    maxit::Int
    noise_scaling::Bool
    verbose::Bool
end

divisible(sz, m::Int) = all(s -> s % m == 0, sz)
function check_levels(sz, levels::Int)
    1 <= levels <= 30 || fail("the number of wavelet levels must be from 1 to 30")
    divisible(sz, 2^levels) && return levels
    return fail("the wavelet transform needs an image size divisible by " * string(2^levels) * "; use fewer levels, or Ristretto itself, which pads the image")
end
# `L2Image` is λ²‖x‖², which the scaling of data and image leaves unchanged. `reconstruct` has the
# unnormalized transform in the data term of non-Cartesian data, n times the unitary one here.
tikhonov_weight(E::Cart, λ) = Float32(2 * λ^2)
tikhonov_weight(E::NonCart, λ) = Float32(2 * λ^2 * E.r^2)

function dispatch!(x::Img{D}, E, sz::NTuple{D, Int}, o::Settings, λ::Float32, nt::Int) where {D}
    it = o.maxit; r = o.term.name; nf = length(x.f)
    nf == 1 && r in ("ttv", "tfourier", "llr") && fail(r * " needs more than one frame")
    r == "l2" && return solve!(x, E, Id(), L2(tikhonov_weight(E, o.term.weight)), sz, it, nt)
    r == "l1" && return solve!(x, E, Id(), L1(λ), sz, it, nt)
    r == "nonneg" && return solve!(x, E, Id(), NonNeg(), sz, it, nt)
    r == "joint" && return solve!(x, E, Id(), Joint(λ), sz, it, nt)
    r == "llr" && return solve!(x, E, Id(), LLR{D}(λ, sz, o.term.block), sz, it, nt)
    if r == "wavelet" || r == "jointwavelet"
        W = Wav(sz, check_levels(sz, o.term.levels))
        r == "wavelet" && return solve!(x, E, W, L1(λ), sz, it, nt)
        return solve!(x, E, W, Joint(λ), sz, it, nt)
    end
    r == "tv" && return solve!(x, E, Diff{D}(sz), Iso(λ), sz, it, nt)
    r == "atv" && return solve!(x, E, Diff{D}(sz), L1(λ), sz, it, nt)
    r == "tv2" && return solve!(x, E, Diff2{D}(sz, zeros(CF, prod(sz), D, nf)), Iso(λ), sz, it, nt)
    r == "ttv" && return solve!(x, E, TDiff(), L1(λ), sz, it, nt)
    if r == "tfourier"
        # `L1TemporalFourier` takes the norm of the unnormalized transform, √nf times the unitary one.
        return solve!(x, E, TFT(prod(sz), nf, 1), L1(λ * sqrt(Float32(nf))), sz, it, nt)
    end
    return fail("unknown regularizer: " * r)
end

ms(t) = string(Int((time_ns() - t) ÷ 1000)) * " us"
function reconstruct!(x::Img, E, sz, o::Settings, traj, nt::Int)
    t = time_ns()
    λ = Float32(o.term.weight)
    if o.noise_scaling
        scale = noise_scale(E, sz, length(x.f), traj)
        λ *= scale
        o.verbose && println(Core.stderr, "scale ", scale, " in ", ms(t))
    end
    t = time_ns()
    dispatch!(x, E, sz, o, λ, nt)
    o.verbose && println(Core.stderr, "solve ", ms(t))
    return x.a
end

function reconstruct(p::Problem, o::Settings, sz::NTuple{D, Int}, nt::Int) where {D}
    x = Img(sz, p.frames)
    isempty(p.trajectory) && return reconstruct!(x, Cart(p.kspace, p.maps, sz, p.frames, nt), sz, o, nothing, nt)
    return reconstruct!(x, NonCart(p.kspace, p.maps, p.trajectory, sz, p.frames, nt), sz, o, p.trajectory, nt)
end

"Reconstructed image as a vector: the voxels of all frames."
function reconstruct(p::Problem, o::Settings, nt::Int)
    o.term.weight >= 0 || fail("the regularization weight must not be negative")
    o.maxit >= 1 || fail("the number of iterations must be positive")
    o.term.block >= 1 || fail("the block size must be positive")
    (length(p.size) in (2, 3) && all(>=(1), p.size)) || fail("the image size must have 2 or 3 positive numbers")
    (p.size[1] > 2 && p.size[2] > 2) || fail("the image needs at least 3 voxels in x and y")
    n = prod(p.size); nc = size(p.maps, 2)
    (p.frames >= 1 && nc >= 1) || fail("the k-space is empty")
    size(p.maps, 1) == n || fail("the coil maps do not fit the image size")
    samples = isempty(p.trajectory) ? n : size(p.trajectory, 2)
    length(p.kspace) == samples * nc * p.frames || fail("the k-space does not fit the image, the coil maps or the trajectory")
    if !isempty(p.trajectory)
        (size(p.trajectory, 1) == length(p.size) && size(p.trajectory, 3) in (1, p.frames)) || fail("the trajectory does not fit the k-space")
        all(v -> abs(v) <= 0.5f0, p.trajectory) || fail("the trajectory leaves the k-space of the image size")
    end
    BLAS.set_num_threads(1)
    length(p.size) == 2 && return reconstruct(p, o, (p.size[1], p.size[2]), nt)
    return reconstruct(p, o, (p.size[1], p.size[2], p.size[3]), nt)
end
