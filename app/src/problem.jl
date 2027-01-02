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
    wavelet::String             # one of FILTERS
    free_margin::Bool           # a wavelet transform extends the image by unknowns, not by zeros
    block::Int                  # block size of the locally low-rank term
    ratio::Float64              # weight of the second order of TGV in units of the first
    lower::Float64              # bounds of the constraint
    upper::Float64
end
function Term(name, weight; levels = 2, wavelet = "db2", free_margin = true, block = 8, ratio = 2.0, lower = 0.0, upper = Inf)
    return Term(name, weight, levels, wavelet, free_margin, block, ratio, lower, upper)
end

struct Problem
    size::Vector{Int}           # 2 or 3 numbers
    frames::Int
    kspace::Vector{CF}          # scaled as by the unitary transform; Cartesian: the full grid, zero where not sampled
    maps::Matrix{CF}            # voxels, coils; without voxels when there are no maps
    trajectory::Array{Float32, 3}   # cycles per voxel; dimension, sample, frame. Empty for Cartesian data.
end

struct Settings
    terms::Vector{Term}
    maxit::Int
    noise_scaling::Bool
    verbose::Bool
end

# `L2Image` is λ²‖x‖², which the scaling of data and image leaves unchanged. `reconstruct` has the
# unnormalized transform in the data term of non-Cartesian data, n times the unitary one here.
tikhonov_weight(E::Cart, λ) = Float32(2 * λ^2)
tikhonov_weight(E::NonCart, λ) = Float32(2 * λ^2 * E.r^2)

ms(t) = string(Int((time_ns() - t) ÷ 1000)) * " us"
function reconstruct!(x::Img{D}, E, sz::NTuple{D, Int}, o::Settings, traj, nt::Int) where {D}
    t = time_ns()
    ridge = 0.0f0; scale = 1.0f0
    terms = Term[]
    for term in o.terms
        term.name == "l2" ? (ridge += tikhonov_weight(E, term.weight)) : push!(terms, term)
    end
    if o.noise_scaling && any(term -> term.name != "nonneg", terms)
        scale = noise_scale(E, sz, length(x.f), traj)
        o.verbose && println(Core.stderr, "scale ", scale, " in ", ms(t))
    end
    t = time_ns()
    operators = Operator{D}[]
    for term in terms
        push!(operators, Operator(term, sz, length(x.f), scale))
    end
    solve!(x, E, operators, ridge, sz, o.maxit, nt)
    o.verbose && println(Core.stderr, "solve ", ms(t))
    return x.a
end

function reconstruct(p::Problem, o::Settings, sz::NTuple{D, Int}, nt::Int) where {D}
    x = Img(sz, p.frames)
    isempty(p.trajectory) && return reconstruct!(x, Cart(p.kspace, p.maps, sz, p.frames, nt), sz, o, nothing, nt)
    return reconstruct!(x, NonCart(p.kspace, p.maps, p.trajectory, sz, p.frames, nt), sz, o, p.trajectory, nt)
end

function check(p::Problem)
    (length(p.size) in (2, 3) && all(>=(1), p.size)) || fail("the image size must have 2 or 3 positive numbers")
    (p.size[1] > 2 && p.size[2] > 2) || fail("the image needs at least 3 voxels in x and y")
    n = prod(p.size); nc = size(p.maps, 2)
    (p.frames >= 1 && nc >= 1) || fail("the k-space is empty")
    samples = isempty(p.trajectory) ? n : size(p.trajectory, 2)
    length(p.kspace) == samples * nc * p.frames || fail("the k-space does not fit the image, the coil maps or the trajectory")
    if !isempty(p.trajectory)
        (size(p.trajectory, 1) == length(p.size) && size(p.trajectory, 3) in (1, p.frames)) || fail("the trajectory does not fit the k-space")
        all(v -> abs(v) <= 0.5f0, p.trajectory) || fail("the trajectory leaves the k-space of the image size")
    end
    # The matrix factorizations are small or run in parallel on several threads.
    BLAS.set_num_threads(1)
    return
end
function check_maps(p::Problem)
    isempty(p.maps) && fail("k-space with coils needs sensitivity_maps")
    size(p.maps, 1) == prod(p.size) || fail("the coil maps do not fit the image size")
    return
end

"Reconstructed image as a vector: the voxels of all frames."
function reconstruct(p::Problem, o::Settings, nt::Int)
    o.maxit >= 1 || fail("the number of iterations must be positive")
    for term in o.terms
        term.weight >= 0 || fail("the regularization weight must not be negative")
        term.block >= 1 || fail("the block size must be positive")
        term.ratio > 0 || fail("the ratio of the weights must be positive")
        term.lower <= term.upper || fail("the lower bound must not exceed the upper bound")
    end
    check(p); check_maps(p)
    length(p.size) == 2 && return reconstruct(p, o, (p.size[1], p.size[2]), nt)
    return reconstruct(p, o, (p.size[1], p.size[2], p.size[3]), nt)
end
