divisible(sz, m::Int) = all(s -> s % m == 0, sz)
function check_levels(sz, levels::Int)
    divisible(sz, 2^levels) && return levels
    return fail("the wavelet transform needs an image size divisible by " * string(2^levels) * "; use fewer --levels, or Ristretto itself, which pads the image")
end
# `L2Image` is λ²‖x‖², which the scaling of data and image leaves unchanged. `reconstruct` has the
# unnormalized transform in the data term of non-Cartesian data, n times the unitary one here.
tikhonov_weight(E::Cart, λ) = Float32(2 * λ^2)
tikhonov_weight(E::NonCart, λ) = Float32(2 * λ^2 * E.r^2)

function dispatch!(x::Img{D}, E, sz::NTuple{D, Int}, o::ReconOptions, λ::Float32, nt::Int) where {D}
    it = o.maxit; r = o.regularizer; nf = length(x.f)
    nf == 1 && r in ("ttv", "tfourier", "llr") && fail(r * " needs more than one frame")
    r == "l2" && return solve!(x, E, Id(), L2(tikhonov_weight(E, o.lambda)), sz, it, nt)
    r == "l1" && return solve!(x, E, Id(), L1(λ), sz, it, nt)
    r == "nonneg" && return solve!(x, E, Id(), NonNeg(), sz, it, nt)
    r == "joint" && return solve!(x, E, Id(), Joint(λ), sz, it, nt)
    r == "llr" && return solve!(x, E, Id(), LLR{D}(λ, sz, o.block), sz, it, nt)
    if r == "wavelet" || r == "jointwavelet"
        W = Wav(sz, check_levels(sz, o.levels))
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
function reconstruct!(x::Img, E, sz, o::ReconOptions, traj, nt::Int)
    t = time_ns()
    λ = Float32(o.lambda)
    if o.scaling == "noise"
        scale = noise_scale(E, sz, length(x.f), traj)
        λ *= scale
        o.verbose && println(Core.stderr, "scale ", scale, " in ", ms(t))
    end
    t = time_ns()
    dispatch!(x, E, sz, o, λ, nt)
    o.verbose && println(Core.stderr, "solve ", ms(t))
    return x
end

function run_recon(sz::NTuple{D, Int}, k::Vector{CF}, kd::Vector{Int}, s::Matrix{CF}, o::ReconOptions, nt::Int) where {D}
    nf = kd[11]; x = Img(sz, nf)
    if o.trajectory === nothing
        (kd[1], kd[2], kd[3]) == (sz..., ntuple(_ -> 1, 3 - D)...) || fail("k-space and coil maps differ in size")
        reconstruct!(x, Cart(k, s, sz, nf, nt), sz, o, nothing, nt)
    else
        T, td = read_cfl(o.trajectory); check_dims(td, (1, 2, 3, 11), "trajectory")
        m = td[2] * td[3]
        (td[1] == 3 && kd[1] == 1 && kd[2] * kd[3] == m && td[11] in (1, nf)) || fail("trajectory does not match k-space")
        tr = zeros(Float32, D, m, td[11])
        for f in 1:td[11], j in 1:m, d in 1:D
            tr[d, j, f] = real(T[d + 3 * (j - 1 + m * (f - 1))]) / sz[d]
        end
        all(v -> abs(v) <= 0.5f0, tr) || fail("trajectory leaves the k-space of the image size")
        reconstruct!(x, NonCart(k, s, tr, sz, nf, nt), sz, o, tr, nt)
    end
    return x.a
end

function run_command(o::ReconOptions)
    o.lambda >= 0 || fail("--lambda must not be negative")
    nt = Threads.nthreads(); BLAS.set_num_threads(1); t = time_ns()
    k, kd = read_cfl(o.kspace); sv, sd = read_cfl(o.maps)
    check_dims(kd, (1, 2, 3, 4, 11), "k-space"); check_dims(sd, (1, 2, 3, 4), "coil maps")
    kd[4] == sd[4] || fail("k-space and coil maps differ in the number of coils")
    (sd[1] > 2 && sd[2] > 2) || fail("the image needs at least 3 voxels in x and y")
    s = reshape(sv, :, sd[4])
    o.verbose && println(Core.stderr, "threads ", nt, "\nload ", ms(t))
    x = sd[3] == 1 ? run_recon((sd[1], sd[2]), k, kd, s, o, nt) : run_recon((sd[1], sd[2], sd[3]), k, kd, s, o, nt)
    od = copy(sd); od[4] = 1; od[11] = kd[11]
    write_cfl(o.output, x, od)
    o.verbose && println(Core.stderr, "total ", ms(t))
    return
end

const VERSION_TEXT = string(pkgversion(Ristretto))
run_command(::Val{:info}) = println(Core.stdout, "ristretto ", VERSION_TEXT, " (Julia ", string(VERSION), ", ", Threads.nthreads(), " threads)")

function main(args::Vector{String})::Cint
    try
        options = runparse(COMMANDS, args; progname = "ristretto", help_flags = ["--help", "-h"])
        options isa OptParse.Status && return Cint(options)
        run_command(options)
        return 0
    catch e
        message = e isa CLIError ? e.message : e isa SystemError ? e.prefix * ": " * Libc.strerror(e.errnum) : string("unexpected ", nameof(typeof(e)))
        println(Core.stderr, "error: ", message)
        return 1
    end
end
