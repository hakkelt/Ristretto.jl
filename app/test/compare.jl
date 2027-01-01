# Compares the application with `reconstruct` on the same data, each term solved to convergence.
using LinearAlgebra: norm
using Random: Xoshiro
using Ristretto
using Test

const EXECUTABLE = get(ENV, "RISTRETTO_CLI", "")
if isempty(EXECUTABLE)
    include("../src/RistrettoApp.jl")
    run_cli(args) = RistrettoApp.main(args) == 0
else
    # The exit code of a process that a signal ended is 0.
    run_cli(args) = success(run(ignorestatus(`$EXECUTABLE $args`)))
end

function save(path, a::AbstractArray, dims)
    write(path * ".cfl", ComplexF32.(a))
    write(path * ".hdr", "# Dimensions\n" * join(dims, ' ') * "\n")
    return path
end
load(path, size) = read!(path * ".cfl", Array{ComplexF32}(undef, size))
padded(sz) = (sz..., ntuple(_ -> 1, 3 - length(sz))...)

function disk(sz, t = 0.0)
    r(I) = sum(d -> ((I[d] - 0.5) / sz[d] - 0.5)^2 / (0.38 - 0.05d)^2, eachindex(sz))
    q(I) = sum(d -> ((I[d] - 0.5) / sz[d] - 0.55)^2 / (0.1 + 0.05 * sinpi(2t))^2, eachindex(sz))
    return [ComplexF32((r(I) < 1) + 0.5 * (q(I) < 1)) for I in CartesianIndices(sz)]
end

function cli(dir, sz, nf, ksp, kdims, maps, args; traj = nothing)
    out = joinpath(dir, "out")
    files = [save(joinpath(dir, "k"), ksp, kdims), save(joinpath(dir, "s"), maps, (padded(sz)..., size(maps)[end])), out]
    if !isnothing(traj)
        save(joinpath(dir, "t"), [d <= length(sz) ? traj[d, i, j] * sz[d] : 0.0f0 for d in 1:3, i in axes(traj, 2), j in axes(traj, 3)], (3, size(traj, 2), size(traj, 3)))
        args = [args; "-t"; joinpath(dir, "t")]
    end
    run_cli(String["recon"; args; files]) || return nothing
    return load(out, nf == 1 ? sz : (sz..., nf))
end

as_tuple(x) = x isa Tuple ? x : (x,)

function compare(sz, nf, terms; radial = false)
    nc = 4
    rng = Xoshiro(1)
    maps = ComplexF32.(coil_sensitivities(sz, nc))
    truth = stack([disk(sz, (f - 1) / nf) for f in 1:nf])
    imgs = reshape(truth, sz..., 1, nf) .* maps
    named = length(sz) == 2 ? (:x, :y, :coil) : (:x, :y, :z, :coil)
    if radial
        t = radial_trajectory(2 * sz[1], 40)
        empty = NamedDimsArray{(:sample, :spoke, :coil)}(zeros(ComplexF32, 2 * sz[1], 40, nc))
        acq0 = AcquisitionInfo(empty; trajectory = t, sensitivity_maps = NamedDimsArray{named}(maps), image_size = sz)
        ksp = unname(Ristretto.get_encoding_operator(acq0) * NamedDimsArray{(:x, :y)}(truth[:, :, 1]))
        ksp = ksp .+ 0.02f0 * sqrt(Float32(prod(sz))) .* randn(rng, ComplexF32, size(ksp))
        acq = AcquisitionInfo(acq0; kspace_data = NamedDimsArray{(:sample, :spoke, :coil)}(ksp))
        kfile, kdims, traj = ksp, (1, size(ksp)...), unname(t)
    else
        mask = [mod(j, 2) == 0 || abs(j - sz[2] ÷ 2) < 5 for j in 1:sz[2]]
        D = ntuple(identity, length(sz))
        full = unname(Ristretto.get_encoding_operator(AcquisitionInfo(zeros(ComplexF32, size(imgs)[1:(end - 1)]); sensitivity_maps = maps, image_size = sz, is3D = length(sz) == 3)) * truth[ntuple(_ -> :, length(sz))..., 1])
        ksp = stack([unname(Ristretto.get_encoding_operator(AcquisitionInfo(zeros(ComplexF32, size(full)); sensitivity_maps = maps, image_size = sz, is3D = length(sz) == 3)) * truth[ntuple(_ -> :, length(sz))..., f]) for f in 1:nf])
        ksp = ksp .+ 0.02f0 * sqrt(Float32(prod(sz))) .* randn(rng, ComplexF32, size(ksp))
        sub = (:, mask, ntuple(_ -> :, length(sz) - 2)...)
        k = ksp[sub..., :, :]
        knames = length(sz) == 2 ? (:kx, :ky, :coil) : (:kx, :ky, :kz, :coil)
        k = nf == 1 ? NamedDimsArray{knames}(k[ntuple(_ -> :, ndims(k) - 1)..., 1]) : NamedDimsArray{(knames..., :time)}(k)
        acq = AcquisitionInfo(k; sensitivity_maps = NamedDimsArray{named}(maps), subsampling = sub, image_size = sz)
        filled = zero(ksp); filled[sub..., :, :] .= ksp[sub..., :, :]
        kfile, kdims, traj = filled, (padded(sz)..., nc, ntuple(_ -> 1, 6)..., nf), nothing
    end
    kfile = kfile ./ Float32(sqrt(prod(sz)))        # the unitary transform of BART files
    return mktempdir() do dir
        for (name, λ, term, args, tol) in terms
            x = unname(reconstruct(acq, IterativeReconstruction(as_tuple(term(λ))...; maxit = 3000, reltol = 1.0e-7)))
            y = cli(dir, sz, nf, kfile, kdims, maps, String["-R", name, "-r", join(λ, ','), "-i", "3000", args...]; traj)
            # The l1 objective is nearly flat in the frequencies radial data leave out, so there only the
            # predicted data are comparable.
            A = radial && name == "l1" ? v -> unname(Ristretto.get_encoding_operator(acq) * NamedDimsArray{(:x, :y)}(v)) : identity
            e = isnothing(y) ? Inf : norm(A(x) - A(y)) / norm(A(x))
            println(rpad("$name $(sz) $(nf) frames$(radial ? " radial" : "")", 44), round(e; sigdigits = 2))
            @test e < tol
        end
    end
end

# Weights that shape the image: without them the small ones leave an ill-conditioned radial problem,
# which neither solver brings to convergence.
spatial(tol; l2 = 0.3, l1 = 0.5) = [
    ("wavelet", 1.0, λ -> L1Wavelet(λ), [], tol),
    ("tv", 1.0, λ -> TotalVariation(λ), [], tol),
    ("atv", 1.0, λ -> AnisotropicTotalVariation(λ), [], tol),
    ("tv2", 1.0, λ -> SecondOrderTotalVariation(λ), [], tol),
    ("l2", l2, λ -> L2Image(λ), [], tol),
    ("l1", l1, λ -> L1Image(λ), [], tol),
    ("tgv", 1.0, λ -> TotalGeneralizedVariation(λ), [], tol),
    ("wavelet,tv", (0.5, 0.5), λ -> (L1Wavelet(λ[1]), TotalVariation(λ[2])), [], tol),
]
@testset "agreement with reconstruct" begin
    compare((64, 48), 1, spatial(5.0e-3))
    compare((64, 64), 1, spatial(1.0e-2; l2 = 20.0, l1 = 10.0); radial = true)
    compare(
        (64, 48), 1, [
            ("wavelet", 1.0, λ -> L1Wavelet(λ; wavelet = WT.db4, levels = 3), ["--wavelet", "db4", "--levels", "3"], 5.0e-3),
            ("wavelet", 1.0, λ -> L1Wavelet(λ; wavelet = WT.haar), ["--wavelet", "haar"], 5.0e-3),
            ("nonneg", 0.0, λ -> NonNegative(; complex_handling = :real), [], 5.0e-3),
            ("nonneg,tv,l2", (0.0, 1.0, 0.3), λ -> (NonNegative(; complex_handling = :real), TotalVariation(λ[2]), L2Image(λ[3])), [], 5.0e-3),
        ]
    )
    compare(
        (62, 45), 1, [
            ("wavelet", 1.0, λ -> L1Wavelet(λ), [], 5.0e-3),
            ("wavelet", 1.0, λ -> L1Wavelet(λ; padding = :zero), ["--padding", "zero"], 5.0e-3),
        ]
    )
    compare((32, 32, 16), 1, [spatial(5.0e-3)[1:2]; spatial(5.0e-3)[7]])
    compare(
        (32, 32), 6, [
            ("ttv", 1.0, λ -> TemporalTotalVariation(λ), [], 5.0e-3),
            ("tfourier", 1.0, λ -> L1TemporalFourier(λ), [], 5.0e-3),
            ("joint", 1.0, λ -> JointSparsity(λ; group_dim = :time), [], 5.0e-3),
            ("llr", 2.0, λ -> LocallyLowRank(λ; block_size = 8), [], 5.0e-3),
            ("wavelet", 1.0, λ -> L1Wavelet(λ), [], 5.0e-3),
            ("llr,ttv", (1.0, 0.5), λ -> (LocallyLowRank(λ[1]; block_size = 8), TemporalTotalVariation(λ[2])), [], 5.0e-3),
        ]
    )
end
