"""
    SPIRiTConsistency(kernel, λ = 1.0)

Self-consistency k-space convolution regularization term ``\\tfrac{\\lambda}{2}\\|(I - G)\\,k\\|_2^2``
for SPIRiT reconstruction (Lustig & Pauly 2010, MRM 64:457-471), where ``k`` is the multi-channel
k-space and ``G`` the calibrated coil-mixing convolution. `kernel` is the `Kx × Ky × Nc × Nc` array
[`spirit_kernel`](@ref) returns.
"""
struct SPIRiTConsistency{K, R <: Real} <: Regularization
    kernel::K
    λ::R
    function SPIRiTConsistency(kernel::K, λ::R = 1.0) where {K, R <: Real}
        @argcheck λ >= 0 "λ must be non-negative"
        return new{K, R}(kernel, λ)
    end
end

scale_regularization(reg::SPIRiTConsistency, factor::Real) = SPIRiTConsistency(reg.kernel, reg.λ * factor)

bind_dimensions(reg::SPIRiTConsistency, ::Any) = reg

"""
    _spirit_plane_dft(T, Nx, Ny, batch; threaded)

Planned batched 2D `DFT` over the `(1, 2)` axes of an `Nx×Ny×batch` complex array, `BACKWARD`
normalized (`dft * ·` is the unnormalized forward transform, `dft' * ·` the `1/N` inverse) — the
same convention the raw `fft` / `ifft` calls it replaces had.
"""
function _spirit_plane_dft(::Type{T}, Nx::Integer, Ny::Integer, batch::Integer; threaded::Bool) where {T}
    return DFT(
        zeros(T, Nx, Ny, batch), (1, 2);
        normalization = FFTWOperators.BACKWARD,
        num_threads = threaded ? nthreads() : 1,
    )
end

"""
    _spirit_gfft(kernel, Nx, Ny; threaded)

Zero-pad the calibrated `Kx×Ky×Nc×Nc` SPIRiT kernel onto the full `Nx×Ny` grid and Fourier
transform every coil-pair slice in one batched apply, yielding the `Nx×Ny×Nc×Nc` frequency-domain
convolution kernel `Ĝ` with `Ĝ[:, :, src, target]` layout.

The kernel is *reversed* along both k-space axes before zero-padding. Calibration
([`spirit_kernel`](@ref)) fits a **correlation** — the target sample is the weighted sum
of `x[n + m]` over the patch offsets `m` — while multiplying by `Ĝ` in the frequency domain applies
a **convolution**, `Σₘ h[m] x[n − m]`. Reversing the taps (`h[m] = kernel[−m]`) makes the two agree;
without it the fitted neighborhood is applied point-reflected through the kernel centre and the
self-consistency relation is badly violated (Lustig & Pauly's reference implementation performs the
same flip).
"""
function _spirit_gfft(kernel::AbstractArray, Nx::Integer, Ny::Integer; threaded::Bool = true)
    Kx, Ky, Nc, _ = size(kernel)
    T = eltype(kernel)
    pad_x, pad_y = Kx ÷ 2, Ky ÷ 2
    # Position of the kernel centre after the reversal below, so the circshift lands it on index 1.
    shift_x, shift_y = Kx - pad_x - 1, Ky - pad_y - 1
    padded = zeros(T, Nx, Ny, Nc * Nc)
    for tgt in 1:Nc, src in 1:Nc
        # Column-major flattening of the trailing `(src, target)` pair, so the `reshape` below puts
        # `kernel[:, :, src, tgt]` back at `Ĝ[:, :, src, tgt]` — the layout `mul!` indexes with.
        idx = src + (tgt - 1) * Nc
        slice = @view padded[:, :, idx]
        slice[1:Kx, 1:Ky] .= @view kernel[Kx:-1:1, Ky:-1:1, src, tgt]
        padded[:, :, idx] .= circshift(slice, (-shift_x, -shift_y))
    end
    dft = _spirit_plane_dft(T, Nx, Ny, Nc * Nc; threaded)
    return reshape(dft * padded, Nx, Ny, Nc, Nc)
end

"""
    SPIRiTConsistencyOp{T} <: AbstractOperators.LinearOperator

The SPIRiT self-consistency operator `(I − G)` on the multi-channel k-space `ℂ^{Nx×Ny×Nc}`, where
`G` is the calibrated coil-mixing convolution. The forward/adjoint transforms go through one cached
planned `DFT`, and the frequency-domain coil mix accumulates into reused scratch, so `mul!` is
allocation-free in steady state. Owns its scratch ⇒ not thread-safe; `copy_operator` gives a copy
its own buffers and plan.
"""
struct SPIRiTConsistencyOp{
        T, D <: AbstractOperators.AbstractOperator, A4 <: AbstractArray{T, 4}, A3 <: AbstractArray{T, 3},
    } <: AbstractOperators.LinearOperator
    G_fft::A4
    dft::D
    x_freq::A3
    acc::A3
    Gx::A3
end

function SPIRiTConsistencyOp(G_fft::AbstractArray{T, 4}, Nx::Integer, Ny::Integer; threaded::Bool = true) where {T}
    Nc = size(G_fft, 3)
    dft = _spirit_plane_dft(T, Nx, Ny, Nc; threaded)
    scratch() = zeros(T, Nx, Ny, Nc)
    return SPIRiTConsistencyOp(G_fft, dft, scratch(), scratch(), scratch())
end

function _spirit_consistency_mul!(y::AbstractArray, op::SPIRiTConsistencyOp, x::AbstractArray, adjoint::Bool)
    AbstractOperators.check(y, op, x)   # domain and codomain coincide, so one check covers both directions
    Nc = size(x, 3)
    mul!(op.x_freq, op.dft, x)                    # batched unnormalized forward DFT, all coils
    fill!(op.acc, zero(eltype(op.acc)))
    Ĝ, xf, ac = op.G_fft, op.x_freq, op.acc
    Nkx, Nky = size(ac, 1), size(ac, 2)
    @inbounds for d in 1:Nc, c in 1:Nc, py in 1:Nky, px in 1:Nkx
        g = adjoint ? conj(Ĝ[px, py, d, c]) : Ĝ[px, py, c, d]
        ac[px, py, d] += xf[px, py, c] * g
    end
    mul!(op.Gx, op.dft', op.acc)                  # batched 1/N inverse DFT, all coils
    @. y = x - op.Gx
    return y
end

mul!(y::AbstractArray, op::SPIRiTConsistencyOp, x::AbstractArray) = _spirit_consistency_mul!(y, op, x, false)
function mul!(y::AbstractArray, adj::AbstractOperators.AdjointOperator{<:SPIRiTConsistencyOp}, x::AbstractArray)
    return _spirit_consistency_mul!(y, adj.A, x, true)
end

Base.size(op::SPIRiTConsistencyOp) = (size(op.x_freq), size(op.x_freq))
AbstractOperators.domain_type(::SPIRiTConsistencyOp{T}) where {T} = T
AbstractOperators.codomain_type(::SPIRiTConsistencyOp{T}) where {T} = T
AbstractOperators.domain_array_type(::SPIRiTConsistencyOp{T}) where {T} = Array{T}
AbstractOperators.codomain_array_type(::SPIRiTConsistencyOp{T}) where {T} = Array{T}
AbstractOperators.fun_name(::SPIRiTConsistencyOp) = "(I-G)"
AbstractOperators.is_thread_safe(::SPIRiTConsistencyOp) = false

function AbstractOperators._copy_operator_impl(op::SPIRiTConsistencyOp; storage_type = nothing, threaded = nothing)
    Nx, Ny, Nc = size(op.x_freq)
    dft = _spirit_plane_dft(eltype(op.x_freq), Nx, Ny, Nc; threaded = threaded === nothing ? true : threaded)
    scratch() = zeros(eltype(op.x_freq), Nx, Ny, Nc)
    return SPIRiTConsistencyOp(copy(op.G_fft), dft, scratch(), scratch(), scratch())
end

function get_operator(reg::SPIRiTConsistency, x::AbstractArray; threaded::Bool = true)
    Nx, Ny = size(x, 1), size(x, 2)
    G_fft = _spirit_gfft(reg.kernel, Nx, Ny; threaded)
    op = SPIRiTConsistencyOp(complex(eltype(x)).(G_fft), Nx, Ny; threaded)
    return x isa NamedDimsArray ? NamedDimsOp{dimnames(x), dimnames(x)}(op) : op
end

function materialize(reg::SPIRiTConsistency, x::Variable{T}; threaded::Bool) where {T}
    op = get_operator(reg, ~x; threaded)
    R = real(T)
    repr = @sprintf "½‖(I - G) ⋅ %s‖₂²" get_name(x)
    return StructuredOptimization.Term(1, SqrNormL2(R(reg.λ)), op * x, repr)
end

get_affected_dims(::SPIRiTConsistency, image_dims) = image_dims

"""
    SPIRiT{C <: CoilCombination} <: DirectMethod

Iterative Self-consistent Parallel Imaging Reconstruction (Lustig & Pauly 2010).
Calibrates local multi-channel k-space convolution kernels from central ACS data and solves
for missing k-space samples using self-consistency iterations.

# Fields
- `kernel_size`: Size of convolution kernel `(Kx, Ky)` (default: `(5, 5)`).
- `calib_size`: largest calibration window, centered on the k-space center (default: `(24, 24)`).
  The kernel is fitted on the fully sampled rectangle around the center inside this window, so a
  window larger than the ACS block is clipped to it.
- `calibration`: what the kernel is fitted on: `:kspace`, the fully sampled rectangle around the
  k-space center, or `:extra_profiles`, the acquisition's `:calibration` profiles (see
  [`extra_profiles`](@ref)) placed on the k-space grid, one block per slice. The profiles are only
  fitted on, never used as data. An acquisition that carries calibration profiles must name one;
  without them the default `nothing` means `:kspace`.
- `maxit`: Number of iterations (default: `25`).
- `calib_λ`: Relative Tikhonov regularization of the kernel calibration solve (default: `1.0e-4`).
  The ACS system is close to rank-deficient — neighboring k-space samples are highly correlated —
  so the unregularized least-squares fit produces a kernel that amplifies noise and extrapolation
  error. The penalty is scaled by `‖X‖²/n` so the value is dimensionless; set it to `0` to recover
  the plain least-squares solve.
- `coil_combination`: how the reconstructed channels are combined: `RootSumSquares()` (default),
  `AdjointSensitivity()` (needs sensitivity maps) or `NoCoilCombination()`.
- `iterative`: If `true`, lowers to an `IterativeReconstruction` with a `KSpaceToImage` signal model,
  a [`SPIRiTConsistency`](@ref) term built from [`spirit_kernel`](@ref), and hard data
  consistency.

SPIRiT reconstructs 2D k-space. The direct form reconstructs trailing axes after the coil axis
(frames, slices) one at a time, each with a kernel calibrated on its own data; the iterative form
takes a single frame.
"""
struct SPIRiT{C <: CoilCombination} <: DirectMethod
    kernel_size::Tuple{Int, Int}
    calib_size::Tuple{Int, Int}
    calibration::Union{Nothing, Symbol}
    maxit::Int
    calib_λ::Float64
    coil_combination::C
    iterative::Bool
    function SPIRiT(;
            kernel_size = (5, 5),
            calib_size = (24, 24),
            calibration::Union{Nothing, Symbol} = nothing,
            maxit = 25,
            calib_λ = 1.0e-4,
            coil_combination::CoilCombination = RootSumSquares(),
            iterative::Bool = false,
        )
        @argcheck calib_λ >= 0 "SPIRiT calib_λ must be non-negative"
        @argcheck calibration in (nothing, :kspace, :extra_profiles) "SPIRiT calibration must be :kspace or :extra_profiles, got $(repr(calibration))"
        return new{typeof(coil_combination)}(
            (kernel_size[1], kernel_size[2]),
            (calib_size[1], calib_size[2]),
            calibration,
            maxit,
            Float64(calib_λ),
            coil_combination,
            iterative,
        )
    end
end

"""
    spirit_kernel(acq::CartesianAcquisitionInfo; kernel_size = (5, 5), calib_size = (24, 24), calib_λ = 1.0e-4, calibration = nothing)

Calibrate the SPIRiT kernel of a 2D multi-coil acquisition: a `Kx × Ky × Nc × Nc` array whose slice
`kernel[:, :, src, tgt]` holds the weights with which coil `src`'s neighborhood predicts coil
`tgt`'s sample at the kernel center. The center tap of each coil's own channel is zero. Pass the
result to [`SPIRiTConsistency`](@ref).

The kernel is fitted by least squares on the fully sampled rectangle around the k-space center
inside the `calib_size` window, with the relative Tikhonov penalty `calib_λ`, or on the calibration
profiles with `calibration = :extra_profiles` (see [`SPIRiT`](@ref)).
Throws an `ArgumentError` when that rectangle has too few patches for the kernel, or when the
acquisition has more than one frame.
"""
function spirit_kernel(
        acq::CartesianAcquisitionInfo; kernel_size = (5, 5), calib_size = (24, 24), calib_λ::Real = 1.0e-4,
        calibration::Union{Nothing, Symbol} = nothing,
    )
    @argcheck calib_λ >= 0 "calib_λ must be non-negative"
    kernel_size = (kernel_size[1], kernel_size[2])
    _check_direct_2d("spirit_kernel", acq)
    _direct_frames(acq) == 1 || throw(
        ArgumentError(
            "spirit_kernel calibrates one multi-coil 2D k-space, but this acquisition has $(_direct_frames(acq)) " *
                "frames after its coil axis. Calibrate on one frame's acquisition."
        )
    )
    source = _calibration_source(acq, calibration, "calibrate the SPIRiT kernel on")
    _reject_partitioned(acq.kspace_data, "SPIRiT kernel calibration")
    cal, cal_frame, mask = _kernel_calibration(acq, source, _direct_frames_view(_get_full_kspace(acq), acq))
    rx, ry = _spirit_calibration_region(acq, mask, source, kernel_size, calib_size)
    return _spirit_calibrate(view(cal, :, :, :, cal_frame[1]), rx, ry, kernel_size, calib_λ)
end

# The calibration rectangle in `mask` (see `_calibration_mask`), checked to hold more patches
# than the kernel has weights.
function _spirit_calibration_region(acq::CartesianAcquisitionInfo, mask, source, kernel_size, calib_size)
    rx, ry = _calibration_region(mask, calib_size)
    Kx, Ky = kernel_size
    n_patches = max(0, length(rx) - Kx + 1) * max(0, length(ry) - Ky + 1)
    n_weights = Kx * Ky * _coil_count(acq)
    n_patches > n_weights || throw(
        ArgumentError(
            "SPIRiT's calibration region is $(length(rx))×$(length(ry)) samples (the fully sampled rectangle " *
                (source === :kspace ? "" : "of the calibration profiles ") * "around the k-space center inside the calib_size = $(Tuple(calib_size)) window), which gives $n_patches " *
                "calibration patches for the $n_weights weights of a kernel_size = $(Tuple(kernel_size)) kernel. " *
                "Acquire a larger fully sampled center, or use a larger calib_size or a smaller kernel_size."
        )
    )
    return rx, ry
end

# Fit the kernel on the `rx × ry` block of one `Nx × Ny × Nc` frame.
function _spirit_calibrate(frame::AbstractArray{T, 3}, rx, ry, kernel_size, calib_λ) where {T}
    Nc = size(frame, 3)
    calib = frame[rx, ry, :]
    cal_kx, cal_ky = length(rx), length(ry)
    Kx, Ky = kernel_size
    center_idx = Kx ÷ 2 + 1 + (Ky ÷ 2) * Kx

    num_b = (cal_kx - Kx + 1) * (cal_ky - Ky + 1)
    A_mat = zeros(T, num_b, Kx * Ky * Nc)
    b = 1
    for bx in 1:(cal_kx - Kx + 1), by in 1:(cal_ky - Ky + 1)
        A_mat[b, :] = reshape(calib[bx:(bx + Kx - 1), by:(by + Ky - 1), :], :)
        b += 1
    end

    G_kernels = zeros(T, Kx, Ky, Nc, Nc)
    for target_c in 1:Nc
        target_feat_idx = center_idx + (target_c - 1) * (Kx * Ky)
        src_cols = filter(!=(target_feat_idx), 1:(Kx * Ky * Nc))
        w = _tikhonov_solve(A_mat[:, src_cols], A_mat[:, target_feat_idx], calib_λ)
        full_w = zeros(T, Kx * Ky * Nc)
        full_w[src_cols] = w
        G_kernels[:, :, :, target_c] = reshape(full_w, Kx, Ky, Nc)
    end
    return G_kernels
end

function check_applicable(method::SPIRiT, acq::CartesianAcquisitionInfo)
    _check_direct_2d(method, acq)
    _check_adjoint_needs_maps(method, acq)
    if method.iterative && _direct_frames(acq) > 1
        throw(
            ArgumentError(
                "SPIRiT(iterative = true) solves for one multi-coil 2D k-space, but this acquisition has " *
                    "$(_direct_frames(acq)) frames after its coil axis. Use SPIRiT(iterative = false), which " *
                    "reconstructs the frames one at a time, or reconstruct each frame's acquisition separately."
            )
        )
    end
    _reject_partitioned(acq.kspace_data, "SPIRiT kernel calibration")
    source = _calibration_source(acq, method.calibration, "calibrate the SPIRiT kernel on")
    _spirit_calibration_region(acq, _calibration_mask(acq, source), source, method.kernel_size, method.calib_size)
    return nothing
end

function lower(method::SPIRiT, acq::CartesianAcquisitionInfo)
    method = _with_calibration_source(method, acq)
    method.iterative || return method
    # `reconstruct` checks the lowered method, which no longer knows it came from SPIRiT.
    check_applicable(method, acq)
    kernel = spirit_kernel(acq; method.kernel_size, method.calib_size, method.calib_λ, method.calibration)
    return IterativeReconstruction(
        SPIRiTConsistency(kernel);
        signal_model = KSpaceToImage(method.coil_combination),
        fidelity = HardConsistency(),
        algorithm = FISTA(adaptive = true),
        maxit = method.maxit,
    )
end

progress_total(method::SPIRiT, acq_data) = method.maxit * _direct_frames(acq_data)
_runs_on_host(::SPIRiT) = true

function _direct_reconstruct(
        acq::CartesianAcquisitionInfo, method::SPIRiT;
        progress = nothing, threaded::Bool = true,
    )
    raw_ksp = _get_full_kspace(acq)
    Nx, Ny = size(raw_ksp, 1), size(raw_ksp, 2)
    mask = reshape(to_displayable_mask(acq.subsampling, (Nx, Ny)), Nx, Ny, 1)
    _reject_partitioned(acq.kspace_data, "SPIRiT kernel calibration")
    frames = _direct_frames_view(raw_ksp, acq)
    source = _calibration_source(acq, method.calibration, "calibrate the SPIRiT kernel on")
    cal, cal_frame, cal_mask = _kernel_calibration(acq, source, frames)
    rx, ry = _spirit_calibration_region(acq, cal_mask, source, method.kernel_size, method.calib_size)
    ksp_recon = similar(raw_ksp)
    out = reshape(ksp_recon, size(frames))
    T = complex(eltype(raw_ksp))

    op = nothing
    for f in axes(frames, 4)
        raw = view(frames, :, :, :, f)
        kernel = _spirit_calibrate(view(cal, :, :, :, cal_frame[f]), rx, ry, method.kernel_size, method.calib_λ)
        G_fft = T.(_spirit_gfft(kernel, Nx, Ny; threaded))
        # Every frame has its own kernel but the same grid, so the planned transform and the
        # scratch of the first frame's operator are reused.
        op = isnothing(op) ? SPIRiTConsistencyOp(G_fft, Nx, Ny; threaded) :
            SPIRiTConsistencyOp(G_fft, op.dft, op.x_freq, op.acc, op.Gx)
        # Iterative projection onto data consistency + G convolution. `op` applies (I − G), so the
        # G-convolved estimate is `x_ksp − (I − G) x_ksp`.
        x_ksp = copy(raw)
        img_minus_g = similar(x_ksp)
        for _ in 1:(method.maxit)
            mul!(img_minus_g, op, x_ksp)
            x_ksp = ifelse.(mask, raw, x_ksp .- img_minus_g)
            isnothing(progress) || progress()
        end
        out[:, :, :, f] = x_ksp
    end

    return _kspace_to_image(ksp_recon, method.coil_combination, acq.sensitivity_maps, acq; threaded)
end
