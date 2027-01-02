"""
    GRAPPA(; kernel_size = (4, 3), calib_size = (24, 24), calibration = nothing,
           calib_λ = 1.0e-4, coil_combination = RootSumSquares())

Generalized autocalibrating partially parallel acquisitions (Griswold et al. 2002, MRM
47:1202-1210): synthesize each missing k-space line by a multi-channel convolution of its acquired
neighbors, with kernels fitted on fully sampled calibration data. One kernel is fitted per
missing-line offset of the stride `R`, which is read from the sampling mask.

# Keywords
- `kernel_size`: `(Kx, Ky)`, the number of `kx` taps and of source `ky` lines (spaced `R` apart)
  per kernel.
- `calib_size`: the largest calibration window, centered on the k-space center; the kernel is
  fitted on its fully sampled part.
- `calibration`: what the kernel is fitted on: `:kspace`, the fully sampled block around the
  k-space center, or `:extra_profiles`, the acquisition's `:calibration` profiles (see
  [`extra_profiles`](@ref)), one block per slice and used for the fit only. An acquisition that
  carries calibration profiles must name one; without them `nothing` means `:kspace`.
- `calib_λ`: relative Tikhonov regularization of the kernel fit, scaled by `‖S‖²/n` of the source
  matrix `S`; `0` is the plain least-squares fit.
- `coil_combination`: `RootSumSquares()`, `AdjointSensitivity()` (needs sensitivity maps) or
  `NoCoilCombination()`.

The phase-encoding pattern must be regular: a fixed stride `R`, fully sampled `kx` lines and a
contiguous calibration block with enough patches for the kernel. [`reconstruct`](@ref) rejects
anything else, random and variable-density masks included, with an `ArgumentError`; use
[`SPIRiT`](@ref) or an [`IterativeReconstruction`](@ref) for those. GRAPPA reconstructs 2D k-space;
the axes after the coil axis (frames, slices) are reconstructed one at a time, each with kernels
calibrated on its own data.
"""
struct GRAPPA{C <: CoilCombination} <: DirectMethod
    kernel_size::Tuple{Int, Int}
    calib_size::Tuple{Int, Int}
    calibration::Union{Nothing, Symbol}
    calib_λ::Float64
    coil_combination::C
    function GRAPPA(;
            kernel_size = (4, 3),
            calib_size = (24, 24),
            calibration::Union{Nothing, Symbol} = nothing,
            calib_λ::Real = 1.0e-4,
            coil_combination::CoilCombination = RootSumSquares(),
        )
        # Not `@argcheck`, which `juliac --trim` cannot compile.
        calib_λ >= 0 || throw(ArgumentError("GRAPPA calib_λ must be non-negative"))
        calibration in (nothing, :kspace, :extra_profiles) ||
            throw(ArgumentError("GRAPPA calibration must be :kspace or :extra_profiles, got $(repr(calibration))"))
        return new{typeof(coil_combination)}(
            (kernel_size[1], kernel_size[2]),
            (calib_size[1], calib_size[2]),
            calibration,
            Float64(calib_λ),
            coil_combination,
        )
    end
end

# One tick per ky line of the synthesis loop below, per frame; already-acquired lines tick too, so
# the bar is over the full ky extent rather than only the missing lines.
progress_total(::GRAPPA, acq_data) = get_image_size(acq_data)[2] * _direct_frames(acq_data)
_runs_on_host(::GRAPPA) = true
lower(method::GRAPPA, acq::CartesianAcquisitionInfo) = _with_calibration_source(method, acq)

"""
    _grappa_ky_pattern(acq::CartesianAcquisitionInfo)

Describe the phase-encoding pattern of `acq` as `(acquired, R, acs, gaps, mask)`: the per-`ky`
acquired flags, the undersampling stride `R` (`1` when nothing is missing), the `UnitRange` of the
longest fully sampled block (empty when there is none), the gaps between acquired lines and the
`Nx × Ny` sampling mask. Throws when the frequency-encoding direction is itself subsampled, since
GRAPPA's kernel assumes complete `kx` lines.
"""
function _grappa_ky_pattern(acq::CartesianAcquisitionInfo)
    # One pattern per frame has no single `(acquired, R, acs)` answer, and `to_displayable_mask`
    # would report only that it cannot read the spec. Say what is actually unsupported.
    _reject_partitioned(acq.kspace_data, "GRAPPA/SPIRiT kernel calibration")
    Nx, Ny = get_image_size(acq)[1], get_image_size(acq)[2]
    return _grappa_ky_pattern(to_displayable_mask(acq.subsampling, (Nx, Ny)))
end
# The command-line application in `app/` compiles this method, the checks below and `_grappa_frame!`
# with `juliac --trim`: the type of every call in them must be inferrable from the argument types.
function _grappa_ky_pattern(mask::AbstractMatrix{Bool})
    Ny = size(mask, 2)
    acquired = vec(any(mask; dims = 1))
    all(ky -> !acquired[ky] || all(@view mask[:, ky]), 1:Ny) ||
        throw(ArgumentError("GRAPPA requires fully sampled readout (kx) lines, but the sampling pattern subsamples the frequency-encoding direction as well."))

    lines = findall(acquired)
    isempty(lines) && throw(ArgumentError("GRAPPA reconstruction requires at least one acquired phase-encoding line."))
    gaps = diff(lines)
    strides = filter(>(1), gaps)
    # The stride is the *most common* gap larger than one, not the smallest: the two gaps that
    # bridge the ACS block back onto the lattice are whatever the block's edges happen to leave
    # (often smaller than R), so `minimum` mis-detects R = 2 for, say, an R = 3 acquisition.
    R = if isempty(strides)
        1
    else
        counts = Dict{Int, Int}()
        for g in strides
            counts[g] = get(counts, g, 0) + 1
        end
        best = maximum(values(counts))
        minimum(g for (g, n) in counts if n == best)
    end

    # The autocalibration block is the longest run of consecutive acquired lines.
    runs = UnitRange{Int}[]
    start = 1
    for i in eachindex(gaps)
        if gaps[i] != 1
            push!(runs, lines[start]:lines[i])
            start = i + 1
        end
    end
    push!(runs, lines[start]:lines[end])
    filter!(r -> length(r) > 1, runs)
    acs = isempty(runs) ? (1:0) : argmax(length, runs)
    return acquired, R, acs, gaps, mask
end

# Source ky rows of a kernel, relative to the acquired line `ky0` just below a target at `ky0 + t`
# (`t = 1 … R-1`): `Ky_src` lines spaced `R` apart.
_grappa_source_rows(Ky_src, R) = ((0:(Ky_src - 1)) .- (Ky_src - 1) ÷ 2) .* R

# Kernel-placement rows inside a calibration block of `cal_ky` lines for the offset-`t` kernel: every
# source row and the target row `by + t` must fall inside the block.
function _grappa_placements(rows, t, cal_ky)
    return (1 - minimum(rows)):min(cal_ky - maximum(rows), cal_ky - t)
end

# Calibration patches available to the worst-placed offset kernel.
function _grappa_patch_count(Kx, Ky_src, R, cal_kx, cal_ky)
    rows = _grappa_source_rows(Ky_src, R)
    return minimum(t -> max(0, cal_kx - Kx + 1) * length(_grappa_placements(rows, t, cal_ky)), 1:(R - 1))
end

function check_applicable(method::GRAPPA, acq::CartesianAcquisitionInfo)
    _check_direct_2d(method, acq)
    _check_adjoint_needs_maps(method, acq)
    isnothing(acq.subsampling) &&
        throw(ArgumentError("GRAPPA reconstruction requires an undersampled Cartesian acquisition, but `acq.subsampling` is `nothing`."))

    acquired, R, acs, gaps, mask = _grappa_ky_pattern(acq)
    source = _calibration_source(acq, method.calibration, "calibrate the GRAPPA kernel on")
    R == 1 && return nothing   # fully sampled along ky: nothing to synthesize

    _check_grappa_lattice(acquired, R, acs, gaps)
    source === :kspace && isempty(acs) &&
        throw(ArgumentError("GRAPPA requires a fully sampled autocalibration (ACS) region, but the sampling mask has no run of consecutive phase-encoding lines."))
    _check_grappa_patches(method, R, _calibration_mask(acq, source), _coil_count(acq), source)
    return nothing
end

# Throws unless the acquired lines outside the calibration block lie on one lattice of stride `R`.
function _check_grappa_lattice(acquired, R, acs, gaps)
    # The kernel is fitted once per missing-line offset `t = 1 … R-1` and reused everywhere, so
    # outside the ACS block every acquired line must sit on one lattice of stride `R`. A random or
    # variable-density mask has no such lattice: the kernel would be applied to source lines it was
    # never calibrated for (or to lines that were not acquired at all), silently producing garbage.
    lines = findall(acquired)
    lattice = setdiff(lines, acs)
    origin = isempty(lattice) ? first(lines) : first(lattice)
    off_lattice = filter(l -> mod(l - origin, R) != 0, lattice)
    isempty(off_lattice) ||
        throw(
        ArgumentError(
            "GRAPPA requires a regularly undersampled phase-encoding pattern (a fixed stride R plus a contiguous ACS block), " *
                "but $(length(off_lattice)) of the $(length(lattice)) acquired lines outside the ACS block do not lie on the " *
                "stride-$R lattice (line-to-line gaps [$(join(sort(unique(gaps)), ", "))]). " *
                "Random / variable-density patterns are not GRAPPA-reconstructible; use a calibrationless or compressed-sensing method instead."
        ),
    )
    return nothing
end

# Throws unless the fully sampled part of the calibration window of `mask` determines the kernel weights.
function _check_grappa_patches(method::GRAPPA, R, mask, coils, source)
    rx, ry = _calibration_region(mask, method.calib_size)
    Kx, Ky_src = method.kernel_size[1], max(2, method.kernel_size[2])
    n_patches = isempty(ry) ? 0 : _grappa_patch_count(Kx, Ky_src, R, length(rx), length(ry))
    n_weights = Kx * Ky_src * coils
    n_patches > n_weights ||
        throw(
        ArgumentError(
            "GRAPPA's calibration region is $(length(rx))×$(length(ry)) samples (the fully sampled part of the " *
                (source === :kspace ? "" : "calibration profiles in the ") * "calib_size = ($(join(method.calib_size, ", "))) window around the k-space center), which gives $n_patches " *
                "calibration patches for the $n_weights weights of a kernel_size = ($(join(method.kernel_size, ", "))) kernel at R = $R. " *
                "Acquire a longer ACS block, or use a larger calib_size or a smaller kernel_size."
        ),
    )
    return nothing
end

# Kernel weights for the offset-`t` target line, fitted on the `cal_kx × cal_ky × Nc` block `calib`.
function _grappa_weights(calib::AbstractArray{T, 3}, Kx, rows, t, calib_λ) where {T}
    cal_kx, cal_ky, Nc = size(calib)
    xc = Kx ÷ 2
    placements = _grappa_placements(rows, t, cal_ky)
    num_b = (cal_kx - Kx + 1) * length(placements)
    S = zeros(T, num_b, Kx * length(rows) * Nc)
    target = zeros(T, num_b, Nc)
    patch = zeros(T, Kx, length(rows), Nc)
    b = 1
    for bx in 1:(cal_kx - Kx + 1), by in placements
        for (jy, ro) in enumerate(rows)
            patch[:, jy, :] = calib[bx:(bx + Kx - 1), by + ro, :]
        end
        S[b, :] = reshape(patch, :)
        target[b, :] = calib[bx + xc, by + t, :]
        b += 1
    end
    return _tikhonov_solve(S, target, calib_λ)
end

# Least squares `X \ y` with the relative Tikhonov penalty `λ‖X‖²_F / n` (`n` columns), so the same
# `λ` means the same across datasets and normalizations. `λ = 0` is the plain solve.
function _tikhonov_solve(X::AbstractMatrix, y::AbstractVecOrMat, λ::Real)
    λ > 0 || return X \ y
    XhX = X' * X
    μ = real(eltype(XhX))(λ * real(tr(XhX)) / size(X, 2))
    return (XhX + μ * I) \ (X' * y)
end

# Fill the missing lines of one 2D multi-coil frame `raw` (`Nx × Ny × Nc`) into `out`.
# `calib` is the fully sampled calibration block the kernel is fitted on.
function _grappa_frame!(out, raw, calib, method::GRAPPA, acquired, R, progress)
    copyto!(out, raw)
    Nx, Ny, Nc = size(raw)
    if R == 1
        isnothing(progress) || foreach(_ -> progress(), 1:Ny)
        return out
    end
    T = eltype(raw)
    Kx, Ky_src = method.kernel_size[1], max(2, method.kernel_size[2])
    x_taps = (0:(Kx - 1)) .- Kx ÷ 2
    rows = _grappa_source_rows(Ky_src, R)
    W_by_offset = [_grappa_weights(calib, Kx, rows, t, method.calib_λ) for t in 1:(R - 1)]

    patch = zeros(T, Kx, Ky_src, Nc)
    for ky in 1:Ny
        isnothing(progress) || progress()
        acquired[ky] && continue
        # The nearest line below whose whole source neighborhood was acquired. Outside the ACS
        # block that is the lattice line below; lines at the edges, where part of the
        # neighborhood falls off the grid, stay zero.
        t = findfirst(1:(R - 1)) do t
            neighborhood = (ky - t) .+ rows
            all(r -> 1 <= r <= Ny && acquired[r], neighborhood)
        end
        isnothing(t) && continue
        src = (ky - t) .+ rows
        W = W_by_offset[t]
        for kx in 1:Nx
            for (jy, r) in enumerate(src), (ix, xo) in enumerate(x_taps)
                patch[ix, jy, :] = raw[mod1(kx + xo, Nx), r, :]
            end
            out[kx, ky, :] = reshape(patch, 1, :) * W
        end
    end
    return out
end

function _direct_reconstruct(
        acq::CartesianAcquisitionInfo, method::GRAPPA;
        progress = nothing, threaded::Bool = true,
    )
    raw_ksp = _get_full_kspace(acq)
    # Same pattern analysis `check_applicable` validates against, so synthesis and validation can
    # never disagree about R or the calibration region.
    acquired, R, _, _, _ = _grappa_ky_pattern(acq)
    frames = _direct_frames_view(raw_ksp, acq)
    source = _calibration_source(acq, method.calibration, "calibrate the GRAPPA kernel on")
    cal, cal_frame, cal_mask = _kernel_calibration(acq, source, frames)
    rx, ry = _calibration_region(cal_mask, method.calib_size)
    ksp_recon = similar(raw_ksp)
    out = reshape(ksp_recon, size(frames))
    for f in axes(frames, 4)
        calib = view(cal, rx, ry, :, cal_frame[f])
        _grappa_frame!(view(out, :, :, :, f), view(frames, :, :, :, f), calib, method, acquired, R, progress)
    end
    return _kspace_to_image(ksp_recon, method.coil_combination, acq.sensitivity_maps, acq; threaded)
end
