"""
    PhaseConstrained(; coil_combination = nothing, maxit = 25, tol = 1e-6)

Phase-constrained partial Fourier reconstruction (Margosian et al. 1986): solve for a real-valued
image, with the phase estimated from the symmetric band around the k-space center, by conjugate
gradients on the normal equations.

# Keywords
- `coil_combination`: with `AdjointSensitivity()` (needs sensitivity maps) one real image is
  solved for from all coils; with `RootSumSquares()` or `NoCoilCombination()` each coil is solved
  for on its own. `nothing` (default) resolves to `AdjointSensitivity()` with sensitivity maps and
  `NoCoilCombination()` without.
- `maxit`: the maximum number of conjugate-gradient iterations.
- `tol`: the relative stopping threshold, non-negative: the iteration stops once the residual of
  the normal equations has fallen to `tol` times its initial norm.
"""
struct PhaseConstrained{C <: Union{Nothing, CoilCombination}} <: DirectMethod
    coil_combination::C
    maxit::Int
    tol::Float64
    function PhaseConstrained(;
            coil_combination::Union{Nothing, CoilCombination} = nothing,
            maxit::Integer = 25,
            tol::Real = 1.0e-6,
        )
        @argcheck tol >= 0 "PhaseConstrained tol must be non-negative"
        return new{typeof(coil_combination)}(coil_combination, Int(maxit), Float64(tol))
    end
end

lower(method::PhaseConstrained{Nothing}, acq::AcquisitionInfo) =
    PhaseConstrained(; method.maxit, method.tol, coil_combination = _default_coil_combination(acq))

progress_total(method::PhaseConstrained, acq_data) = method.maxit

# Phase-constrained partial-Fourier reconstruction (Margosian et al. 1986): estimate the
# low-resolution phase φ from the symmetric centre, then solve the real-valued least-squares
# problem  min_{m ∈ ℝ}  Σ_c ‖ 𝒫 ℱ ( s_c · e^{iφ_c} · m ) − y_c ‖²  by conjugate gradient on the
# normal equations. With `AdjointSensitivity` a single real image is recovered from all coils;
# otherwise each coil is solved independently and the coil images combined afterwards.
function _direct_reconstruct(
        acq::CartesianAcquisitionInfo, method::PhaseConstrained;
        progress = nothing, threaded::Bool = true,
    )
    ksp = _get_full_kspace(acq)
    ℱ = _cartesian_fourier_op(acq, ksp; threaded)
    img_sz = get_image_size(acq)
    spatial_sz = (img_sz[1], img_sz[2])
    R = real(eltype(ksp))

    band = partial_fourier_band(acq)
    N = band.total_size
    W_sym = zeros(R, N)
    W_sym[band.symmetric_range] .= one(R)
    w_shape = ntuple(i -> i == band.dim ? N : 1, ndims(ksp))
    eiϕ = cis.(angle.(_direct_ifft(ℱ, ksp .* _to_storage_of(ksp, reshape(W_sym, w_shape)))))

    mask = to_displayable_mask(acq.subsampling, spatial_sz)
    mask_nd = _to_storage_of(ksp, reshape(mask, size(mask)..., ntuple(_ -> 1, ndims(ksp) - 2)...))

    c_dim = _direct_image_coil_dim(acq)
    has_sens = method.coil_combination isa AdjointSensitivity && c_dim != 0
    s = has_sens ? unname(acq.sensitivity_maps) : nothing

    # `ℱ` is `BACKWARD`-normalized (forward = plain fft, adjoint = fully N-normalized ifft), so
    # `fwd`/`adj` need no extra rescaling to stay a matched forward/adjoint pair with
    # `DirectReconstruction`'s convention.
    fwd = m -> begin
        coilwise = has_sens ? (s .* eiϕ .* m) : (eiϕ .* m)
        mask_nd .* _direct_fft(ℱ, coilwise)
    end
    adj = r -> begin
        img = _direct_ifft(ℱ, mask_nd .* r)
        img = has_sens ? sum(conj.(s) .* conj.(eiϕ) .* img; dims = c_dim) : (conj.(eiϕ) .* img)
        real.(img)
    end

    b = adj(ksp)
    m = zero(b)
    rk = b - adj(fwd(m))
    p = copy(rk)
    rs_old = rs_0 = sum(abs2, rk)
    for _ in 1:(method.maxit)
        Ap = adj(fwd(p))
        pAp = real(sum(conj.(p) .* Ap))
        pAp > 0 || break
        α = rs_old / pAp
        m = m .+ α .* p
        rk = rk .- α .* Ap
        rs_new = sum(abs2, rk)
        isnothing(progress) || progress()
        rs_new <= method.tol^2 * rs_0 && break
        p = rk .+ (rs_new / rs_old) .* p
        rs_old = rs_new
    end
    _release_device_plans!(ℱ, ksp)

    # With `AdjointSensitivity`, `m` still carries a singleton coil axis at `c_dim`.
    return _pf_finish(acq, complex.(m), method.coil_combination, c_dim)
end
