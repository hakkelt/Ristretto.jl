"""
    POCS <: DirectMethod

Projection Onto Convex Sets (Haacke et al. 1991) for partial Fourier image reconstruction.
Alternates between data consistency in acquired k-space and phase consistency in image space.

# Fields
- `maxit`: Maximum number of projection iterations (default `20`).
- `reltol`: Relative change in k-space at which the iteration stops early; `0` runs the full
  `maxit` iterations (default `1e-4`).
- `coil_combination`: how the coil images are combined: `AdjointSensitivity()` (needs sensitivity
  maps), `RootSumSquares()` or `NoCoilCombination()`. The default, `nothing`, resolves against the
  acquisition: `AdjointSensitivity()` with maps, `NoCoilCombination()` without.
"""
struct POCS{C <: Union{Nothing, CoilCombination}} <: DirectMethod
    maxit::Int
    reltol::Float64
    coil_combination::C
    function POCS(;
            maxit::Integer = 20,
            reltol::Real = 1.0e-4,
            coil_combination::Union{Nothing, CoilCombination} = nothing,
        )
        return new{typeof(coil_combination)}(maxit, Float64(reltol), coil_combination)
    end
end

lower(method::POCS{Nothing}, acq::AcquisitionInfo) =
    POCS(; method.maxit, method.reltol, coil_combination = _default_coil_combination(acq))

progress_total(method::POCS, acq_data) = method.maxit

function _direct_reconstruct(
        acq::CartesianAcquisitionInfo, method::POCS;
        progress = nothing, threaded::Bool = true, fft_planning::Symbol = :estimate,
    )
    ksp = _get_full_kspace(acq)
    ℱ = _cartesian_fourier_op(acq, ksp; threaded, fft_planning)
    img_sz = get_image_size(acq)
    spatial_sz = (img_sz[1], img_sz[2])

    band = partial_fourier_band(acq)
    dim = band.dim
    sym_range = band.symmetric_range
    N = band.total_size

    W_sym = zeros(Float32, N)
    W_sym[sym_range] .= 1.0f0
    w_shape = ntuple(i -> i == dim ? N : 1, ndims(ksp))
    ksp_sym = ksp .* _to_storage_of(ksp, reshape(W_sym, w_shape))

    # Initial phase estimate from symmetric ACS
    lowres_coil = _direct_ifft(ℱ, ksp_sym)
    phase_est = angle.(lowres_coil)

    # POCS iteration on multi-coil k-space
    ksp_pocs = copy(ksp)
    mask = to_displayable_mask(acq.subsampling, spatial_sz)
    mask_nd = _to_storage_of(ksp, reshape(mask, size(mask)..., fill(1, ndims(ksp) - 2)...))

    ref_norm = sqrt(sum(abs2, ksp_pocs))
    for _ in 1:(method.maxit)
        img_coil = _direct_ifft(ℱ, ksp_pocs)
        img_constrained = abs.(img_coil) .* cis.(phase_est)
        ksp_updated = _direct_fft(ℱ, img_constrained)
        ksp_next = ifelse.(mask_nd, ksp, ksp_updated)
        isnothing(progress) || progress()
        # `reltol` is relative to the norm of the measured k-space, matching
        # `IterativeReconstruction`'s relative tolerance rather than an absolute residual
        # threshold. `reltol = 0` runs the full `maxit` iterations.
        Δ = sqrt(sum(abs2, ksp_next .- ksp_pocs))
        ksp_pocs = ksp_next
        method.reltol > 0 && Δ <= method.reltol * max(ref_norm, eps(real(eltype(ksp)))) && break
    end

    c = _direct_image_coil_dim(acq)
    final_coil_imgs = _direct_ifft(ℱ, ksp_pocs)
    _release_device_plans!(ℱ, ksp)
    img = _pf_combine_adjoint(final_coil_imgs, method.coil_combination, acq, c)
    return _pf_finish(acq, img, method.coil_combination, c)
end
