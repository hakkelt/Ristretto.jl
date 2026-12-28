@testitem "Model builder: Eye + L1Image" tags = [:minimizer] setup = [ModelEval] begin
    using Test
    using Ristretto
    using Ristretto: get_encoding_operator
    using Ristretto.AbstractOperators

    @testset "Eye + L1Image" for threaded in (false, true)
        x = rand(8, 8)
        𝒜 = Eye(x)
        y = 𝒜 * x .+ 0.01 .* randn(size(x))
        reg = L1Image(0.2)
        terms, _, _ = build_model(𝒜, y, reg; threaded)

        model_val = eval_term(terms)

        x̂ = 𝒜' * y
        data_fidelity = 0.5 * sum(abs2, (𝒜 * x̂) .- y)
        reg_val = Ristretto.calculate(reg, y; threaded)
        @test isapprox(model_val, data_fidelity + reg_val; rtol = 1.0e-10, atol = 1.0e-12)
    end
end

@testitem "Model builder: Eye + L1Image + L2Image" tags = [:minimizer] setup = [ModelEval] begin
    using Test
    using Ristretto
    using Ristretto: get_encoding_operator
    using Ristretto.AbstractOperators

    @testset "Eye + L1Image + L2Image" for threaded in (false, true)
        x = rand(6, 6)
        𝒜 = Eye(x)
        y = copy(x)
        regs = (L1Image(0.1), L2Image(0.05))
        terms, _, _ = build_model(𝒜, y, regs; threaded)

        model_val = eval_term(terms)

        x̂ = 𝒜' * y
        data_fidelity = 0.5 * sum(abs2, (𝒜 * x̂) .- y)
        reg1 = Ristretto.calculate(regs[1], y; threaded)
        reg2 = Ristretto.calculate(regs[2], y; threaded)
        @test isapprox(model_val, data_fidelity + reg1 + reg2; rtol = 1.0e-10, atol = 1.0e-12)
    end
end

@testitem "Model builder: Linear op + L2Image" tags = [:minimizer] setup = [ModelEval] begin
    using Test
    using Ristretto
    using Ristretto: get_encoding_operator
    using Ristretto.AbstractOperators
    using Ristretto.StructuredOptimization

    @testset "Linear op + L2Image" for threaded in (false, true)
        x = rand(8, 8)
        y = rand(8, 8)
        𝒜 = Eye(x)
        reg = L2Image(0.3)
        terms, _, _ = build_model(𝒜, y, reg; threaded)

        model_val = eval_term(terms)

        x̂ = 𝒜' * y
        data_fidelity = 0.5 * sum(abs2, (𝒜 * x̂) .- y)
        reg_val = Ristretto.calculate(reg, y; threaded)
        @test isapprox(model_val, data_fidelity + reg_val; rtol = 1.0e-10, atol = 1.0e-12)

        vars = StructuredOptimization.extract_variables(terms)
        xvar = vars[1]
        x0 = copy(~xvar)
        δ = 0.01 .* randn(size(x0))
        ~xvar .= x0 .+ δ
        model_val2 = eval_term(terms)

        data = 0.5 * sum(abs2, (𝒜 * (x0 .+ δ)) .- y)
        reg2 = Ristretto.calculate(reg, x0 .+ δ; threaded)
        @test isapprox(model_val2, data + reg2; rtol = 1.0e-8, atol = 1.0e-10)
    end
end

@testitem "Model builder: NamedDims y and A" tags = [:minimizer] setup = [ModelEval] begin
    using Test
    using Ristretto
    using Ristretto: get_encoding_operator
    using NamedDims
    using Ristretto.AbstractOperators

    @testset "NamedDims y and A" for threaded in (false, true)
        x = rand(8, 8)
        𝒜 = Ristretto.NamedDimsOp{(:x, :y), (:x, :y)}(Eye(x))
        y = NamedDimsArray(copy(x), (:x, :y))
        reg = L1Image(0.15)
        terms, _, _ = build_model(𝒜, y, reg; threaded)

        model_val = eval_term(terms)

        x̂ = 𝒜' * y
        data_fidelity = 0.5 * sum(abs2, (𝒜 * x̂) .- y)
        reg_val = Ristretto.calculate(reg, y; threaded)
        @test isapprox(model_val, data_fidelity + reg_val; rtol = 1.0e-10, atol = 1.0e-12)
    end
end

@testitem "Model builder: overload parity" tags = [:minimizer] setup = [ModelEval] begin
    using Test
    using Ristretto
    using Ristretto: get_encoding_operator
    using Ristretto.AbstractOperators

    @testset "overload parity" for threaded in (false, true)
        x = rand(5, 5)
        𝒜 = Eye(x)
        y = copy(x)
        reg = L2Image(0.2)
        t1, x1, aux1 = build_model(𝒜, y, reg; threaded)
        t2, x2, aux2 = build_model(𝒜, y, (reg,); threaded)
        @test x1 isa Ristretto.StructuredOptimization.Variable
        @test ~x1 == ~x2 == 𝒜' * y
        @test aux1 == aux2 == ()
        @test isapprox(eval_term(t1), eval_term(t2); atol = 1.0e-12)
    end
end

@testitem "DouglasRachford default parameter patching" tags = [:minimizer, :admm] begin
    using Test
    using Ristretto
    using Ristretto: get_encoding_operator

    alg = DouglasRachford(maxit = 100)
    patched = Ristretto.patch_algorithm_with_default_values(alg, 2.0)
    @test patched.kwargs[:gamma] == 0.5

    patched_no_lf = Ristretto.patch_algorithm_with_default_values(alg, nothing)
    @test patched_no_lf.kwargs[:gamma] == 1.0

    explicit = DouglasRachford(gamma = 0.1)
    patched_explicit = Ristretto.patch_algorithm_with_default_values(explicit, 5.0)
    @test patched_explicit.kwargs[:gamma] == 0.1
end

@testitem "HardConsistency projection fast path vs inner-CG" tags = [:minimizer, :admm] begin
    using Ristretto: CartesianAcquisitionInfo
    using Test
    using Ristretto
    using Ristretto: get_encoding_operator
    using LinearAlgebra
    using ProximalCore
    using Ristretto.ProximalOperators

    nx, ny = 16, 16
    x = rand(ComplexF32, nx, ny)
    mask = rand(Bool, nx, ny)
    mask[1, 1] = true
    acq = CartesianAcquisitionInfo(is3D = false, image_size = (nx, ny), subsampling = mask)
    acq_data = simulate_acquisition(x, acq; inverse_crime_check = false, keep_sensitivity_maps = true)
    𝒜 = unname(get_encoding_operator(acq_data))
    y = acq_data.kspace_data

    @test Ristretto.is_AAc_diagonal(𝒜)

    # Fast diagonal projection: `hard_consistency_prox` hands `diag_AAc(𝒜)` to `IndAffineCG`, which
    # then divides instead of iterating.
    x_test = rand(ComplexF32, nx, ny)
    f_fast = Ristretto.hard_consistency_prox(𝒜, y, 50, 1.0e-6)
    @test f_fast.AAc_diag !== nothing
    proj_fast = similar(x_test)
    ProximalCore.prox!(proj_fast, f_fast, x_test, 1.0)

    # Inner-CG projection
    v_cg = ProximalOperators._cg_solve_AAc(𝒜, 𝒜 * x_test - y; maxit = 100, tol = 1.0e-6)
    proj_cg = x_test .- 𝒜' * v_cg

    @test isapprox(proj_fast, proj_cg; rtol = 1.0e-4, atol = 1.0e-5)
    @test isapprox(𝒜 * proj_fast, y; rtol = 1.0e-4, atol = 1.0e-5)
end

@testitem "Reconstruction with HardConsistency + DouglasRachford" tags = [:minimizer, :reconstruction, :admm] begin
    using Ristretto: CartesianAcquisitionInfo
    using Test
    using Ristretto
    using Ristretto: get_encoding_operator
    using LinearAlgebra

    nx, ny = 16, 16
    x_true = zeros(ComplexF32, nx, ny)
    x_true[4:8, 4:8] .= 1.0f0 + 0.5f0im
    acq = CartesianAcquisitionInfo(is3D = false, image_size = (nx, ny))
    acq_data = simulate_acquisition(x_true, acq; inverse_crime_check = false, keep_sensitivity_maps = true)

    method = IterativeReconstruction(
        L1Image(1.0e-6);
        algorithm = DouglasRachford(maxit = 50, tol = 1.0e-5),
        fidelity = HardConsistency(),
    )
    rec = reconstruct(acq_data, method; verbosity = Silent())
    @test isapprox(rec, x_true; rtol = 1.0e-4, atol = 1.0e-4)
end

@testitem "Unregularized Iterative Least-Squares with CGNR" tags = [:minimizer, :reconstruction] begin
    using Ristretto: CartesianAcquisitionInfo
    using Test
    using Ristretto
    using Ristretto: get_encoding_operator
    using LinearAlgebra

    nx, ny = 16, 16
    x_true = rand(ComplexF32, nx, ny)
    acq = CartesianAcquisitionInfo(is3D = false, image_size = (nx, ny))
    acq_data = simulate_acquisition(x_true, acq; inverse_crime_check = false, keep_sensitivity_maps = true)

    method = IterativeReconstruction(;
        algorithm = CGNR(maxit = 20, tol = 1.0e-6),
        fidelity = L2Loss(),
    )
    rec = reconstruct(acq_data, method; verbosity = Silent())
    @test isapprox(rec, x_true; rtol = 1.0e-4, atol = 1.0e-4)
end

@testmodule SubsampledCartesianCase begin
    using Random
    using Ristretto
    using Ristretto: CartesianAcquisitionInfo

    export subsampled_cartesian_data

    # A block phantom through four coils, half its k-space sampled at random around a fully sampled
    # band of central lines; `seed` fixes the mask.
    function subsampled_cartesian_data(seed)
        Random.seed!(seed)
        nx, ny = 24, 24
        img = zeros(ComplexF32, nx, ny)
        img[6:18, 8:16] .= 1
        img[10:13, 10:13] .= 2
        smaps = coil_sensitivities((nx, ny), 4)
        mask = rand(nx, ny) .< 0.5
        mask[:, (ny ÷ 2 - 2):(ny ÷ 2 + 3)] .= true
        acq = CartesianAcquisitionInfo(; is3D = false, image_size = (nx, ny), subsampling = mask, sensitivity_maps = smaps)
        return simulate_acquisition(img, acq; inverse_crime_check = false, keep_sensitivity_maps = true)
    end
end

@testitem "ChambollePock (PDHG) and VuCondat reach the ADMM solution of total variation" tags = [:minimizer, :reconstruction, :total_variation, :admm, :chambolle_pock] setup = [SubsampledCartesianCase] begin
    using Test
    using Ristretto
    using LinearAlgebra

    @test PDHG === ChambollePock
    data = subsampled_cartesian_data(3)

    reg = TotalVariation(1.0e-2; dims = 2)
    admm = IterativeReconstruction(reg; algorithm = ADMM(rho = 0.05, maxit = 1000, tol = 0.0, cg_tol = 0.0, cg_maxit = 10))
    pdhg = IterativeReconstruction(reg; algorithm = PDHG(maxit = 5000, tol = 0.0))
    x_admm = reconstruct(data, admm; verbosity = Silent())
    x_pdhg = reconstruct(data, pdhg; verbosity = Silent())
    @test norm(x_pdhg - x_admm) / norm(x_admm) < 1.0e-2
    vc = IterativeReconstruction(reg; algorithm = VuCondat(maxit = 5000, tol = 0.0))
    x_vc = reconstruct(data, vc; verbosity = Silent())
    @test norm(x_vc - x_admm) / norm(x_admm) < 1.0e-2
end

@testitem "ChambollePock (PDHG) and VuCondat reach the ADMM solution of total variation: device runs" tags = [:minimizer, :reconstruction, :gpu, :total_variation, :admm, :chambolle_pock] setup = [SubsampledCartesianCase, GpuEnvSetup, GpuHelpers] begin
    using Test
    using Ristretto

    data = subsampled_cartesian_data(3)
    reg = TotalVariation(1.0e-2; dims = 2)
    short = IterativeReconstruction(reg; algorithm = PDHG(maxit = 50, tol = 0.0))
    test_on_devices(a -> reconstruct(a, short; verbosity = Silent()), data; rtol = 1.0e-3)
end

@testmodule RadialPDHGCase begin
    using Ristretto
    using Ristretto: NonCartesianAcquisitionInfo

    export radial_pdhg_phantom, radial_pdhg_data

    # A block phantom, its coil maps and the total-variation term the radial primal-dual tests solve.
    function radial_pdhg_phantom()
        nx, ny = 32, 32
        img = zeros(ComplexF32, nx, ny)
        img[10:22, 8:20] .= 1
        img[14:17, 12:15] .= 2
        smaps = coil_sensitivities((nx, ny), 4)
        reg = AnisotropicTotalVariation(1.0e-3; dims = 2)
        return (; nx, ny, img, smaps, reg)
    end

    # The phantom sampled along 24 golden-angle spokes of 64 samples.
    function radial_pdhg_data((; nx, ny, img, smaps))
        traj = radial_trajectory(64, 24; ordering = GoldenAngle())
        acq = NonCartesianAcquisitionInfo(nothing; trajectory = traj, image_size = (nx, ny), sensitivity_maps = smaps)
        return simulate_acquisition(img, acq; inverse_crime_check = false, keep_sensitivity_maps = true)
    end
end

@testitem "Preconditioned ChambollePock on radial data reaches the VuCondat solution" tags = [:minimizer, :reconstruction, :nfft, :chambolle_pock] setup = [RadialPDHGCase] begin
    using Test
    using Ristretto
    using Ristretto: AcquisitionInfo
    using NamedDims: unname
    using LinearAlgebra

    (; reg) = phantom = radial_pdhg_phantom()
    # Noise-free data: λ is set against the image intensity, not a noise level.
    data = radial_pdhg_data(phantom)

    # 1500 iterations are within 4e-4 of the solution 6000 reach, far inside the 1e-2 tested below.
    ref = IterativeReconstruction(reg; algorithm = VuCondat(maxit = 1500, tol = 0.0))
    x_ref = reconstruct(data, ref; scaling = QuantileScaling(), verbosity = Silent())
    # The density-compensated, block-preconditioned steps reconstruct derives...
    err(x) = norm(x - x_ref) / norm(x_ref)
    cp = IterativeReconstruction(reg; algorithm = ChambollePock(maxit = 300, tol = 0.0))
    @test err(reconstruct(data, cp; scaling = QuantileScaling(), verbosity = Silent())) < 1.0e-2
    # A density compensation that is zero at the k-space center, as a ramp is: the zero weights are
    # raised to the smallest positive one, so the center samples stay in the data term.
    dcf0 = copy(unname(density_compensation(data).dcf))
    dcf0[size(dcf0, 1) ÷ 2 + 1, :] .= 0
    data0 = AcquisitionInfo(data; dcf = dcf0)
    @test all(>(0), Ristretto._density_weights(data0))
    # The slices of a split solve share a trajectory and so one estimate of its weights.
    weights_of = Ristretto._density_weights_per_trajectory()
    @test weights_of(data) === weights_of(AcquisitionInfo(data; kspace_data = copy(data.kspace_data)))
    @test weights_of(data) ≈ Ristretto._density_weights(data)
    @test err(reconstruct(data0, cp; scaling = QuantileScaling(), verbosity = Silent())) < 1.0e-2
    # ...against one scalar step, which a given `ratio` leaves in place: further from the
    # solution after the same number of iterations.
    short(alg) = err(reconstruct(data, IterativeReconstruction(reg; algorithm = alg); scaling = QuantileScaling(), verbosity = Silent()))
    @test short(ChambollePock(maxit = 60, tol = 0.0)) < short(ChambollePock(maxit = 60, tol = 0.0, ratio = 1))
end

@testitem "Preconditioned ChambollePock on radial data reaches the VuCondat solution: one trajectory per frame" tags = [:minimizer, :reconstruction, :nfft, :per_frame, :chambolle_pock] setup = [RadialPDHGCase] begin
    using Test
    using Ristretto
    using Ristretto: NonCartesianAcquisitionInfo
    using NamedDims: unname
    using LinearAlgebra

    (; nx, ny, img, smaps, reg) = radial_pdhg_phantom()
    # Noise-free data: λ is set against the image intensity, not a noise level.
    ref = IterativeReconstruction(reg; algorithm = VuCondat(maxit = 1500, tol = 0.0))
    cp = IterativeReconstruction(reg; algorithm = ChambollePock(maxit = 300, tol = 0.0))

    # One trajectory per frame: the per-sample weights of each frame broadcast over its coils.
    nt = 3
    traj_t = reshape(unname(radial_trajectory(64, 24nt; ordering = GoldenAngle())), 2, 64, 24, nt)
    acq_t = NonCartesianAcquisitionInfo(
        zeros(ComplexF32, 64, 24, 4, nt); trajectory = Float32.(traj_t), image_size = (nx, ny), sensitivity_maps = smaps,
    )
    data_t = simulate_acquisition(stack(fill(img, nt)), acq_t; inverse_crime_check = false, keep_sensitivity_maps = true)
    x_ref_t = reconstruct(data_t, ref; scaling = QuantileScaling(), verbosity = Silent(), disable_task_splitting = true)
    x_cp_t = reconstruct(data_t, cp; scaling = QuantileScaling(), verbosity = Silent(), disable_task_splitting = true)
    @test norm(x_cp_t - x_ref_t) / norm(x_ref_t) < 1.0e-2
end

@testitem "Preconditioned ChambollePock on radial data reaches the VuCondat solution: device runs" tags = [:minimizer, :reconstruction, :nfft, :gpu, :chambolle_pock] setup = [RadialPDHGCase, GpuEnvSetup, GpuHelpers] begin
    using Test
    using Ristretto

    (; reg) = phantom = radial_pdhg_phantom()
    data = radial_pdhg_data(phantom)
    cp_short = IterativeReconstruction(reg; algorithm = ChambollePock(maxit = 60, tol = 0.0))
    test_on_devices(a -> reconstruct(a, cp_short; verbosity = Silent()), data; rtol = 1.0e-3)
end

@testitem "NCG and LBFGS reach the POGM solution of a smooth problem" tags = [:minimizer, :reconstruction] setup = [SubsampledCartesianCase] begin
    using Test
    using Ristretto
    using LinearAlgebra

    data = subsampled_cartesian_data(5)

    # Huber with a small threshold: a smooth problem, but not a quadratic one.
    reg = EdgePreservingRoughness(1.0e-2; δ = 0.01, dims = 2)
    pogm = IterativeReconstruction(reg; algorithm = POGM(maxit = 3000, tol = 0.0))
    x_ref = reconstruct(data, pogm; verbosity = Silent())
    for alg in (NCG(maxit = 300, tol = 0.0), LBFGS(maxit = 300, tol = 0.0))
        m = IterativeReconstruction(reg; algorithm = alg)
        @test norm(reconstruct(data, m; verbosity = Silent()) - x_ref) / norm(x_ref) < 1.0e-3
    end
end

@testitem "NCG and LBFGS reach the POGM solution of a smooth problem: default algorithm selection" tags = [:minimizer, :reconstruction] setup = [SubsampledCartesianCase] begin
    using Test
    using Ristretto

    data = subsampled_cartesian_data(5)
    reg = EdgePreservingRoughness(1.0e-2; δ = 0.01, dims = 2)

    # The default tuple sends a smooth, non-quadratic problem to LBFGS (whose callback payload
    # carries `gradient_norm`), and a non-smooth one past it.
    selected(reg) = (trace = IterationTrace(x -> 0.0); reconstruct(data, IterativeReconstruction(reg; maxit = 2, on_iteration = trace); verbosity = Silent()); keys(trace.metrics[1]))
    @test :gradient_norm in selected(reg)
    @test :gradient_norm ∉ selected(TotalVariation(1.0e-2; dims = 2))
end

@testitem "CGNR on radial data beats the plain adjoint" tags = [:reconstruction, :nfft, :quality] begin
    using Test
    using Ristretto
    using Ristretto: get_encoding_operator, NonCartesianAcquisitionInfo
    using LinearAlgebra

    nx, ny = 32, 32
    img = zeros(ComplexF32, nx, ny)
    img[10:22, 10:22] .= 1
    traj = radial_trajectory(64, 64; ordering = GoldenAngle())
    smaps = coil_sensitivities((nx, ny), 4)
    acq = NonCartesianAcquisitionInfo(nothing; trajectory = traj, image_size = (nx, ny), sensitivity_maps = smaps)
    data = simulate_acquisition(img, acq; inverse_crime_check = false, keep_sensitivity_maps = true)

    𝒜 = get_encoding_operator(data)
    nrmse(rec) = norm(rec .- img) / norm(img)
    nrmse_adjoint = nrmse(𝒜' * data.kspace_data)

    # The bare adjoint `𝒜'y` is an un-normalized-NFFT-scale warm start (off by orders of
    # magnitude), which a finite-`maxit` CG-SENSE solve does not correct on its own, so it would
    # score *worse* than the plain adjoint. The warm start must be the scale-correct `𝒜'y/‖𝒜‖²`
    # (`_direct_reconstruct`).
    method = IterativeReconstruction(; algorithm = CGNR(maxit = 20, tol = 1.0e-6), fidelity = L2Loss())
    rec = reconstruct(data, method; verbosity = Silent())
    @test nrmse(rec) < nrmse_adjoint
end

@testitem "POGM matches FISTA on a single L1 regularizer" tags = [:minimizer, :reconstruction] begin
    using Ristretto: CartesianAcquisitionInfo
    using Test
    using Ristretto

    nx, ny = 32, 32
    x_true = zeros(ComplexF32, nx, ny)
    x_true[10:22, 10:22] .= 1
    acq = CartesianAcquisitionInfo(is3D = false, image_size = (nx, ny))
    acq_data = simulate_acquisition(x_true, acq; inverse_crime_check = false, keep_sensitivity_maps = true)

    reg = L1Image(1.0e-3)
    fista_rec = reconstruct(
        acq_data, IterativeReconstruction(reg; algorithm = FISTA(maxit = 100));
        verbosity = Silent(),
    )
    pogm_rec = reconstruct(
        acq_data, IterativeReconstruction(reg; algorithm = POGM(maxit = 100));
        verbosity = Silent(),
    )
    @test isapprox(pogm_rec, fista_rec; rtol = 1.0e-2, atol = 1.0e-3)
end

@testitem "POGM survives an under-estimated Lf" tags = [:minimizer, :reconstruction, :opnorm] begin
    using Ristretto: CartesianAcquisitionInfo, get_encoding_operator
    using Test
    using Ristretto
    using Ristretto.AbstractOperators: estimate_opnorm
    using LinearAlgebra: norm

    # POGM's worst-case rate is tight, so a stepsize above `1/Lf` makes it diverge rather than
    # converge slowly — and `estimate_opnorm`'s power iteration, which is where Ristretto's `Lf` comes
    # from, converges from *below*. The adaptive restart of Kim & Fessler (2018) is what keeps
    # that safe; this pins it, by handing POGM an `Lf` deliberately 15% too small. The secant
    # safeguard, which an `Lf` given on the algorithm leaves on, would shorten the step as well, so
    # it is off here to isolate the restart.
    nx, ny = 32, 32
    x_true = zeros(ComplexF32, nx, ny)
    x_true[10:22, 10:22] .= 1
    acq = CartesianAcquisitionInfo(is3D = false, image_size = (nx, ny))
    acq_data = simulate_acquisition(x_true, acq; inverse_crime_check = false, keep_sensitivity_maps = true)

    reg = L1Image(1.0e-3)
    L = estimate_opnorm(get_encoding_operator(acq_data))
    too_small = Float32(0.85 * L^2)

    reference = reconstruct(
        acq_data, IterativeReconstruction(reg; algorithm = FISTA(maxit = 300), reltol = 0.0);
        verbosity = Silent(),
    )
    with_restart = reconstruct(
        acq_data,
        IterativeReconstruction(reg; algorithm = POGM(Lf = too_small, lipschitz_safeguard = false, maxit = 300), reltol = 0.0);
        verbosity = Silent(),
    )
    without_restart = reconstruct(
        acq_data,
        IterativeReconstruction(
            reg; algorithm = POGM(Lf = too_small, lipschitz_safeguard = false, adaptive_restart = false, maxit = 300),
            reltol = 0.0,
        );
        verbosity = Silent(),
    )

    @test all(isfinite, with_restart)
    @test isapprox(with_restart, reference; rtol = 5.0e-2, atol = 1.0e-2)
    # Without the restart the same run leaves the neighborhood of the solution entirely, or
    # diverges (a NaN distance).
    @test !(norm(without_restart .- reference) <= 10 * norm(with_restart .- reference))
end

@testitem "NoFidelity and error handling" tags = [:minimizer] begin
    using Ristretto: CartesianAcquisitionInfo
    using Test
    using Ristretto
    using Ristretto: get_encoding_operator

    nx, ny = 8, 8
    x = rand(ComplexF32, nx, ny)
    acq = CartesianAcquisitionInfo(is3D = false, image_size = (nx, ny))
    acq_data = simulate_acquisition(x, acq; inverse_crime_check = false, keep_sensitivity_maps = true)
    𝒜 = get_encoding_operator(acq_data)
    y = acq_data.kspace_data

    # NoFidelity with empty regularizations throws ArgumentError
    @test_throws ArgumentError build_model(𝒜, y, (); fidelity = NoFidelity())
end

@testitem "Diagnostic ArgumentError on single-solver parse failure" tags = [:minimizer, :reconstruction] begin
    using Ristretto: CartesianAcquisitionInfo
    using Test
    using Ristretto
    using Ristretto: get_encoding_operator

    nx, ny = 16, 16
    x = rand(ComplexF32, nx, ny)
    acq = CartesianAcquisitionInfo(is3D = false, image_size = (nx, ny))
    acq_data = simulate_acquisition(x, acq; inverse_crime_check = false, keep_sensitivity_maps = true)

    # Incompatible single solver (DouglasRachford with L2Loss and 2 L1 terms) throws informative ArgumentError
    method = IterativeReconstruction(L1Image(0.1), L1Image(0.2); algorithm = DouglasRachford(), fidelity = L2Loss())
    err = try
        reconstruct(acq_data, method; verbosity = Silent())
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("Cannot parse problem for algorithm", err.msg)
    @test occursin("DouglasRachford", err.msg)
    @test occursin("L2Loss", err.msg)
end

@testitem "Preconditioned CGNR: λ is honored and convergence accelerates" tags = [:minimizer, :reconstruction] begin
    using Ristretto: CartesianAcquisitionInfo
    using Test
    using Ristretto
    using Ristretto: get_encoding_operator
    using Ristretto.AbstractOperators: DiagOp
    using LinearAlgebra
    using Random

    PA = Ristretto.ProximalAlgorithms

    @testset "the preconditioned iterations solve the regularized system" begin
        # `PCGIteration`/`PCGNRIteration` must carry the λ term in both the initial residual and
        # the `Ap` update; without it a `CGNR(; P, λ)` solve silently returns the *unregularized*
        # minimizer -- a wrong answer, not an error.
        Random.seed!(1)
        n, m = 20, 30
        A = randn(m, n)
        b = randn(m)
        λ = 0.5
        x_reg = (A'A + λ * I) \ (A'b)
        x_unreg = (A'A) \ (A'b)
        @test norm(x_reg - x_unreg) > 1.0e-2  # the two references are far apart, so the test can tell

        P = Diagonal(diag(A'A) .+ λ)
        function run_iter(iter)
            state = nothing
            for s in Iterators.take(iter, 200)
                state = s
            end
            return state.x
        end

        x_pcgnr = run_iter(PA.PCGNRIteration(; x0 = zeros(n), A = A, b = b, P = P, λ = λ))
        @test isapprox(x_pcgnr, x_reg; atol = 1.0e-10)

        x_pcg = run_iter(PA.PCGIteration(; x0 = zeros(n), A = A'A, b = A'b, P = P, λ = λ))
        @test isapprox(x_pcg, x_reg; atol = 1.0e-10)
    end

    @testset "CGNR(; P) through reconstruct" begin
        nx, ny = 32, 32
        Random.seed!(5)
        x_true = ComplexF32.(rand(Float32, nx, ny))
        smaps = unname(coil_sensitivities((nx, ny), 4))
        # A smooth intensity ramp makes the coil coverage Σ|S_c|² span two orders of magnitude,
        # which is exactly what a diagonal image-domain preconditioner is for.
        smaps = ComplexF32.(smaps .* reshape(range(0.05f0, 1.0f0, length = nx), nx, 1, 1))
        sub = create_sampling_pattern(VariableDensitySampling(GaussianDistribution(), 2.0), (nx, ny))
        acq = CartesianAcquisitionInfo(
            is3D = false, image_size = (nx, ny), sensitivity_maps = smaps, subsampling = sub
        )
        data = simulate_acquisition(x_true, acq; inverse_crime_check = false, keep_sensitivity_maps = true)

        λ = 1.0f-3
        coverage = real(sum(abs2, smaps; dims = 3)[:, :, 1])
        # An `AbstractOperator` supports `mul!` but not `ldiv!`, so the *inverse* preconditioner is
        # what is passed, with `P_is_inverse = true`.
        Pinv = DiagOp(ComplexF32.(1 ./ (coverage .+ λ)))

        nrmse(r) = norm(r .- x_true) / norm(x_true)
        solve_at(k; kwargs...) = nrmse(
            reconstruct(
                data,
                IterativeReconstruction(
                    L2Image(λ); algorithm = CGNR(; tol = 1.0e-14, kwargs...), maxit = k, reltol = nothing,
                    fidelity = L2Loss(),
                );
                verbosity = Silent(),
            )
        )

        plain_32 = solve_at(32)
        pc_10 = solve_at(10; P = Pinv, P_is_inverse = true)
        # Same error in under a third of the iterations: the point of the preconditioner is
        # convergence speed, not a different answer.
        @test pc_10 <= plain_32
        @test solve_at(8; P = Pinv, P_is_inverse = true) < solve_at(8)
    end

    @testset "a preconditioned solver is still recognized as Krylov" begin
        @test Ristretto._is_krylov_solver(CGNR(P = Diagonal(ones(4)), P_is_inverse = true))
        @test Ristretto._is_krylov_solver(CG(P = Diagonal(ones(4)), P_is_inverse = true))
        @test Ristretto._is_krylov_solver(CGNR())
        @test !Ristretto._is_krylov_solver(FISTA())
    end
end

@testmodule OpnormCase begin
    using Random
    using Ristretto
    using Ristretto: get_encoding_operator
    using NamedDims: NamedDimsArray

    export opnorm_maps_and_kspace, cartesian_encoding, noncartesian_encoding

    const nx, ny, nc = 32, 32, 4

    # Random coil maps and Cartesian k-space, in that order from one seed.
    function opnorm_maps_and_kspace()
        Random.seed!(19)
        maps = NamedDimsArray{(:x, :y, :coil)}(randn(ComplexF32, nx, ny, nc))
        ksp = NamedDimsArray{(:kx, :ky, :coil)}(randn(ComplexF32, nx, ny, nc))
        return maps, ksp
    end

    cartesian_encoding(T, maps, ksp) = get_encoding_operator(
        AcquisitionInfo(Complex{T}.(ksp); sensitivity_maps = Complex{T}.(maps), image_size = (nx, ny)); threaded = false
    )

    function noncartesian_encoding(T, maps, traj, dcf)
        acq = AcquisitionInfo(; trajectory = T.(traj), image_size = (nx, ny), sensitivity_maps = Complex{T}.(maps))
        data = simulate_acquisition(zeros(Complex{T}, nx, ny), acq; inverse_crime_check = false, keep_sensitivity_maps = true)
        dcf && (data = density_compensation(data))
        return get_encoding_operator(data; threaded = false)
    end
end

@testitem "The operator-norm estimate is at or above the norm" tags = [:minimizer, :reconstruction, :opnorm] setup = [OpnormCase] begin
    using LinearAlgebra
    using Ristretto: OPNORM_REL_MARGIN
    import Ristretto.AbstractOperators as AbstractOperators

    # Whatever the margin, the value is at or above `‖𝒜‖` — that is what a fixed step `1/Lf` needs.
    maps, ksp = opnorm_maps_and_kspace()
    E = cartesian_encoding(Float32, maps, ksp)
    # The norm itself from the same operator in double precision: a single-precision iteration
    # run this long carries rounding of its own, which may put it an ulp above the norm.
    E64 = cartesian_encoding(Float64, maps, ksp)
    truth = AbstractOperators.powerit(E64; maxit = 500, rel_margin = 1.0e-12)
    for margin in (1.0e-3, 0.01, OPNORM_REL_MARGIN, 0.1)
        @test AbstractOperators.estimate_opnorm(E; rel_margin = margin) >= truth
    end
    # A name for the axes is an isometry, so the bound sees through it rather than giving up.
    @test isfinite(AbstractOperators.opnorm_bound(E))
end

@testitem "The operator-norm estimate is at or above the norm: non-Cartesian" tags = [:minimizer, :reconstruction, :opnorm] setup = [OpnormCase] begin
    using LinearAlgebra
    using Ristretto: OPNORM_REL_MARGIN, _encoding_opnorm, LF_REL_MARGIN
    import Ristretto.AbstractOperators as AbstractOperators

    # No closed-form bound, and the Lanczos residual estimate is at or above the norm (the top
    # eigenvalue of `𝒜ᴴ𝒜` stands clear of the rest), within the margin, and below the
    # probabilistic bound, which is scaled up by the full margin. With and without density
    # compensation, on radial and spiral.
    maps, _ = opnorm_maps_and_kspace()
    for traj in (radial_trajectory(64, 40), spiral_trajectory(600, 6; nturns = 4)), dcf in (false, true)
        E = noncartesian_encoding(Float32, maps, traj, dcf)
        @test !isfinite(AbstractOperators.opnorm_bound(E))
        truth = AbstractOperators.powerit(noncartesian_encoding(Float64, maps, traj, dcf); maxit = 2000, rel_margin = 1.0e-12)
        v = _encoding_opnorm(E)
        @test truth * (1 - 1.0e-5) <= v <= truth * (1 + OPNORM_REL_MARGIN)
        @test v < AbstractOperators.estimate_opnorm(E; rel_margin = OPNORM_REL_MARGIN)
        # The tighter margin FISTA and POGM ask for.
        @test truth * (1 - 1.0e-5) <= _encoding_opnorm(E; residual_margin = LF_REL_MARGIN) <= truth * (1 + LF_REL_MARGIN)
    end
end

@testitem "The operator-norm estimate is at or above the norm: certified norms" tags = [:minimizer, :reconstruction, :opnorm] setup = [OpnormCase] begin
    using Ristretto: _certified_opnorm, _without_lipschitz_safeguard
    using Ristretto.AbstractOperators: has_fast_opnorm

    # FISTA's and POGM's secant safeguard is turned off only for a closed-form bound, which cannot
    # come out low; the residual estimate and the converged `opnorm` of `exact_opnorm`, which
    # approaches the norm from below, keep it. A setting the caller gave is kept either way.
    maps, ksp = opnorm_maps_and_kspace()
    E64 = cartesian_encoding(Float64, maps, ksp)
    method = IterativeReconstruction(; regularization = L1Wavelet(0.01; dims = 2))
    E_radial = noncartesian_encoding(Float32, maps, radial_trajectory(64, 40), false)
    @test _certified_opnorm(E64, method)
    @test !_certified_opnorm(E_radial, method)
    exact = IterativeReconstruction(; regularization = L1Wavelet(0.01; dims = 2), exact_opnorm = true)
    @test !_certified_opnorm(E_radial, exact)
    @test _certified_opnorm(E64, exact) == has_fast_opnorm(E64)
    for alg in (FISTA(), POGM())
        @test _without_lipschitz_safeguard(alg).kwargs[:lipschitz_safeguard] == false
    end
    @test _without_lipschitz_safeguard(FISTA(lipschitz_safeguard = true)).kwargs[:lipschitz_safeguard] == true
    @test :lipschitz_safeguard ∉ keys(_without_lipschitz_safeguard(ADMM()).kwargs)
end

@testitem "ADMM's penalty is relative to the curvature of the data term" tags = [:minimizer, :admm, :opnorm] begin
    using Ristretto: _set_admm_penalty
    import Ristretto.ProximalAlgorithms as PA

    method = IterativeReconstruction(; regularization = TotalVariation(0.01; dims = 2))
    config = ReconstructionConfig()
    scaled(alg; m = method) = _set_admm_penalty(alg, nothing, nothing, 2.0, m, config; eltype_real = Float32)

    # `L = 2`, so every given penalty is multiplied by `L² = 4`, which ADMM applies as `rho_scale`.
    for alg in (ADMM(; rho = 0.05f0), ADMM(; rho = (0.05f0, 1.0f0)), ADMM(; penalty_sequence = PA.FixedPenalty([0.1f0])))
        @test scaled(alg).kwargs[:rho_scale] ≈ 4.0f0
    end
    kw = scaled(ADMM(; rho = 0.05f0)).kwargs
    g = Ristretto.ProximalOperators.NormL1(0.1f0)
    iter = PA.ADMMIteration(; x0 = zeros(Float32, 3), A = randn(Float32, 4, 3), b = randn(Float32, 4), g, rho = kw[:rho], rho_scale = kw[:rho_scale])
    @test iter.penalty_sequence.rho ≈ [0.2f0]
    @test scaled(FISTA(; maxit = 3)).kwargs == FISTA(; maxit = 3).kwargs
end

@testitem "ADMM's default penalty does not replace a given one" tags = [:minimizer, :admm] begin
    using Ristretto: _set_admm_penalty
    import Ristretto.ProximalAlgorithms as PA

    config = ReconstructionConfig()
    g = Ristretto.ProximalOperators.NormL1(0.1f0)
    # The penalty sequence ADMM starts with, for `‖𝒜‖² = 4`.
    function sequence(alg, regs...; blocks = 1, fidelity = L2Loss())
        method = IterativeReconstruction(regs...; fidelity)
        kw = _set_admm_penalty(alg, nothing, nothing, 2.0, method, config; eltype_real = Float32).kwargs
        penalty = (; (k => kw[k] for k in (:rho, :rho_scale, :penalty_sequence) if haskey(kw, k))...)
        gs = ntuple(_ -> g, blocks)
        return PA.ADMMIteration(; x0 = zeros(Float32, 3), A = ones(Float32, 4, 3), b = ones(Float32, 4), g = gs, penalty...).penalty_sequence
    end
    tv = TotalVariation(0.01; dims = 2)
    slr = StructuredLowRank(0.01; window = (3, 3))

    # Nothing given: the adaptive rule, from the start its terms call for.
    @test sequence(ADMM(), tv) isa PA.SpectralRadiusApproximationPenalty
    @test sequence(ADMM(), tv).rho ≈ [0.12f0]
    @test sequence(ADMM(), tv, L1Image(0.1); blocks = 2).rho ≈ [0.12f0, 0.12f0]
    @test sequence(ADMM(), slr).rho ≈ [0.04f0]
    @test sequence(ADMM(), Component(:a, tv), Component(:b, slr); blocks = 2).rho ≈ [0.04f0, 0.04f0]
    @test sequence(ADMM(; rho = nothing, penalty_sequence = nothing), tv).rho ≈ [0.12f0]

    # A rule without a starting value keeps its type and settings.
    for rule in (
            PA.WohlbergPenalty, PA.ResidualBalancingPenalty, PA.SpectralRadiusBoundPenalty,
            PA.BarzilaiBorweinSpectralPenalty, PA.SpectralRadiusApproximationPenalty,
        )
        @test sequence(ADMM(; penalty_sequence = rule()), tv) isa rule
        @test sequence(ADMM(; penalty_sequence = rule()), tv).rho ≈ [0.12f0]
        # A starting value of its own is kept, whatever the terms.
        @test sequence(ADMM(; penalty_sequence = rule(0.5)), slr) isa rule
        @test sequence(ADMM(; penalty_sequence = rule(0.5)), slr).rho ≈ [2.0f0]
    end
    custom = sequence(ADMM(; penalty_sequence = PA.SpectralRadiusApproximationPenalty(; eta = 7.0, adp_freq = 2)), tv)
    @test custom.eta ≈ [7.0f0]
    @test custom.adp_freq == 2
    @test sequence(ADMM(; rho = 0.5, penalty_sequence = PA.WohlbergPenalty()), tv) isa PA.WohlbergPenalty
    @test sequence(ADMM(; rho = 0.5, penalty_sequence = PA.WohlbergPenalty()), tv).rho ≈ [2.0f0]

    # A `rho` alone stays a fixed penalty, and `FixedPenalty()` stays at its own default of 1.
    @test sequence(ADMM(; rho = 0.5), tv) isa PA.FixedPenalty
    @test sequence(ADMM(; rho = 0.5), tv).rho ≈ [2.0f0]
    @test sequence(ADMM(; rho = (0.5, 1.0)), tv, slr; blocks = 2).rho ≈ [2.0f0, 4.0f0]
    @test sequence(ADMM(; penalty_sequence = PA.FixedPenalty()), tv) isa PA.FixedPenalty
    @test sequence(ADMM(; penalty_sequence = PA.FixedPenalty()), tv).rho ≈ [1.0f0]

    # Without a least-squares term there is no `𝒜'𝒜` for a default start to be relative to.
    for fidelity in (HardConsistency(), NoFidelity())
        @test sequence(ADMM(), tv; fidelity) isa PA.SpectralRadiusApproximationPenalty
        @test sequence(ADMM(), tv; fidelity).rho ≈ [1.0f0]
        @test sequence(ADMM(; penalty_sequence = PA.WohlbergPenalty()), tv; fidelity).rho ≈ [1.0f0]
        @test sequence(ADMM(; penalty_sequence = PA.WohlbergPenalty(0.5)), tv; fidelity).rho ==
            sequence(ADMM(; penalty_sequence = PA.WohlbergPenalty(0.5)), tv).rho
    end

    # The bounds of a rule are relative to `‖𝒜‖²` as well.
    bounded = sequence(ADMM(; penalty_sequence = PA.SpectralRadiusApproximationPenalty(; rho_max = 5.0)), tv)
    @test bounded.rho_max ≈ [20.0f0]
    @test sequence(ADMM(), tv).rho_max ≈ [4.0f6]

    # A given `rho_scale` takes the place of `‖𝒜‖²`.
    @test sequence(ADMM(; rho = 0.5, rho_scale = 10), tv).rho ≈ [5.0f0]
    @test sequence(ADMM(; rho_scale = 10), tv).rho ≈ [0.3f0]
end

@testitem "Default ADMM is close to its solution after a few iterations" tags = [:minimizer, :reconstruction, :total_variation, :admm] setup = [SubsampledCartesianCase, TestHelpers] begin
    import Ristretto.ProximalAlgorithms as PA

    cartesian = SubsampledCartesianCase.subsampled_cartesian_data(1)
    img = unname(reconstruct(cartesian))
    spokes = radial_trajectory(48, 24)
    template = AcquisitionInfo(; image_size = size(img), trajectory = spokes, sensitivity_maps = cartesian.sensitivity_maps)
    radial = simulate_acquisition(img, template; inverse_crime_check = false, keep_sensitivity_maps = true)
    for acq in (cartesian, radial)
        rec(alg, maxit) = unname(
            reconstruct(acq, IterativeReconstruction(TotalVariation(0.3); algorithm = alg, maxit, reltol = 1.0e-12); verbosity = Silent())
        )
        reference = rec(ADMM(), 1000)
        distance(alg) = TestHelpers.relative_error(rec(alg, 10), reference)
        @test distance(ADMM()) < 0.05
        # An unscaled start of 1, which is not relative to the encoding.
        @test distance(ADMM()) < distance(ADMM(; rho_scale = 1, penalty_sequence = PA.SpectralRadiusApproximationPenalty(1.0)))
    end
end

@testitem "An algorithm's own step constant skips the operator-norm estimate" tags = [:minimizer, :opnorm] begin
    using Ristretto: _should_estimate_operator_norm, consumes_lf
    import Ristretto.ProximalAlgorithms as PA

    method = IterativeReconstruction(; regularization = TotalVariation(0.01; dims = 2))
    for alg in (FISTA(), POGM(), PA.ForwardBackward(), DouglasRachford(), PA.VuCondat())
        @test _should_estimate_operator_norm(method, alg)
    end
    for alg in (FISTA(; Lf = 2.0), POGM(; Lf = 2.0), PA.ForwardBackward(; Lf = 2.0), DouglasRachford(; gamma = 0.5), PA.VuCondat(; beta_f = 2.0))
        @test !consumes_lf(alg)
        @test !_should_estimate_operator_norm(method, alg)
    end
    @test !_should_estimate_operator_norm(method, ADMM())
    # A tuple estimates when any member still reads the estimate.
    @test _should_estimate_operator_norm(method, (FISTA(; Lf = 2.0), POGM()))
    @test !_should_estimate_operator_norm(method, (FISTA(; Lf = 2.0), ADMM()))
end

@testitem "Fixed-penalty ADMM does not depend on the scale of the encoding" tags = [:minimizer, :reconstruction, :nfft, :admm] begin
    using LinearAlgebra
    using Ristretto: NonCartesianAcquisitionInfo

    # Multiplying the sensitivity maps and the data by `c` multiplies the encoding by `c` and
    # leaves the problem unchanged, once the data scaling is recomputed. A penalty relative to the
    # curvature makes ADMM's iterates unchanged too; an absolute one does not, and on a radial NFFT
    # encoding (curvature ~10⁶) it makes the result independent of `λ`.
    nx, ny = 32, 32
    img = zeros(ComplexF32, nx, ny)
    img[10:22, 10:22] .= 1
    traj = radial_trajectory(64, 32; ordering = GoldenAngle())
    smaps = coil_sensitivities((nx, ny), 4)
    acq = NonCartesianAcquisitionInfo(nothing; trajectory = traj, image_size = (nx, ny), sensitivity_maps = smaps)
    data = simulate_acquisition(img, acq; inverse_crime_check = false, keep_sensitivity_maps = true)
    c = 1.0f3
    scaled_data = NonCartesianAcquisitionInfo(
        data.kspace_data .* c; trajectory = traj, image_size = (nx, ny), sensitivity_maps = smaps .* c
    )
    rec(d, λ) = reconstruct(
        d,
        IterativeReconstruction(;
            regularization = TotalVariation(λ; dims = 2),
            algorithm = ADMM(; rho = 0.05, maxit = 10, tol = 0, cg_tol = 0, cg_maxit = 5),
        );
        verbosity = Silent(),
    )
    x1, xc = rec(data, 0.01), rec(scaled_data, 0.01)
    @test norm(xc - x1) / norm(x1) < 1.0e-5
    # And the penalty reaches the image: λ changes the result.
    @test norm(rec(data, 1.0) - x1) / norm(x1) > 1.0e-2
end

@testitem "Default ADMM settles on total variation" tags = [:minimizer, :reconstruction, :total_variation, :admm] setup = [SubsampledCartesianCase, TestHelpers] begin
    import Ristretto.ProximalAlgorithms as PA

    acq = SubsampledCartesianCase.subsampled_cartesian_data(1)
    rec(alg, maxit) = unname(
        reconstruct(acq, IterativeReconstruction(TotalVariation(0.3); algorithm = alg, maxit, reltol = 1.0e-12); verbosity = Silent())
    )
    # More iterations must bring the default closer to the solution, whatever its penalty does.
    reference = rec(ADMM(; penalty_sequence = PA.ResidualBalancingPenalty()), 1500)
    distance(alg, maxit) = TestHelpers.relative_error(rec(alg, maxit), reference)
    @test distance(ADMM(), 150) < 1.0e-4
    @test distance(ADMM(), 400) < 1.0e-4
end

@testitem "ADMM's stopping rule does not depend on the scale of the data" tags = [:minimizer, :reconstruction, :admm] begin
    using LinearAlgebra

    # With `NoScaling`, multiplying the data and λ by `c` multiplies the solution by `c`, so the
    # stopping rule must stop both solves at the same iterate. A k-space unknown is the sensitive
    # case: the first x-update leaves the zero-filled k-space unchanged, and a rule that compares
    # residuals against a tolerance in data units then stops there once the data are large.
    n = 32
    img = zeros(ComplexF32, n, n)
    img[10:22, 10:22] .= 1
    img[14:18, 6:26] .= 0.5f0
    mask = falses(n)
    mask[1:2:end] .= true
    mask[(n ÷ 2 - 3):(n ÷ 2 + 4)] .= true
    with_maps = AcquisitionInfo(; is3D = false, image_size = (n, n), subsampling = (:, mask), sensitivity_maps = coil_sensitivities((n, n), 4))
    coil_data = simulate_acquisition(img, with_maps; inverse_crime_check = false).kspace_data
    acq(c) = AcquisitionInfo(coil_data .* c; is3D = false, image_size = (n, n), subsampling = (:, mask))
    rec(c) = unname(
        reconstruct(
            acq(c),
            IterativeReconstruction(
                StructuredLowRank(0.01f0 * c; window = (5, 5));
                signal_model = KSpaceToImage(RootSumSquares()), algorithm = ADMM(), maxit = 40
            );
            scaling = NoScaling()
        )
    )
    x1 = rec(1.0f0)
    x_zf = sqrt.(dropdims(sum(abs2, unname(reconstruct(acq(1.0f0))); dims = 3); dims = 3))
    @test norm(x1 - x_zf) / norm(x_zf) > 0.05
    for c in (1.0f-3, 1.0f3)
        @test norm(rec(c) ./ c - x1) / norm(x1) < 1.0e-2
    end
end
