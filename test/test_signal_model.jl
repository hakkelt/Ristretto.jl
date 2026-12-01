@testitem "Signal model operator: TemporalBasis forward and adjoint" tags = [:encoding, :reconstruction, :signal_model] begin
    using Ristretto: CartesianAcquisitionInfo
    using Test
    using Ristretto
    using Ristretto: build_encoding_operator, signal_model_operator
    using LinearAlgebra
    using NamedDims

    Nx, Ny, Nt, K = 8, 8, 5, 3
    Φ = randn(ComplexF32, Nt, K)

    acq = CartesianAcquisitionInfo(
        NamedDimsArray{(:kx, :ky, :time)}(zeros(ComplexF32, Nx, Ny, Nt));
        is3D = false,
    )

    model = TemporalBasis(Φ; time_dim = :time)
    ℳ = signal_model_operator(model, acq)
    @test !isnothing(ℳ)
    @test ℳ isa Ristretto.NamedDimsOp

    # Check forward evaluation
    c = NamedDimsArray{(:x, :y, :coeff)}(randn(ComplexF32, Nx, Ny, K))
    img = ℳ * c
    @test size(img) == (Nx, Ny, Nt)
    @test dimnames(img) == (:x, :y, :time)

    c_mat = reshape(unname(c), Nx * Ny, K)
    expected_img = reshape(c_mat * Matrix(transpose(Φ)), Nx, Ny, Nt)
    @test isapprox(unname(img), expected_img; rtol = 1.0e-5, atol = 1.0e-5)

    # Check adjoint evaluation
    c_adj = ℳ' * img
    @test size(c_adj) == (Nx, Ny, K)
    @test dimnames(c_adj) == (:x, :y, :coeff)
    expected_c_adj = reshape(reshape(unname(img), Nx * Ny, Nt) * conj(Φ), Nx, Ny, K)
    @test isapprox(unname(c_adj), expected_c_adj; rtol = 1.0e-5, atol = 1.0e-5)
end

@testitem "build_encoding_operator with signal model" tags = [:encoding, :signal_model] begin
    using Ristretto: CartesianAcquisitionInfo
    using Test
    using Ristretto
    using Ristretto: build_encoding_operator, signal_model_operator
    using LinearAlgebra
    using NamedDims

    Nx, Ny, Nt, K = 8, 8, 4, 2
    Φ = randn(ComplexF32, Nt, K)

    acq = CartesianAcquisitionInfo(
        NamedDimsArray{(:kx, :ky, :time)}(zeros(ComplexF32, Nx, Ny, Nt));
        is3D = false,
    )

    method_nomodel = IterativeReconstruction()
    𝒜_nomodel = build_encoding_operator(acq, method_nomodel)
    @test 𝒜_nomodel isa Ristretto.NamedDimsOp

    method_model = IterativeReconstruction(signal_model = TemporalBasis(Φ; time_dim = :time))
    𝒜_model = build_encoding_operator(acq, method_model)
    @test 𝒜_model isa Ristretto.NamedDimsOp
    @test dimnames(𝒜_model, 2) == (:x, :y, :coeff)
    @test dimnames(𝒜_model, 1) == (:kx, :ky, :time)
end

@testitem "KSpaceToImage signal model: dim queries and encoding operator" tags = [:encoding, :reconstruction, :signal_model] begin
    using Ristretto: CartesianAcquisitionInfo
    using Test
    using Ristretto
    using Ristretto: build_encoding_operator, signal_model_operator
    using NamedDims

    Nx, Ny, Nc = 8, 8, 4
    ksp = NamedDimsArray{(:kx, :ky, :coil)}(zeros(ComplexF32, Nx, Ny, Nc))
    acq = CartesianAcquisitionInfo(ksp; is3D = false, image_size = (Nx, Ny))

    @test KSpaceToImage().coil_combination === RootSumSquares()

    m_rss = IterativeReconstruction(signal_model = KSpaceToImage(RootSumSquares()))
    @test Ristretto.variable_dims(m_rss, acq) == (:kx, :ky, :coil)
    @test Ristretto.variable_size(m_rss, acq) == (Nx, Ny, Nc)
    @test Ristretto.output_dims(m_rss, acq) == (:x, :y)

    m_nocc = IterativeReconstruction(signal_model = KSpaceToImage(NoCoilCombination()))
    @test Ristretto.output_dims(m_nocc, acq) == (:x, :y, :coil)

    # Fully sampled ⇒ identity encoding operator (variable is k-space, no subsampling)
    𝒜 = build_encoding_operator(acq, m_rss)
    @test 𝒜 isa Ristretto.NamedDimsOp
    @test dimnames(𝒜, 1) == (:kx, :ky, :coil)
    @test dimnames(𝒜, 2) == (:kx, :ky, :coil)
end

@testitem "Subspace reconstruction with TemporalBasis identity and permutation" tags = [:reconstruction, :minimizer, :signal_model] begin
    using Ristretto: CartesianAcquisitionInfo
    using Test
    using Ristretto
    using Ristretto: build_encoding_operator, signal_model_operator
    using LinearAlgebra
    using NamedDims

    Nx, Ny, Nt = 8, 8, 4
    img_true = NamedDimsArray{(:x, :y, :time)}(randn(ComplexF32, Nx, Ny, Nt))
    ksp_dummy = NamedDimsArray{(:kx, :ky, :time)}(zeros(ComplexF32, Nx, Ny, Nt))
    acq = CartesianAcquisitionInfo(ksp_dummy; is3D = false)
    acq_data = simulate_acquisition(img_true, acq; inverse_crime_check = false, keep_sensitivity_maps = true)

    # 1. Identity basis: subspace reconstruction should match no-model reconstruction exactly
    Φ_eye = Matrix{ComplexF32}(I, Nt, Nt)
    method_eye = IterativeReconstruction(;
        algorithm = CGNR(maxit = 20, tol = 1.0e-6),
        signal_model = TemporalBasis(Φ_eye; time_dim = :time),
    )
    rec_eye = reconstruct(acq_data, method_eye; verbosity = Silent())
    @test isapprox(rec_eye, img_true; rtol = 1.0e-4, atol = 1.0e-4)

    # 2. Permutation basis: reconstruct with permuted basis
    perm = [2, 3, 4, 1]
    Φ_perm = Φ_eye[perm, :]
    method_perm = IterativeReconstruction(;
        algorithm = CGNR(maxit = 20, tol = 1.0e-6),
        signal_model = TemporalBasis(Φ_perm; time_dim = :time),
    )
    rec_perm = reconstruct(acq_data, method_perm; verbosity = Silent())
    @test isapprox(rec_perm, img_true; rtol = 1.0e-4, atol = 1.0e-4)
end

@testitem "Signal model: non-trailing time dimension" tags = [:reconstruction, :minimizer, :signal_model] begin
    using Ristretto: CartesianAcquisitionInfo
    using Test
    using Ristretto
    using Ristretto: build_encoding_operator, signal_model_operator
    using LinearAlgebra
    using NamedDims
    using FFTW

    Nx, Ny, Nt, Nsl, K = 12, 12, 6, 3, 3
    Φ = Matrix(qr(randn(ComplexF64, Nt, K)).Q[:, 1:K])
    coeff = randn(ComplexF64, Nx, Ny, K, Nsl)
    imgs = similar(coeff, Nx, Ny, Nt, Nsl)
    for x in 1:Nx, y in 1:Ny, s in 1:Nsl
        imgs[x, y, :, s] = Φ * coeff[x, y, :, s]
    end
    img_true = NamedDimsArray{(:x, :y, :time, :slice)}(imgs)
    ksp_dummy = NamedDimsArray{(:kx, :ky, :time, :slice)}(zeros(ComplexF64, Nx, Ny, Nt, Nsl))
    acq = simulate_acquisition(img_true, CartesianAcquisitionInfo(ksp_dummy; is3D = false); inverse_crime_check = false, keep_sensitivity_maps = true)

    method = IterativeReconstruction(;
        algorithm = CGNR(maxit = 30, tol = 1.0e-8),
        signal_model = TemporalBasis(Φ; time_dim = :time),   # not the last image dim
    )
    # 1. operator forward matches the manual Φ expansion along a non-trailing axis
    op = Ristretto.signal_model_operator(method, acq)
    c = NamedDimsArray{(:x, :y, :coeff, :slice)}(randn(ComplexF64, Nx, Ny, K, Nsl))
    y = op * c
    man = similar(unname(c), Nx, Ny, Nt, Nsl)
    for x in 1:Nx, yy in 1:Ny, s in 1:Nsl
        man[x, yy, :, s] = Φ * unname(c)[x, yy, :, s]
    end
    @test unname(y) ≈ man

    # 2. full reconstruction over an extra batch dim (task splitting + shape-changing model)
    rec = reconstruct(acq, method; verbosity = Silent())
    @test size(rec) == (Nx, Ny, Nt, Nsl)
    @test dimnames(rec) == (:x, :y, :time, :slice)
    @test norm(unname(rec) .- imgs) / norm(imgs) < 1.0e-3
end

@testitem "a custom SignalModel implements the signal-model interface" tags = [:reconstruction, :signal_model] begin
    using Ristretto
    using Ristretto: SignalModel, get_encoding_operator

    # The identity model: the variable is the image.
    struct IdentityModel <: SignalModel end
    Ristretto.model_encoding_operator(::IdentityModel, acq; threaded) =
        get_encoding_operator(acq; threaded)
    Ristretto.apply_signal_model(::IdentityModel, x̂, acq; threaded) = x̂
    Ristretto.variable_dims(::IdentityModel, acq) = Ristretto.variable_dims(nothing, acq)
    Ristretto.variable_size(::IdentityModel, acq) = Ristretto.variable_size(nothing, acq)
    Ristretto.output_dims(::IdentityModel, acq) = Ristretto.output_dims(nothing, acq)
    Ristretto.get_affected_dims(::IdentityModel, image_dims) = ()

    nx, ny, ns = 16, 16, 3
    img = ComplexF32.([exp(-((x - 8)^2 + (y - 8)^2) / (10 * s)) for x in 1:nx, y in 1:ny, s in 1:ns])
    pattern = create_sampling_pattern(UniformRandomSampling(2.0; center_fraction = 0.2), (nx, ny))
    acq = simulate_acquisition(
        img, AcquisitionInfo(; is3D = false, image_size = (nx, ny), subsampling = pattern);
        inverse_crime_check = false
    )

    reg = L1Image(1.0f-3)
    plain = reconstruct(acq, IterativeReconstruction(reg; maxit = 10))
    custom = reconstruct(acq, IterativeReconstruction(reg; maxit = 10, signal_model = IdentityModel()))
    @test unname(custom) ≈ unname(plain)

    @test TemporalBasis(randn(ComplexF32, 4, 2)) isa SignalModel
    @test KSpaceToImage() isa SignalModel
    @test_throws "signal_model must be a SignalModel or nothing, got a String" IterativeReconstruction(reg; signal_model = "x")
    for name in (:SignalModel, :apply_signal_model, :variable_dims, :variable_size, :output_dims)
        @test Base.ispublic(Ristretto, name)
        @test Docs.hasdoc(Ristretto, name)
    end

    # A regularizer couples dimensions of the image, whatever the acquisition.
    @test Ristretto.get_affected_dims(L1Image(0.1), (:x, :y, :slice)) == ()
    @test Ristretto.get_affected_dims(Component(:a, LowRank(0.1; time_dim = :time)), (:x, :y, :time, :slice)) == [:x, :y, :time]
    @test_throws MethodError Ristretto.get_affected_dims(L1Image(0.1), nothing, (:x, :y))
end

@testitem "TemporalBasis: the variable has coefficients in place of time" tags = [:reconstruction, :signal_model] begin
    using Ristretto: CartesianAcquisitionInfo
    using Test
    using Ristretto
    using NamedDims

    acq = CartesianAcquisitionInfo(NamedDimsArray{(:kx, :ky, :time)}(zeros(ComplexF32, 8, 8, 5)); is3D = false)
    method = IterativeReconstruction(signal_model = TemporalBasis(randn(ComplexF32, 5, 2); time_dim = :time))
    @test Ristretto.variable_dims(method, acq) == (:x, :y, :coeff)
    @test Ristretto.variable_size(method, acq) == (8, 8, 2)
end
