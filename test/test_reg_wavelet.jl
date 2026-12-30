using TestItems

@testitem "L1Wavelet Regularization" tags = [:regularization, :wavelet] setup = [RegTestSetup, WaveletHelpers] begin
    @testset "constructor" begin
        reg = L1Wavelet(0.1; wavelet = WT.db4, levels = 3, dims = 2)
        @test reg.λ == 0.1
        @test reg.wavelet == WT.db4
        @test reg.levels == 3
    end

    @testset "get_operator - no padding needed" for threaded in [false, true]
        x = rand(16, 16)  # divisible by 2^2 = 4
        reg = L1Wavelet(0.1; levels = 2, dims = 2)
        op = get_operator(reg, x; threaded)
        @test op isa WaveletOp

        # Test operator application
        result = op * x
        manual_result = dwt(x, wavelet(WT.db2), 2)
        @test result == manual_result

        # Test inverse
        check_wavelet_roundtrip(op, x, result)
    end

    @testset "get_operator - padding needed" for threaded in [false, true]
        x = rand(15, 15)  # not divisible by 2^2 = 4
        reg = L1Wavelet(0.1; levels = 2, dims = 2)
        op = get_operator(reg, x; threaded)
        @test op isa Compose  # WaveletOp * ZeroPad

        # Test operator application
        result = op * x
        @test length(result) >= length(x)  # Due to padding
        padded_x = zeros(16, 16)
        padded_x[1:15, 1:15] .= x
        manual_result = dwt(padded_x, wavelet(WT.db2), 2)
        @test result == manual_result
    end

    @testset "get_operator - 3D input (batched)" for threaded in [false, true]
        x = rand(16, 16, 5)
        reg = L1Wavelet(0.1; levels = 2, dims = 2)
        op = get_operator(reg, x; threaded)
        @test op isa BatchOp

        # Test operator application
        result = op * x
        @test length(result) == length(x)
        manual_result = zeros(16, 16, 5)
        for i in 1:5
            manual_result[:, :, i] .= dwt(x[:, :, i], wavelet(WT.db2), 2)
        end
        @test result == manual_result
    end

    @testset "get_operator - frames above the threading threshold" begin
        x = rand(ComplexF32, 512, 512, 2)
        reg = L1Wavelet(0.1; levels = 3, dims = 2)
        serial = get_operator(reg, x; threaded = false)
        threaded = get_operator(reg, x; threaded = true)
        @test threaded * x == serial * x
        @test threaded' * (threaded * x) ≈ x
        # A serial batch whose frames go to a threaded transform one view at a time.
        𝒲 = WaveletOp(ComplexF32, wavelet(WT.db2), (512, 512), 3; threaded = true)
        batch = BatchOp(𝒲, 2; threaded = false)
        @test batch * x == serial * x
        @test batch' * (batch * x) ≈ x
    end

    @testset "get_operator - dimension check" for threaded in [false, true]
        x = rand(10)  # 1D
        reg = L1Wavelet(0.1; dims = 2)
        @test_throws ArgumentError get_operator(reg, x; threaded)
    end

    @testset "materialize" for threaded in [false, true]
        x = rand(16, 16) # rand(16, 16)
        λ = 0.2
        reg = L1Wavelet(λ; dims = 2)
        result = Ristretto.calculate(reg, x; threaded)
        @test result isa Real
        @test result ≥ 0  # L1 norm is non-negative

        # Compare with manual wavelet transform
        op = get_operator(reg, x; threaded = false)
        wavelet_coeffs = op * x
        manual_wavelet_coeffs = dwt(x, wavelet(reg.wavelet), reg.levels)
        @test wavelet_coeffs ≈ manual_wavelet_coeffs
        manual_result = λ * norm(wavelet_coeffs, 1)
        @test result ≈ manual_result
    end

    @testset "materialize - different wavelets" for threaded in [false, true]
        x = rand(32, 32)
        λ = 0.1
        reg = L1Wavelet(λ; wavelet = WT.haar, levels = 3, dims = 2)
        result = Ristretto.calculate(reg, x; threaded)
        manual_result = λ * sum(abs, dwt(x, wavelet(WT.haar), 3))
        @test result ≈ manual_result
    end

    @testset "get_operator - Float32 input keeps Float32" begin
        x = randn(Float32, 8, 8)
        op = get_operator(L1Wavelet(0.1f0; dims = 2), x; threaded = false)
        @test eltype(op * x) == Float32
    end

    @testset "get_operator - four levels" begin
        x = rand(32, 32)
        op = get_operator(L1Wavelet(0.1; levels = 4, dims = 2), x; threaded = false)
        @test length(op * x) == length(x)
    end
end

@testitem "L1Wavelet Regularization, 3D transform" tags = [:regularization, :wavelet] setup = [RegTestSetup, WaveletHelpers] begin
    @testset "constructor" begin
        reg = L1Wavelet(0.15; wavelet = WT.haar, levels = 1, dims = 3)
        @test reg.λ == 0.15
        @test reg.wavelet == WT.haar
        @test reg.levels == 1
    end

    @testset "get_operator - no padding needed" for threaded in [false, true]
        x = rand(8, 8, 8)  # divisible by 2^1 = 2
        reg = L1Wavelet(0.1; levels = 1, dims = 3)
        op = get_operator(reg, x; threaded)
        @test op isa WaveletOp

        # Test operator application
        result = op * x
        @test length(result) == length(x)

        # Test inverse
        check_wavelet_roundtrip(op, x, result)
    end

    @testset "get_operator - padding needed" for threaded in [false, true]
        x = rand(7, 9, 11)  # not all divisible by 2^1 = 2
        reg = L1Wavelet(0.1; levels = 1, dims = 3)
        op = get_operator(reg, x; threaded)
        @test op isa Compose  # WaveletOp * ZeroPad

        # Test operator application
        result = op * x
        @test length(result) >= length(x)  # Due to padding
        # Check inverse with cropping via adjoint
        check_wavelet_roundtrip(op, x, result)
    end

    @testset "get_operator - 4D input (batched)" for threaded in [false, true]
        x = rand(8, 8, 8, 3)
        reg = L1Wavelet(0.1; levels = 1, dims = 3)
        op = get_operator(reg, x; threaded)
        @test op isa BatchOp

        # Test operator application
        result = op * x
        @test length(result) == length(x)
        # Inverse consistency per batch
        check_wavelet_roundtrip(op, x, result)
    end

    @testset "get_operator - dimension check" for threaded in [false, true]
        x = rand(10, 10)  # 2D
        reg = L1Wavelet(0.1; dims = 3)
        @test_throws ArgumentError get_operator(reg, x; threaded)
    end

    @testset "materialize" for threaded in [false, true]
        x = rand(8, 8, 8)
        λ = 0.25
        reg = L1Wavelet(λ; dims = 3)
        result = Ristretto.calculate(reg, x; threaded)
        @test result isa Real
        @test result ≥ 0  # L1 norm is non-negative

        # Compare with operator-applied wavelet coefficients
        op = get_operator(reg, x; threaded)
        wavelet_coeffs = op * x
        manual_result = λ * sum(abs, wavelet_coeffs)
        @test result ≈ manual_result
    end
end

@testitem "L1 wavelet operators follow threaded" tags = [:regularization, :threading, :wavelet] setup = [RegTestSetup] begin
    using Ristretto: AbstractOperators
    # Large enough for the transform to thread when it is allowed to.
    for (reg, x) in (
            (L1Wavelet(0.1; levels = 2, dims = 2), randn(ComplexF32, 512, 512)),
            (L1Wavelet(0.1; levels = 2, dims = 3), randn(ComplexF32, 64, 64, 64)),
        )
        serial = get_operator(reg, x; threaded = false)
        threaded = get_operator(reg, x; threaded = true)
        @test !AbstractOperators.is_threaded(serial)
        @test AbstractOperators.is_threaded(threaded) == (Threads.nthreads() > 1)
        # The blocks of lines differ with threading, and with them the rounding.
        @test threaded * x ≈ serial * x rtol = 1.0e-6
    end
end

@testitem "spatial dims of the wavelet regularizers" tags = [:regularization, :reconstruction, :wavelet] setup = [RegTestSetup] begin
    @testset "accepted forms of dims" begin
        @test L1Wavelet(0.1).dims === nothing
        @test L0Wavelet(threshold = 0.1).dims === nothing
        @test_throws "`dims` must be 2 or 3" L1Wavelet(0.1; dims = 4)
        @test_throws "`dims` must be nothing, 2, 3, or a tuple" L1Wavelet(0.1; dims = :x)
        @test_throws "`dims` must be nothing, 2, 3, or a tuple" L0Wavelet(threshold = 0.1, dims = (:x,))
    end

    @testset "resolution against the image" begin
        multislice = (:x, :y, :slice)
        volume = (:x, :y, :z, :time)
        @test get_affected_dims(L1Wavelet(0.1), multislice) == (:x, :y)
        @test get_affected_dims(L1Wavelet(0.1; dims = 3), volume) == (:x, :y, :z)
        @test_throws "an image with a `:z` dimension does not tell a 2D from a 3D transform" get_affected_dims(L1Wavelet(0.1), volume)
        @test get_affected_dims(L1Wavelet(0.1; dims = (:x, :y)), volume) == (:x, :y)
        @test get_affected_dims(L1Wavelet(0.1; dims = (:x, :y, :slice)), multislice) == (:x, :y, :slice)
        @test get_affected_dims(L1Wavelet(0.1; dims = 3), 1:4) == 1:3
        @test get_affected_dims(L1Wavelet(0.1; dims = (1, 2)), 1:3) == 1:2
        @test get_affected_dims(L1Wavelet(0.1), 1:2) == 1:2
        @test get_affected_dims(L0Wavelet(threshold = 0.1, dims = 3), volume) == (:x, :y, :z)
        @test get_affected_dims(L0Wavelet(count = 3), volume) == volume
        @test bind_dimensions(L1Wavelet(0.1; dims = (:x, :y, :z)), volume).dims == 3
        @test bind_dimensions(L1Wavelet(0.1), multislice).dims == 2
        @test bind_dimensions(L0Wavelet(threshold = 0.1, dims = (:x, :y)), volume).dims == 2
        @test_throws "unnamed dimensions does not tell a 2D from a 3D transform" get_affected_dims(L1Wavelet(0.1), 1:3)
        @test_throws "must list the leading dimensions of the image in order" get_affected_dims(L1Wavelet(0.1; dims = (:y, :x)), multislice)
        @test_throws "must list the leading dimensions" get_affected_dims(L1Wavelet(0.1; dims = (:x, :y, :time)), volume)
        @test_throws "requires an image with at least 3 dimensions" get_operator(L1Wavelet(0.1; dims = 3), rand(8, 8))
    end

    @testset "the default follows the acquisition" begin
        x = rand(ComplexF32, 16, 16, 4)
        acq2 = simulate_acquisition(x, AcquisitionInfo(; is3D = false, image_size = (16, 16)); inverse_crime_check = false)
        acq3 = simulate_acquisition(x, AcquisitionInfo(; is3D = true, image_size = (16, 16, 4)); inverse_crime_check = false)
        with_dims(dims) = IterativeReconstruction(L1Wavelet(1.0f-2; levels = 1, dims); maxit = 5)
        default = with_dims(nothing)
        @test Ristretto.default_spatial_dims(default, acq2).regularization[1].dims == 2
        @test Ristretto.default_spatial_dims(default, acq3).regularization[1].dims == 3
        @test unname(reconstruct(acq2, default)) ≈ unname(reconstruct(acq2, with_dims(2)))
        default3 = unname(reconstruct(acq3, default))
        @test default3 ≈ unname(reconstruct(acq3, with_dims(3)))
        @test !(default3 ≈ unname(reconstruct(acq3, with_dims(2))))

        components = IterativeReconstruction(Component(:a, L1Wavelet(1.0f-2)), Component(:b, L1Image(1.0f-2)))
        @test Ristretto.default_spatial_dims(components, acq3).regularization[1].regularizations[1].dims == 3
        explicit = IterativeReconstruction(L0Wavelet(threshold = 0.1, dims = 2))
        @test Ristretto.default_spatial_dims(explicit, acq3).regularization[1].dims == 2
    end

    @testset "a 2D transform of a volume is the transform of each slice" begin
        x = rand(ComplexF32, 16, 16, 4)
        per_slice = L1Wavelet(0.1; levels = 1, dims = 2)
        W = get_operator(per_slice, x; threaded = false)
        W1 = get_operator(per_slice, x[:, :, 1]; threaded = false)
        for k in axes(x, 3)
            @test (W * x)[:, :, k] ≈ W1 * x[:, :, k]
        end
        named = NamedDimsArray{(:x, :y, :z)}(x)
        by_name = get_operator(L1Wavelet(0.1; levels = 1, dims = (:x, :y)), named; threaded = false)
        @test unname(by_name * named) ≈ W * x
        volumetric = get_operator(L1Wavelet(0.1; levels = 1, dims = (:x, :y, :z)), named; threaded = false)
        @test !(unname(volumetric * named) ≈ W * x)
        @test unname(volumetric * named) ≈ get_operator(L1Wavelet(0.1; levels = 1, dims = 3), x; threaded = false) * x
    end

    @testset "a 3D transform across the slices of a multi-slice acquisition" begin
        slices = NamedDimsArray{(:x, :y, :slice)}(rand(ComplexF32, 16, 16, 4))
        acq = simulate_acquisition(
            slices, AcquisitionInfo(NamedDimsArray{(:kx, :ky, :slice)}(zeros(ComplexF32, 16, 16, 4)); is3D = false);
            inverse_crime_check = false
        )
        config = ReconstructionConfig()
        with_dims(dims) = IterativeReconstruction(L1Wavelet(1.0f-2; levels = 1, dims); maxit = 5)
        @test Ristretto.get_task_splitting_plan(acq, with_dims((:x, :y, :slice)), config) === nothing
        @test Ristretto.get_task_splitting_plan(acq, with_dims(nothing), config) !== nothing
        @test unname(reconstruct(acq, with_dims((:x, :y, :slice)))) ≈ unname(reconstruct(acq, with_dims(3)))
    end

    @testset "an array λ weights every coefficient" begin
        x = rand(16, 16)
        W = get_operator(L1Wavelet(1.0; levels = 1), x; threaded = false)
        Γ = rand(size(W, 1)...)
        reg = L1Wavelet(Γ; levels = 1)
        @test calculate(reg, x; threaded = false) ≈ sum(Γ .* abs.(W * x))
        @test scale_regularization(reg, 2.0).λ ≈ 2 .* Γ
        @test_throws "an array λ must have the size of the wavelet coefficients" materialize(
            L1Wavelet(rand(4, 4); levels = 1), Variable(copy(x)); threaded = false
        )
    end
end

@testitem "padded L1Wavelet: solve matches an ADMM reference" tags = [:regularization, :wavelet, :admm] setup = [RegTestSetup] begin
    using LinearAlgebra, Random
    # 15 is not a multiple of 2^levels, so the operator is WaveletOp * ZeroPad: KᴴK = I, but KKᴴ
    # is not diagonal, and the term has no closed-form prox.
    b = randn(Xoshiro(1), 15, 15)
    λ = 0.3
    reg = L1Wavelet(λ; dims = 2, padding = :zero)
    K = get_operator(reg, b; threaded = false)
    @test K isa Compose
    @test !is_AAc_diagonal(K)
    @test is_AcA_diagonal(K) && diag_AcA(K) ≈ 1

    # ADMM on ½‖x - b‖² + λ‖Kx‖₁ with the splitting z = Kx; KᴴK = I makes the x-update a division.
    z = K * b
    u = zero(z)
    x_ref = copy(b)
    for _ in 1:5000
        x_ref .= (b .+ K' * (z .- u)) ./ 2
        Kx = K * x_ref
        z .= sign.(Kx .+ u) .* max.(abs.(Kx .+ u) .- λ, 0)
        u .+= Kx .- z
    end
    objective(x) = norm(x - b)^2 / 2 + λ * norm(K * x, 1)

    x = Variable(Float64, 15, 15)
    @minimize ls(x - b) + materialize(reg, x; threaded = false)
    @test norm(~x - x_ref) / norm(x_ref) < 1.0e-2
    @test objective(~x) ≤ objective(x_ref) * (1 + 1.0e-3)
end


@testitem "L1Wavelet padding = :free" tags = [:regularization, :gpu, :wavelet] setup = [RegTestSetup, GpuEnvSetup, GpuHelpers] begin
    using LinearAlgebra, Random
    using Ristretto.WaveletOperators: WaveletOp

    @test L1Wavelet(0.1).padding === :free
    @test_throws "padding must be :free or :zero" L1Wavelet(0.1; padding = :symmetric)
    @test scale_regularization(L1Wavelet(0.1; padding = :zero), 2).padding === :zero
    @test bind_dimensions(L1Wavelet(0.1; padding = :zero), (:x, :y)).padding === :zero
    @test repr(L1Wavelet(0.1; padding = :zero)) == "L1Wavelet(0.1; padding = :zero)"

    # No padding needed: no margin variable, whatever the option.
    _, aux = materialize_with_auxiliaries(L1Wavelet(0.1; dims = 2), Variable(Float64, 16, 12); threaded = false)
    @test aux === ()
    _, aux = materialize_with_auxiliaries(L1Wavelet(0.1; dims = 2, padding = :zero), Variable(Float64, 15, 13); threaded = false)
    @test aux === ()

    # ½‖x - b‖² + λ‖𝒲(𝒵x + ℳp)‖₁ over (x, p) is ½‖Cu - b‖² + λ‖𝒲u‖₁ over the padded image u,
    # with C the crop to the image: ISTA on u, whose prox is 𝒲ᴴ soft(𝒲·), is the reference.
    b = randn(Xoshiro(1), 15, 13)
    λ = 0.3
    reg = L1Wavelet(λ; dims = 2)
    𝒲 = WaveletOp(Float64, wavelet(WT.db2), (16, 16), 2)
    soft(z) = sign.(z) .* max.(abs.(z) .- λ, 0)
    x_ref = let u = zeros(16, 16)
        u[1:15, 1:13] .= b
        for _ in 1:20000
            g = zeros(16, 16)
            g[1:15, 1:13] .= u[1:15, 1:13] .- b
            u = 𝒲' * soft(𝒲 * (u .- g))
        end
        u[1:15, 1:13]
    end

    x = Variable(Float64, 15, 13)
    term, aux = materialize_with_auxiliaries(reg, x; threaded = false)
    @test length(aux) == 1 && size(~only(aux)) == (16, 16)
    # The term keeps a closed-form prox, so the proximal-gradient algorithms accept it.
    @test StructuredOptimization.is_proximable(term)
    @minimize ls(x - b) + term with FISTA(maxit = 5000, tol = 1.0e-10)
    @test norm(~x - x_ref) / norm(x_ref) < 1.0e-6

    # Batch dimensions: one independent margin per slice, the same answer as slice by slice.
    function solve_free(b)
        x = Variable(zero(b))
        term, _ = materialize_with_auxiliaries(reg, x; threaded = false)
        @minimize ls(x - b) + term with FISTA(maxit = 3000, tol = 1.0f-7)
        return ~x
    end
    B = randn(Xoshiro(2), ComplexF32, 15, 13, 3)
    X = solve_free(B)
    @test all(k -> norm(X[:, :, k] - solve_free(B[:, :, k])) <= 1.0e-5 * norm(X[:, :, k]), 1:3)

    test_on_devices(solve_free, B; rtol = 1.0e-4)
end
