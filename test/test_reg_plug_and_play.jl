using TestItems

@testitem "PlugAndPlay regularization" tags = [:regularization] setup = [RegTestSetup, ProxOf] begin
    using Random: Xoshiro
    # A soft-thresholding "denoiser": with σ = strength√γ it removes exactly γλ when strength = √λ, so the
    # plug-and-play prox must coincide with the prox of `L1Image(λ)`. This is the reference the whole
    # machinery is checked against, since no closed form exists for a real denoiser.
    soft_threshold(image, σ) = sign.(image) .* max.(abs.(image) .- σ^2, 0)

    @testset "Constructor" begin
        reg = PlugAndPlay(soft_threshold; complex_handling = :magnitude, strength = 0.3)
        @test reg.strength == 0.3
        @test reg.complex_handling == :magnitude
        @test reg.dims === nothing
        @test_throws ArgumentError PlugAndPlay(soft_threshold; complex_handling = :magnitude, strength = -1)
        @test_throws UndefKeywordError PlugAndPlay(soft_threshold; strength = 0.3)
        @test_throws "complex_handling must be :split, :magnitude or :native, got :real" PlugAndPlay(soft_threshold; complex_handling = :real)
        @test_throws "PlugAndPlay: `dims` must be 2 or 3" PlugAndPlay(soft_threshold; complex_handling = :magnitude, dims = 0)
        @test_throws ArgumentError PlugAndPlay(soft_threshold; complex_handling = :magnitude, dims = (:x,))
    end

    @testset "get_operator" begin
        x = randn(8, 8)
        @test get_operator(PlugAndPlay(soft_threshold; complex_handling = :magnitude), x; threaded = false) isa Eye
        named = NamedDimsArray{(:x, :y)}(randn(8, 8))
        @test get_operator(PlugAndPlay(soft_threshold; complex_handling = :magnitude), named; threaded = false) isa
            Ristretto.NamedDimsOp
    end

    @testset "a soft-threshold denoiser reproduces L1Image" for λ in (0.05, 0.4), γ in (0.3, 1.0)
        x = randn(8, 8, 3)
        pnp, _ = prox_of(PlugAndPlay(soft_threshold; complex_handling = :magnitude, strength = sqrt(λ), dims = 2), x, γ)
        l1, _ = prox_of(L1Image(λ), x, γ)
        @test pnp ≈ l1
    end

    @testset "the value function is unavailable" begin
        x = randn(8, 8)
        @test isnan(Ristretto.calculate(PlugAndPlay(soft_threshold; complex_handling = :magnitude, strength = 0.2), x))
        _, value = prox_of(PlugAndPlay(soft_threshold; complex_handling = :magnitude, strength = 0.2), x)
        @test isnan(value)
    end

    @testset "complex handling" begin
        x = randn(ComplexF64, 8, 8)
        σ = sqrt(0.1)

        split, _ = prox_of(PlugAndPlay(soft_threshold; strength = σ, complex_handling = :split), x)
        @test split ≈ complex.(soft_threshold(real(x), σ), soft_threshold(imag(x), σ))

        magnitude, _ = prox_of(PlugAndPlay(soft_threshold; strength = σ, complex_handling = :magnitude), x)
        @test magnitude ≈ soft_threshold(abs.(x), σ) .* cis.(angle.(x))
        # the phase must survive untouched wherever the magnitude did
        kept = abs.(magnitude) .> 0
        @test angle.(magnitude[kept]) ≈ angle.(x[kept])

        native, _ = prox_of(PlugAndPlay(soft_threshold; strength = σ, complex_handling = :native), x)
        @test native ≈ soft_threshold(x, σ)
    end

    @testset "the denoiser is applied per batch slice" begin
        # A denoiser that reports the size it was handed, so the slicing itself can be checked.
        seen = Tuple{Vararg{Int}}[]
        recording(image, σ) = (push!(seen, size(image)); image)
        x = randn(6, 6, 4, 2)
        prox_of(PlugAndPlay(recording; complex_handling = :magnitude, dims = 2), x)
        @test length(seen) == 8
        @test all(==((6, 6)), seen)

        empty!(seen)
        prox_of(PlugAndPlay(recording; complex_handling = :magnitude, dims = 3), x)
        @test length(seen) == 2
        @test all(==((6, 6, 4)), seen)
    end

    @testset "get_affected_dims follows the denoiser's window" begin
        @test Ristretto.get_affected_dims(
            PlugAndPlay(soft_threshold; complex_handling = :magnitude), (:x, :y, :slice)
        ) == (:x, :y)
        @test Ristretto.get_affected_dims(
            PlugAndPlay(soft_threshold; complex_handling = :magnitude, dims = 3), (:x, :y, :z, :time)
        ) == (:x, :y, :z)
        @test Ristretto.get_affected_dims(
            PlugAndPlay(soft_threshold; complex_handling = :magnitude, dims = (:x, :y)), (:x, :y, :z, :time)
        ) == (:x, :y)
        @test_throws "an image with a `:z` dimension" Ristretto.get_affected_dims(
            PlugAndPlay(soft_threshold; complex_handling = :magnitude), (:x, :y, :z, :time)
        )
        # `reconstruct` fills in the acquisition's dimensionality.
        @test Ristretto.default_spatial_dims(PlugAndPlay(soft_threshold; complex_handling = :magnitude), 3).dims == 3
        @test Ristretto.default_spatial_dims(PlugAndPlay(soft_threshold; complex_handling = :magnitude, dims = 2), 3).dims == 2
    end

    @testset "FISTA rejects it (not provably convex); ISTA and ADMM accept it" begin
        x = randn(8, 8)
        reg = PlugAndPlay(soft_threshold; complex_handling = :magnitude, strength = 0.2)
        b = x .+ 0.01 .* randn(8, 8)
        acq = AcquisitionInfo(NamedDimsArray{(:kx, :ky)}(complex.(b)); is3D = false)
        @test_throws ArgumentError reconstruct(
            acq, IterativeReconstruction(reg; algorithm = FISTA(maxit = 3)); verbosity = Silent()
        )
        @test reconstruct(
            acq, IterativeReconstruction(reg; algorithm = ISTA(maxit = 3)); verbosity = Silent()
        ) isa Any
        @test reconstruct(
            acq, IterativeReconstruction(reg; algorithm = ADMM(maxit = 3)); verbosity = Silent()
        ) isa Any
    end

    @testset "ISTA with a soft-threshold denoiser reproduces L1Image" begin
        # Complex data and subsampled k-space, so the iterates are complex and every step thresholds.
        rng = Xoshiro(3)
        b = randn(rng, ComplexF64, 16, 16)
        mask = rand(rng, 16) .< 0.6
        acq = AcquisitionInfo(
            NamedDimsArray{(:kx, :ky)}(b[:, mask]); is3D = false, image_size = (16, 16), subsampling = (:, mask)
        )
        λ = 0.05
        pnp = reconstruct(
            acq, IterativeReconstruction(
                PlugAndPlay(soft_threshold; complex_handling = :magnitude, strength = sqrt(λ));
                algorithm = ISTA(maxit = 20)
            ); verbosity = Silent()
        )
        l1 = reconstruct(
            acq, IterativeReconstruction(L1Image(λ); algorithm = ISTA(maxit = 20)); verbosity = Silent()
        )
        @test count(iszero, l1) > 0
        @test pnp ≈ l1 rtol = 1.0e-6
    end

    @testset "scale_regularization scales the noise level" begin
        reg = Ristretto.scale_regularization(
            PlugAndPlay(soft_threshold; strength = 0.2, complex_handling = :magnitude), 2.5
        )
        @test reg.strength ≈ 0.5
        @test reg.complex_handling == :magnitude
    end
end

@testitem "DenoiserProx validates complex_handling" tags = [:regularization] begin
    @test_throws "complex_handling must be :split, :magnitude or :native, got :phase" Ristretto.DenoiserProx(
        (x, σ) -> x, 1.0, :phase, (4, 4), 1
    )
    @test_throws "strength must be non-negative" Ristretto.DenoiserProx((x, σ) -> x, -1.0, :split, (4, 4), 1)
    @test Ristretto.DenoiserProx((x, σ) -> x, 1.0, :split, (4, 4), 1).complex_handling === :split
end
