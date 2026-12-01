using TestItems

@testitem "A third-party spatial regularization takes the acquisition's dims default" tags = [:regularization] setup = [RegTestSetup] begin
    using Ristretto: resolve_spatial_dims, check_spatial_dims
    import Ristretto: default_spatial_dims

    struct SpatialL1{T, D} <: Regularization
        λ::T
        dims::D
        function SpatialL1(λ::T; dims::D = nothing) where {T, D}
            check_spatial_dims(dims, "SpatialL1")
            return new{T, D}(λ, dims)
        end
    end
    default_spatial_dims(reg::SpatialL1, n::Int) = reg.dims === nothing ? SpatialL1(reg.λ; dims = n) : reg
    Ristretto.get_affected_dims(reg::SpatialL1, image_dims) =
        image_dims[1:resolve_spatial_dims(reg.dims, image_dims, "SpatialL1")]
    Ristretto.materialize(reg::SpatialL1, x::Variable; threaded::Bool) = reg.λ * norm(x, 1)

    # The same term without the hook: `dims = nothing` stays unresolved.
    struct SpatialL1NoDefault{T, D} <: Regularization
        λ::T
        dims::D
    end
    Ristretto.get_affected_dims(reg::SpatialL1NoDefault, image_dims) =
        image_dims[1:resolve_spatial_dims(reg.dims, image_dims, "SpatialL1NoDefault")]
    Ristretto.materialize(reg::SpatialL1NoDefault, x::Variable; threaded::Bool) = reg.λ * norm(x, 1)

    @test_throws "SpatialL1: `dims` must be 2 or 3" SpatialL1(1.0; dims = 4)
    @test default_spatial_dims(SpatialL1(1.0), 3).dims == 3
    @test default_spatial_dims(SpatialL1(1.0; dims = 2), 3).dims == 2
    @test default_spatial_dims(SpatialL1NoDefault(1.0, nothing), 3).dims === nothing
    @test resolve_spatial_dims((:x, :y), (:x, :y, :z), "T") == 2
    @test_throws "must list the leading dimensions" resolve_spatial_dims((:y, :z), (:x, :y, :z), "T")

    # A 3D acquisition names its third image dimension `:z`, which alone does not tell a 2D from a
    # 3D transform: the hook supplies the acquisition's 3.
    ksp = NamedDimsArray{(:kx, :ky, :kz, :coil)}(randn(ComplexF64, 8, 8, 4, 2))
    smaps = NamedDimsArray{(:x, :y, :z, :coil)}(fill(ComplexF64(1 / sqrt(2)), 8, 8, 4, 2))
    acq = AcquisitionInfo(ksp; sensitivity_maps = smaps)
    @test acq.is3D
    x = reconstruct(acq, IterativeReconstruction(SpatialL1(1.0e-3); maxit = 3); verbosity = Silent())
    @test size(x) == (8, 8, 4)
    @test_throws "does not tell a 2D from a 3D transform" reconstruct(
        acq, IterativeReconstruction(SpatialL1NoDefault(1.0e-3, nothing); maxit = 3); verbosity = Silent()
    )
end

@testitem "Spatial dims tuples on named and unnamed images" tags = [:regularization] begin
    using NamedDims: NamedDimsArray
    using Ristretto: get_operator
    resolve = Ristretto.resolve_spatial_dims
    named = (:x, :y, :time)
    @test resolve((1, 2), named, "T") == 2
    @test resolve((1, 2, 3), (:x, :y, :z, :coil), "T") == 3
    @test resolve((:x, :y), named, "T") == 2
    @test resolve((1, 2), 1:3, "T") == 2
    @test_throws "names dimensions (:x, :y), but the image is not named" resolve((:x, :y), 1:3, "T")
    @test_throws "must list the leading dimensions" resolve((2, 1), named, "T")
    @test_throws "must list the leading dimensions" resolve((:y, :x), named, "T")
    @test_throws "must list the leading dimensions" resolve((2, 3), 1:3, "T")

    x = NamedDimsArray{named}(randn(ComplexF64, 8, 8, 3))
    @test size(get_operator(TotalVariation(0.1; dims = (1, 2)), x; threaded = false), 2) == (8, 8, 3)
    @test size(get_operator(L1Wavelet(0.1; dims = (1, 2)), x; threaded = false), 2) == (8, 8, 3)
    @test_throws ArgumentError get_operator(TotalVariation(0.1; dims = (:x, :y)), parent(x); threaded = false)
end

@testitem "Regularization weights must be non-negative" tags = [:regularization] begin
    using Ristretto.StructuredOptimization
    msg = "λ must be non-negative"
    @test_throws msg TotalVariation(-0.1)
    @test_throws msg AnisotropicTotalVariation(-0.1)
    @test_throws msg SecondOrderTotalVariation(-0.1)
    @test_throws msg L1Image(-0.1)
    @test_throws msg L1Image([0.1 -0.1])
    @test_throws msg L2Image(-0.1)
    @test_throws msg L1Wavelet(-0.1)
    @test_throws msg L1TemporalFourier(-0.1)
    @test_throws msg TemporalTotalVariation(-0.1)
    @test_throws msg ReferencePrior(-0.1, zeros(2, 2))
    @test_throws msg JointSparsity(-0.1; group_dim = 3)
    @test_throws msg LowRank(-0.1)
    @test_throws msg LocallyLowRank(-0.1; block_size = 4)
    @test_throws msg MultiScaleLowRank(-0.1; block_sizes = (2, 4))
    @test_throws msg MultiScaleLowRank([0.1, -0.1]; block_sizes = (2, 4))
    @test_throws msg Ristretto.BlockNuclearNorm(-0.1, (2, 2), (4, 4), 3, 1)
    # λ = 0 switches a term off and stays allowed
    @test TotalVariation(0).λ == 0
    @test L1Image(zeros(2, 2)).λ == zeros(2, 2)
    # documented scalar-only parameters
    @test_throws "requires a scalar λ" TotalVariation([0.1, 0.2])
    @test_throws "requires a scalar λ" AnisotropicTotalVariation([0.1, 0.2])
    @test_throws "requires a scalar λ" SecondOrderTotalVariation([0.1, 0.2])
    @test_throws "requires a scalar λ" LowRank([0.1, 0.2])
end

@testitem "A Regularization subtype without the interface methods says which is missing" tags = [:regularization] setup = [RegTestSetup] begin
    struct IncompleteRegularization <: Regularization end

    reg = IncompleteRegularization()
    @test_throws r"materialize not implemented for .*IncompleteRegularization" materialize(reg, Variable(4, 4); threaded = false)
    @test_throws r"get_operator not implemented for .*IncompleteRegularization" get_operator(reg, rand(4, 4); threaded = false)
    @test_throws r"get_affected_dims not implemented for .*IncompleteRegularization" get_affected_dims(reg, (:x, :y))
end
