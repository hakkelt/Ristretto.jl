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
