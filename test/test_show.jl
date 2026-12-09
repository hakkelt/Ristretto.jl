using TestItems

@testitem "option types print as the call that builds them" tags = [:reconstruction, :regularization] begin
    using Test
    using Ristretto
    using NamedDims

    printed = [
        L1Wavelet(0.01) => "L1Wavelet(0.01)",
        L1Wavelet(0.01; dims = (:x, :y)) => "L1Wavelet(0.01; dims = (:x, :y))",
        L1Wavelet(0.01f0; levels = 3, dims = 3) => "L1Wavelet(0.01; levels = 3, dims = 3)",
        L1Wavelet(zeros(16, 16)) => "L1Wavelet(16×16 Matrix{Float64})",
        L0Wavelet(threshold = 0.1) => "L0Wavelet(; threshold = 0.1)",
        L0Wavelet(count = 5, dims = 2) => "L0Wavelet(; count = 5, dims = 2)",
        L0Image(count = 3) => "L0Image(; count = 3)",
        TotalVariation(1.0e-3) => "TotalVariation(0.001)",
        AnisotropicTotalVariation(1.0e-3; dims = 3) => "AnisotropicTotalVariation(0.001; dims = 3)",
        EdgePreservingRoughness(1.0e-3; δ = 0.05) => "EdgePreservingRoughness(0.001; δ = 0.05)",
        TotalGeneralizedVariation(1.0e-3; ratio = 3.0, dims = 2) => "TotalGeneralizedVariation(0.001; ratio = 3.0, dims = 2)",
        L1TemporalFourier(0.1; time_dim = :time) => "L1TemporalFourier(0.1; time_dim = :time)",
        LowRank(0.1) => "LowRank(0.1)",
        LowRank(; max_rank = 2, column_dim = 3) => "LowRank(; max_rank = 2, column_dim = 3)",
        LocallyLowRank(0.05; block_size = 8, shift = :random) => "LocallyLowRank(0.05; block_size = 8, shift = :random)",
        MultiScaleLowRank(0.05; block_sizes = (4, 8)) => "MultiScaleLowRank(0.05; block_sizes = (4, 8))",
        StructuredLowRank(0.03; window = (6, 6)) => "StructuredLowRank(0.03; window = (6, 6))",
        StructuredLowRank(; max_rank = 4, window = (5, 5), structure = :s) =>
            "StructuredLowRank(; max_rank = 4, window = (5, 5), structure = :s)",
        JointSparsity(0.1; group_dim = :echo) => "JointSparsity(0.1; group_dim = :echo)",
        NonNegative() => "NonNegative()",
        NonNegative(; complex_handling = :real) => "NonNegative(; complex_handling = :real)",
        BoxConstraint(0.0, 1.0) => "BoxConstraint(0.0, 1.0)",
        ReferencePrior(0.1, zeros(4, 4)) => "ReferencePrior(0.1, 4×4 Matrix{Float64})",
        PlugAndPlay(identity; complex_handling = :split, strength = 0.3) =>
            "PlugAndPlay(identity; strength = 0.3, complex_handling = :split)",
        Component(:lowrank, LowRank(0.1), L1Image(0.01)) => "Component(:lowrank, LowRank(0.1), L1Image(0.01))",
        DirectReconstruction() => "DirectReconstruction()",
        DirectReconstruction(RootSumSquares()) => "DirectReconstruction(RootSumSquares())",
        GRAPPA(kernel_size = (3, 2)) => "GRAPPA(; kernel_size = (3, 2))",
        SPIRiT(; iterative = true, maxit = 10) => "SPIRiT(; maxit = 10, iterative = true)",
        Homodyne(filter = StepRamp()) => "Homodyne(; filter = StepRamp())",
        POCS(maxit = 30) => "POCS(; maxit = 30)",
        IterativeReconstruction() => "IterativeReconstruction()",
        IterativeReconstruction(L1Wavelet(0.01), TotalVariation(1.0e-3); maxit = 50) =>
            "IterativeReconstruction(L1Wavelet(0.01), TotalVariation(0.001); maxit = 50)",
        IterativeReconstruction(L1Image(0.1); algorithm = FISTA(), fidelity = HardConsistency()) =>
            "IterativeReconstruction(L1Image(0.1); algorithm = FastForwardBackward(…), fidelity = HardConsistency())",
        IterativeReconstruction(; signal_model = KSpaceToImage()) =>
            "IterativeReconstruction(; signal_model = KSpaceToImage(RootSumSquares()))",
        IterativeReconstruction(LowRank(0.1); signal_model = TemporalBasis(zeros(ComplexF32, 12, 3))) =>
            "IterativeReconstruction(LowRank(0.1); signal_model = TemporalBasis(12×3 Matrix{ComplexF32}))",
        ReconstructionConfig() => "ReconstructionConfig()",
        ReconstructionConfig(; scaling = BartScaling(), verbosity = Verbose()) =>
            "ReconstructionConfig(; scaling = BartScaling(), verbosity = Verbose())",
        QuantileScaling(0.9) => "QuantileScaling(0.9)",
        FixedScaling(2.5) => "FixedScaling(2.5)",
        NoScaling() => "NoScaling()",
        Silent() => "Silent()",
        ProgressBar() => "ProgressBar()",
        Verbose(; freq = 10) => "Verbose(; freq = 10)",
        SequentialExecutor() => "SequentialExecutor()",
        AdjointSensitivity() => "AdjointSensitivity()",
        HardConsistency(; maxit = 10) => "HardConsistency(; maxit = 10)",
        NoFidelity() => "NoFidelity()",
        TemporalBasis(zeros(12, 3); time_dim = :time) => "TemporalBasis(12×3 Matrix{Float64}; time_dim = :time)",
        LinearRamp() => "LinearRamp()",
    ]
    @testset "$expected" for (x, expected) in printed
        @test repr(x) == expected
    end

    # What is printed is the call: evaluating it gives a value that prints the same.
    @testset "round trip of $(repr(x))" for x in (
            L1Wavelet(0.01; dims = (:x, :y)), L0Wavelet(count = 5, dims = 2), LowRank(; max_rank = 2, column_dim = 3),
            LocallyLowRank(0.05; block_size = 8, shift = :random), StructuredLowRank(; max_rank = 4, window = (5, 5), structure = :s),
            BoxConstraint(0.0, 1.0), GRAPPA(kernel_size = (3, 2)), SPIRiT(; iterative = true, maxit = 10),
            IterativeReconstruction(L1Wavelet(0.01), TotalVariation(1.0e-3); maxit = 50),
            ReconstructionConfig(; scaling = BartScaling(), verbosity = Verbose()),
            Component(:lowrank, LowRank(0.1), L1Image(0.01)),
        )
        @test repr(eval(Meta.parse(repr(x)))) == repr(x)
    end
end

@testitem "ReconImage prints in one line where a compact form is asked for" tags = [:reconstruction, :recon_image] begin
    using Test
    using Ristretto
    using NamedDims

    named = ReconImage(NamedDimsArray{(:x, :y)}(zeros(ComplexF32, 8, 8)))
    @test repr(named) == "ReconImage{ComplexF32} of size 8×8 (:x, :y)"
    @test repr(ReconImage(zeros(4, 4, 2))) == "ReconImage{Float64} of size 4×4×2"
    @test repr((ReconImage(zeros(4, 4)), 1)) == "(ReconImage{Float64} of size 4×4, 1)"
    @test startswith(sprint(show, MIME"text/plain"(), named), "ReconImage{ComplexF32} of size 8×8 (:x, :y)")
end

@testitem "Acquisition info prints one line per field in the REPL" tags = [:acquisition] begin
    using Test
    using Ristretto
    using Ristretto: CartesianAcquisitionInfo, NonCartesianAcquisitionInfo

    cart = CartesianAcquisitionInfo(
        zeros(ComplexF32, 8, 3, 2); is3D = false, image_size = (8, 8),
        sensitivity_maps = ones(ComplexF32, 8, 8, 2), subsampling = (:, [1, 3, 5]),
    )
    text = sprint(show, MIME"text/plain"(), cart)
    @test startswith(text, "CartesianAcquisitionInfo:")
    for fragment in ("kspace data", "8×3×2", "encoding = 2D", "image size = 8×8", "sensitivity maps", "subsampling = (:, Vector{Int64}<3>)")
        @test occursin(fragment, text)
    end
    @test length(split(text, '\n')) == 6

    @test occursin("subsampling=(1:8, 2:2:8)", repr(CartesianAcquisitionInfo(; is3D = false, image_size = (8, 8), subsampling = (1:8, 2:2:8))))
    @test occursin("subsampling=Array{Bool}<8×8>", repr(CartesianAcquisitionInfo(; is3D = false, image_size = (8, 8), subsampling = trues(8, 8))))

    # Items the constructors do not produce on their own are still summarized.
    @test Ristretto._subsample_item_to_str((1, :)) == "(1, :)"
    @test Ristretto._subsample_item_to_str([1 2; 3 4]) == "Array{Int64}<2×2>"
    @test Ristretto._subsample_item_to_str(0.5) == "?"

    noncart = NonCartesianAcquisitionInfo(
        nothing; trajectory = Float32.(radial_trajectory(16, 8)), image_size = (8, 8), dcf = ones(Float32, 16, 8),
    )
    text = sprint(show, MIME"text/plain"(), noncart)
    @test startswith(text, "NonCartesianAcquisitionInfo:")
    for fragment in ("trajectory = Array{Float32}<2×16×8>", "dcf = Array{Float32}<16×8>", "encoding = 2D", "image size = 8×8")
        @test occursin(fragment, text)
    end
end
