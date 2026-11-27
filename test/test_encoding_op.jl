@testitem "Fourier Operator" tags = [:encoding, :operators, :fourier] begin
    using Test
    using Ristretto
    using Ristretto: get_encoding_operator, get_fourier_operator, get_sensitivity_map_operator
    using FFTW
    using NamedDims

    @testset "Fourier Operator" begin
        ksp = rand(ComplexF32, 64, 64)
        wrapped_ksp = NamedDimsArray{(:kx, :ky)}(ksp)
        @testset "simple 2D" for threaded in (true, false), fft_planning in (:estimate, :measure)
            ℱ = get_fourier_operator(ksp; is3D = false, threaded, fft_planning)
            img = ℱ' * ksp
            @test img ≈ fftshift(ifft(fftshift(ksp)))

            ℱ = get_fourier_operator(wrapped_ksp; threaded, fft_planning)
            @test ℱ isa Ristretto.NamedDimsOp
            img = ℱ' * wrapped_ksp
            @test unname(img) ≈ fftshift(ifft(fftshift(ksp)))
            @test dimnames(img) == (:x, :y)
        end

        ksp = rand(ComplexF32, 64, 64, 64)
        wrapped_ksp = NamedDimsArray{(:kx, :ky, :kz)}(ksp)
        @testset "simple 3D" for threaded in (true, false), fft_planning in (:estimate, :measure)
            ℱ = get_fourier_operator(ksp; is3D = true, threaded, fft_planning)
            img = ℱ' * ksp
            @test img ≈ fftshift(ifft(fftshift(ksp)))

            ℱ = get_fourier_operator(wrapped_ksp; threaded, fft_planning)
            @test ℱ isa Ristretto.NamedDimsOp
            img = ℱ' * wrapped_ksp
            @test unname(img) ≈ fftshift(ifft(fftshift(ksp)))
            @test dimnames(img) == (:x, :y, :z)
        end

        ksp = rand(ComplexF32, 64, 64, 8)
        wrapped_ksp = NamedDimsArray{(:kx, :ky, :z)}(ksp)
        @testset "multiplanar" for threaded in (true, false), fft_planning in (:estimate, :measure)
            ℱ = get_fourier_operator(ksp; is3D = false, threaded, fft_planning)
            img = ℱ' * ksp
            @test img ≈ fftshift(ifft(fftshift(ksp, (1, 2)), (1, 2)), (1, 2))

            ℱ = get_fourier_operator(wrapped_ksp; threaded, fft_planning)
            @test ℱ isa Ristretto.NamedDimsOp
            img = ℱ' * wrapped_ksp
            @test unname(img) ≈ fftshift(ifft(fftshift(ksp, (1, 2)), (1, 2)), (1, 2))
            @test dimnames(img) == (:x, :y, :z)
        end
    end
end

@testitem "AcquisitionInfo API" tags = [:encoding, :operators, :acquisition_info] begin
    using Test
    using Ristretto
    using Ristretto: get_encoding_operator, get_fourier_operator, get_sensitivity_map_operator
    using FFTW
    using NamedDims

    @testset "AcquisitionInfo API" begin
        ksp = rand(ComplexF32, 32, 32)
        info = Ristretto.AcquisitionInfo(ksp; is3D = false)
        @testset "2D Array fully-sampled" for threaded in (true, false), fft_planning in (:estimate, :measure)
            ℱ = get_fourier_operator(info; threaded, fft_planning)
            img = ℱ' * ksp
            @test img ≈ fftshift(ifft(fftshift(ksp)))
            𝒜 = get_encoding_operator(info; threaded, fft_planning)
            @test 𝒜' * ksp ≈ fftshift(ifft(fftshift(ksp)))
            @test 𝒜 * img ≈ ksp
        end

        ksp = rand(ComplexF32, 32, 32, 4)
        smaps = rand(ComplexF32, 32, 32, 4)
        wrapped_ksp = NamedDimsArray{(:kx, :ky, :coil)}(ksp)
        wrapped_smaps = NamedDimsArray{(:x, :y, :coil)}(smaps)
        info = Ristretto.AcquisitionInfo(wrapped_ksp; sensitivity_maps = wrapped_smaps)
        @testset "2D NamedDims with smaps" for threaded in (true, false), fft_planning in (:estimate, :measure)
            𝒜 = get_encoding_operator(info; threaded, fft_planning)
            img = 𝒜' * wrapped_ksp
            @test unname(img) ≈ unname(dropdims(sum(conj.(wrapped_smaps) .* fftshift(ifft(fftshift(ksp, (1, 2)), (1, 2)), (1, 2)), dims = :coil), dims = :coil))
            @test dimnames(img) == (:x, :y)
            ksp2 = 𝒜 * img
            @test unname(ksp2) ≈ unname(fftshift(fft(ifftshift(reshape(img, 32, 32, 1) .* wrapped_smaps, (1, 2)), (1, 2)), (1, 2)))
            @test dimnames(ksp2) == (:kx, :ky, :coil)
        end

        full_ksp = rand(ComplexF32, 32, 32)
        mask = rand(Bool, 32, 32)
        subs_ksp = full_ksp[mask]
        info = Ristretto.AcquisitionInfo(subs_ksp; image_size = (32, 32), subsampling = mask)
        @testset "2D Array subsampled mask" for threaded in (true, false), fft_planning in (:estimate, :measure)
            𝒜 = get_encoding_operator(info; threaded, fft_planning)
            img = 𝒜' * subs_ksp
            masked_ksp = similar(full_ksp)
            masked_ksp .= 0
            masked_ksp[mask] .= subs_ksp
            @test img ≈ fftshift(ifft(fftshift(masked_ksp)))
            @test 𝒜 * img ≈ fftshift(fft(ifftshift(img)))[mask]
        end
    end
end

@testitem "NFFT operating point (S6)" tags = [:encoding, :operators, :nfft] begin
    using Test
    using Ristretto
    using Ristretto: get_encoding_operator, get_fourier_operator, get_sensitivity_map_operator, NonCartesianAcquisitionInfo
    using Ristretto.NFFTOperators: NFFTOp
    import Ristretto: NFFTOperators
    using LinearAlgebra, Random

    Random.seed!(0)
    image_size = (32, 32)
    n_samples = 300
    traj = rand(2, n_samples) .- 0.5
    ksp = rand(ComplexF64, n_samples)
    x = rand(ComplexF64, image_size)

    @testset "defaults are unchanged" begin
        op_no_kwargs = get_fourier_operator(ksp, image_size, traj)
        op_explicit_nothing = get_fourier_operator(
            ksp, image_size, traj; m = nothing, sigma = nothing, precompute = nothing
        )
        @test op_no_kwargs * x ≈ op_explicit_nothing * x
    end

    @testset "operating point is actually forwarded" begin
        op_default = get_fourier_operator(ksp, image_size, traj)
        # Wider kernel, coarser grid: differs from the default in every forwarded keyword.
        op_other = get_fourier_operator(
            ksp, image_size, traj; m = 4, sigma = 1.25, precompute = NFFTOperators.NFFT.TENSOR
        )
        @test op_default.plan.params.m != op_other.plan.params.m
        @test op_default.plan.params.σ != op_other.plan.params.σ

        # Not identical (different gridding kernel/oversampling), but not a different
        # transform either -- both approximate the same NDFT, so the two land close together
        # on a small, well-conditioned trajectory like this one.
        y_default = op_default * x
        y_other = op_other * x
        @test y_default ≈ y_other rtol = 1.0e-2
    end

    @testset "get_encoding_operator forwards the same keywords" begin
        info = NonCartesianAcquisitionInfo(
            ksp; trajectory = traj, image_size,
        )
        𝒜_default = get_encoding_operator(info)
        𝒜_other = get_encoding_operator(info; m = 4, sigma = 1.25, precompute = NFFTOperators.NFFT.TENSOR)
        @test 𝒜_default.plan.params.m != 𝒜_other.plan.params.m
        @test (𝒜_default * x) ≈ (𝒜_other * x) rtol = 1.0e-2
    end
end

@testitem "Sensitivity Map Operator" tags = [:encoding, :operators, :sensitivity_maps] begin
    using Test
    using Ristretto
    using Ristretto: get_encoding_operator, get_fourier_operator, get_sensitivity_map_operator
    using Ristretto.AbstractOperators
    using NamedDims

    @testset "Sensitivity Map Operator" begin
        @testset "2D sensitivity maps" for threaded in (true, false)
            img = rand(ComplexF32, 64, 64)
            smaps = rand(ComplexF32, 64, 64, 8)
            wrapped_smaps = NamedDimsArray{(:x, :y, :coil)}(smaps)

            𝒮 = get_sensitivity_map_operator(smaps; is3D = false, threaded)
            @test 𝒮 isa Compose
            img2 = 𝒮 * img
            @test img2 ≈ reshape(img, 64, 64, 1) .* smaps
            img3 = 𝒮' * img2
            @test img3 ≈ dropdims(sum(conj.(smaps) .* img2, dims = 3), dims = 3)

            𝒮 = get_sensitivity_map_operator(wrapped_smaps; threaded)
            @test 𝒮 isa Ristretto.NamedDimsOp
            img2 = 𝒮 * img
            @test unname(img2) ≈ unname(reshape(img, 64, 64, 1) .* wrapped_smaps)
            @test dimnames(img2) == (:x, :y, :coil)
            img3 = 𝒮' * img2
            @test unname(img3) ≈ unname(dropdims(sum(conj.(wrapped_smaps) .* img2, dims = :coil), dims = :coil))
            @test dimnames(img3) == (:x, :y)
        end

        @testset "3D sensitivity maps" for threaded in (true, false)
            img = rand(ComplexF32, 64, 64, 64)
            smaps = rand(ComplexF32, 64, 64, 64, 8)
            wrapped_smaps = NamedDimsArray{(:x, :y, :z, :coil)}(smaps)

            𝒮 = get_sensitivity_map_operator(smaps; is3D = true, threaded)
            @test 𝒮 isa Compose
            img2 = 𝒮 * img
            @test img2 ≈ reshape(img, 64, 64, 64, 1) .* smaps
            img3 = 𝒮' * img2
            @test img3 ≈ dropdims(sum(conj.(smaps) .* img2, dims = 4), dims = 4)

            𝒮 = get_sensitivity_map_operator(wrapped_smaps; threaded)
            @test 𝒮 isa Ristretto.NamedDimsOp
            img2 = 𝒮 * img
            @test unname(img2) ≈ unname(reshape(img, 64, 64, 64, 1) .* wrapped_smaps)
            @test dimnames(img2) == (:x, :y, :z, :coil)
            img3 = 𝒮' * img2
            @test unname(img3) ≈ unname(dropdims(sum(conj.(wrapped_smaps) .* img2, dims = :coil), dims = :coil))
            @test dimnames(img3) == (:x, :y, :z)
        end
    end
end

@testitem "Full Encoding Operator" tags = [:encoding, :operators, :nfft] begin
    using Test
    using Ristretto
    using Ristretto: get_encoding_operator, get_fourier_operator, get_sensitivity_map_operator, NonCartesianAcquisitionInfo
    using FFTW
    using NamedDims

    @testset "Full Encoding Operator" begin
        @testset "2D Cartesian" begin
            ksp = rand(ComplexF32, 64, 64)
            ℱ = get_encoding_operator(ksp; is3D = false)
            img = ℱ' * ksp
            @test img ≈ fftshift(ifft(fftshift(ksp)))
            ksp2 = ℱ * img
            @test ksp2 ≈ ksp

            wrapped_ksp = NamedDimsArray{(:kx, :ky)}(ksp)
            ℱ = get_encoding_operator(wrapped_ksp)
            img2 = ℱ' * wrapped_ksp
            @test unname(img2) ≈ fftshift(ifft(fftshift(ksp)))
            @test dimnames(img2) == (:x, :y)
            wrapped_ksp2 = ℱ * img2
            @test unname(wrapped_ksp2) ≈ unname(wrapped_ksp)
            @test dimnames(wrapped_ksp2) == (:kx, :ky)
        end

        @testset "2D Cartesian batched" begin
            ksp = rand(ComplexF32, 64, 64, 10)
            ℱ = get_encoding_operator(ksp; is3D = false)
            img = ℱ' * ksp
            @test img ≈ fftshift(ifft(fftshift(ksp, (1, 2)), (1, 2)), (1, 2))
            ksp2 = ℱ * img
            @test ksp2 ≈ ksp

            wrapped_ksp = NamedDimsArray{(:kx, :ky, :batch)}(ksp)
            ℱ = get_encoding_operator(wrapped_ksp)
            img2 = ℱ' * wrapped_ksp
            @test unname(img2) ≈ fftshift(ifft(fftshift(ksp, (1, 2)), (1, 2)), (1, 2))
            @test dimnames(img2) == (:x, :y, :batch)
            wrapped_ksp2 = ℱ * img2
            @test unname(wrapped_ksp2) ≈ unname(wrapped_ksp)
            @test dimnames(wrapped_ksp2) == (:kx, :ky, :batch)
        end

        @testset "2D Cartesian PI" begin
            ksp = rand(ComplexF32, 64, 64, 8)
            smaps = rand(ComplexF32, 64, 64, 8)
            ℱ = get_encoding_operator(ksp; is3D = false, sensitivity_maps = smaps)
            img = ℱ' * ksp
            @test img ≈ dropdims(sum(conj.(smaps) .* fftshift(ifft(fftshift(ksp, (1, 2)), (1, 2)), (1, 2)), dims = 3), dims = 3)
            ksp2 = ℱ * img
            @test ksp2 ≈ fftshift(fft(ifftshift(reshape(img, 64, 64, 1) .* smaps, (1, 2)), (1, 2)), (1, 2))

            wrapped_ksp = NamedDimsArray{(:kx, :ky, :coil)}(ksp)
            wrapped_smaps = NamedDimsArray{(:x, :y, :coil)}(smaps)
            ℱ = get_encoding_operator(wrapped_ksp; sensitivity_maps = wrapped_smaps)
            img2 = ℱ' * wrapped_ksp
            @test unname(img2) ≈ unname(dropdims(sum(conj.(wrapped_smaps) .* fftshift(ifft(fftshift(ksp, (1, 2)), (1, 2)), (1, 2)), dims = :coil), dims = :coil))
            @test dimnames(img2) == (:x, :y)
            wrapped_ksp2 = ℱ * img2
            @test unname(wrapped_ksp2) ≈ unname(fftshift(fft(ifftshift(reshape(img2, 64, 64, 1) .* wrapped_smaps, (1, 2)), (1, 2)), (1, 2)))
            @test dimnames(wrapped_ksp2) == (:kx, :ky, :coil)
        end

        @testset "Multiplanar Cartesian PI" begin
            ksp = rand(ComplexF32, 64, 64, 8, 10)
            smaps = rand(ComplexF32, 64, 64, 8)
            ℱ = get_encoding_operator(ksp; is3D = false, sensitivity_maps = smaps)
            img = ℱ' * ksp
            @test img ≈ dropdims(sum(conj.(smaps) .* fftshift(ifft(fftshift(ksp, (1, 2)), (1, 2)), (1, 2)), dims = 3), dims = 3)
            ksp2 = ℱ * img
            @test ksp2 ≈ fftshift(fft(ifftshift(reshape(img, 64, 64, 1, 10) .* smaps, (1, 2)), (1, 2)), (1, 2))

            wrapped_ksp = NamedDimsArray{(:kx, :ky, :coil, :z)}(ksp)
            @test dimnames(wrapped_ksp) == (:kx, :ky, :coil, :z)
        end

        @testset "Dynamic 2D Cartesian PI" begin
            # The sensitivity operator has no :coil axis on the image side, so it must be composed
            # at the right batch-dimension offset for the trailing batch dimension to survive.
            ksp = rand(ComplexF32, 64, 64, 8, 10)
            smaps = rand(ComplexF32, 64, 64, 8)
            wrapped_ksp = NamedDimsArray{(:kx, :ky, :coil, :t)}(ksp)
            wrapped_smaps = NamedDimsArray{(:x, :y, :coil)}(smaps)
            ℱ = get_encoding_operator(wrapped_ksp; sensitivity_maps = wrapped_smaps)
            img = ℱ' * wrapped_ksp
            @test unname(img) ≈
                dropdims(sum(conj.(smaps) .* fftshift(ifft(fftshift(ksp, (1, 2)), (1, 2)), (1, 2)), dims = 3), dims = 3)
            @test dimnames(img) == (:x, :y, :t)
            ksp2 = ℱ * img
            @test unname(ksp2) ≈
                fftshift(fft(ifftshift(reshape(unname(img), 64, 64, 1, 10) .* smaps, (1, 2)), (1, 2)), (1, 2))
            @test dimnames(ksp2) == (:kx, :ky, :coil, :t)
        end

        @testset "Dynamic 2D Cartesian PI (plain arrays)" begin
            # The same batch-dimension offset, on the un-named branch of `_compose_with_sensitivity`.
            ksp = rand(ComplexF32, 64, 64, 8, 10)
            smaps = rand(ComplexF32, 64, 64, 8)
            ℱ = get_encoding_operator(ksp; is3D = false, sensitivity_maps = smaps)
            @test size(ℱ, 2) == (64, 64, 10)
            img = ℱ' * ksp
            @test size(img) == (64, 64, 10)
            @test img ≈
                dropdims(sum(conj.(smaps) .* fftshift(ifft(fftshift(ksp, (1, 2)), (1, 2)), (1, 2)), dims = 3), dims = 3)
            ksp2 = ℱ * img
            @test ksp2 ≈ fftshift(fft(ifftshift(reshape(img, 64, 64, 1, 10) .* smaps, (1, 2)), (1, 2)), (1, 2))
        end

        @testset "Dynamic 2D Cartesian PI with a shared 3D map" begin
            # A single 3D sensitivity map (:x, :y, :coil, :z) shared across time frames of a
            # multi-slice + time acquisition: :z is a batch dim of the map itself, on top of the
            # acquisition's own :t batch dim.
            ksp = rand(ComplexF32, 64, 64, 8, 5, 10)
            smaps = rand(ComplexF32, 64, 64, 8, 5)
            wrapped_ksp = NamedDimsArray{(:kx, :ky, :coil, :z, :t)}(ksp)
            wrapped_smaps = NamedDimsArray{(:x, :y, :coil, :z)}(smaps)
            ℱ = get_encoding_operator(wrapped_ksp; sensitivity_maps = wrapped_smaps)
            img = ℱ' * wrapped_ksp
            @test dimnames(img) == (:x, :y, :z, :t)
            @test size(img) == (64, 64, 5, 10)
            ksp2 = ℱ * img
            @test dimnames(ksp2) == (:kx, :ky, :coil, :z, :t)
            @test size(ksp2) == size(ksp)
            # Slice-by-slice, this must agree with the plain 2D-multislice (no time) case.
            for t in 1:10
                ℱ_slice = get_encoding_operator(
                    NamedDimsArray{(:kx, :ky, :coil, :z)}(ksp[:, :, :, :, t]);
                    sensitivity_maps = wrapped_smaps,
                )
                @test unname(ℱ_slice' * ksp[:, :, :, :, t]) ≈ unname(img[:, :, :, t])
            end
        end

        @testset "3D Cartesian PI" begin
            ksp = rand(ComplexF32, 64, 64, 64, 8)
            smaps = rand(ComplexF32, 64, 64, 64, 8)
            ℱ = get_encoding_operator(ksp; is3D = true, sensitivity_maps = smaps)
            img = ℱ' * ksp
            @test img ≈ dropdims(sum(conj.(smaps) .* fftshift(ifft(fftshift(ksp, (1, 2, 3)), (1, 2, 3)), (1, 2, 3)), dims = 4), dims = 4)
            ksp2 = ℱ * img
            @test ksp2 ≈ fftshift(fft(ifftshift(reshape(img, 64, 64, 64, 1) .* smaps, (1, 2, 3)), (1, 2, 3)), (1, 2, 3))

            wrapped_ksp = NamedDimsArray{(:kx, :ky, :kz, :coil)}(ksp)
            wrapped_smaps = NamedDimsArray{(:x, :y, :z, :coil)}(smaps)
            ℱ = get_encoding_operator(wrapped_ksp; sensitivity_maps = wrapped_smaps)
            img2 = ℱ' * wrapped_ksp
            @test unname(img2) ≈ dropdims(sum(conj.(smaps) .* fftshift(ifft(fftshift(ksp, (1, 2, 3)), (1, 2, 3)), (1, 2, 3)), dims = 4), dims = 4)
            @test dimnames(img2) == (:x, :y, :z)
            wrapped_ksp2 = ℱ * img2
            @test unname(wrapped_ksp2) ≈ unname(fftshift(fft(ifftshift(reshape(img2, 64, 64, 64, 1) .* smaps, (1, 2, 3)), (1, 2, 3)), (1, 2, 3)))
            @test dimnames(wrapped_ksp2) == (:kx, :ky, :kz, :coil)
        end

        @testset "2D Cartesian undersampling with mask" begin
            ksp = rand(ComplexF32, 64, 64)
            mask = rand(Bool, 64, 64)
            ksp_subsampled = ksp[mask]
            ℱ = get_encoding_operator(ksp_subsampled; is3D = false, subsampling = mask)
            img = ℱ' * ksp_subsampled
            temp = zeros(ComplexF32, 64, 64)
            temp[mask] .= ksp_subsampled
            @test img ≈ fftshift(ifft(fftshift(temp, (1, 2)), (1, 2)), (1, 2))
            ksp2 = ℱ * img
            @test ksp2 ≈ ksp_subsampled

            wrapped_ksp_subsampled = NamedDimsArray{(:kxy,)}(ksp_subsampled)
            ℱ = get_encoding_operator(wrapped_ksp_subsampled; subsampling = mask)
            img2 = ℱ' * wrapped_ksp_subsampled
            temp .= 0
            temp[mask] .= wrapped_ksp_subsampled
            @test unname(img2) ≈ fftshift(ifft(fftshift(temp, (1, 2)), (1, 2)), (1, 2))
            @test dimnames(img2) == (:x, :y)
            wrapped_ksp2 = ℱ * img2
            @test unname(wrapped_ksp2) ≈ unname(wrapped_ksp_subsampled)
            @test dimnames(wrapped_ksp2) == (:kxy,)
        end

        @testset "2D Cartesian undersampling with colon + linear indices" begin
            ksp = rand(ComplexF32, 64, 64)
            idx = 1:5:64
            ksp_subsampled = fftshift(ksp, (1, 2))[:, idx]
            ℱ = get_encoding_operator(ksp_subsampled; is3D = false, image_size = (64, 64), subsampling = (:, idx))
            img = ℱ' * ksp_subsampled
            temp = zeros(ComplexF32, 64, 64)
            temp[:, idx] .= ksp_subsampled
            @test img ≈ fftshift(ifft(fftshift(temp, (1, 2)), (1, 2)), (1, 2))
            ksp2 = ℱ * img
            @test ksp2 ≈ ksp_subsampled

            wrapped_ksp_subsampled = NamedDimsArray{(:kx, :ky)}(ksp_subsampled)
            ℱ = get_encoding_operator(wrapped_ksp_subsampled; image_size = (64, 64), subsampling = (:, idx))
            img2 = ℱ' * wrapped_ksp_subsampled
            temp .= 0
            temp[:, idx] .= wrapped_ksp_subsampled
            @test unname(img2) ≈ fftshift(ifft(fftshift(temp, (1, 2)), (1, 2)), (1, 2))
            @test dimnames(img2) == (:x, :y)
            wrapped_ksp2 = ℱ * img2
            @test unname(wrapped_ksp2) ≈ unname(wrapped_ksp_subsampled)
            @test dimnames(wrapped_ksp2) == (:kx, :ky)
        end

        @testset "2D Cartesian PI undersampling with linear indices + 1D-mask" begin
            ksp = rand(ComplexF32, 64, 64, 8)
            smaps = rand(ComplexF32, 64, 64, 8)
            idx = 1:5:64
            mask = rand(Bool, 64)
            ksp_subsampled = fftshift(ksp, (1, 2))[idx, mask, :]
            ℱ = get_encoding_operator(ksp_subsampled; is3D = false, image_size = (64, 64), sensitivity_maps = smaps, subsampling = (idx, mask))
            img = ℱ' * ksp_subsampled
            temp = zero(ksp)
            temp[idx, mask, :] .= ksp_subsampled
            @test img ≈ dropdims(sum(conj.(smaps) .* fftshift(ifft(fftshift(temp, (1, 2)), (1, 2)), (1, 2)), dims = 3), dims = 3)
            ksp2 = ℱ * img
            @test ksp2 ≈ fftshift(fft(ifftshift(reshape(img, 64, 64, 1) .* smaps, (1, 2)), (1, 2)), (1, 2))[idx, mask, :]

            wrapped_ksp_subsampled = NamedDimsArray{(:kx, :ky, :coil)}(ksp_subsampled)
            wrapped_smaps = NamedDimsArray{(:x, :y, :coil)}(smaps)
            ℱ = get_encoding_operator(wrapped_ksp_subsampled; image_size = (64, 64), sensitivity_maps = wrapped_smaps, subsampling = (idx, mask))
            img2 = ℱ' * wrapped_ksp_subsampled
            temp .= 0
            temp[idx, mask, :] .= wrapped_ksp_subsampled
            @test unname(img2) ≈ dropdims(sum(conj.(wrapped_smaps) .* fftshift(ifft(fftshift(temp, (1, 2)), (1, 2)), (1, 2)), dims = :coil), dims = :coil)
            @test dimnames(img2) == (:x, :y)
            wrapped_ksp2 = ℱ * img2
            @test unname(wrapped_ksp2) ≈ unname(fftshift(fft(ifftshift(reshape(img2, 64, 64, 1) .* wrapped_smaps, (1, 2)), (1, 2)), (1, 2))[idx, mask, :])
            @test dimnames(wrapped_ksp2) == (:kx, :ky, :coil)
        end

        @testset "3D Cartesian undersampling with mask" begin
            ksp = rand(ComplexF32, 64, 64, 64)
            mask = rand(Bool, 64, 64, 64)
            ksp_subsampled = fftshift(ksp, (1, 2, 3))[mask]
            ℱ = get_encoding_operator(ksp_subsampled; is3D = true, subsampling = (mask,))
            img = ℱ' * ksp_subsampled
            temp = zeros(ComplexF32, 64, 64, 64)
            temp[mask] .= ksp_subsampled
            @test img ≈ fftshift(ifft(fftshift(temp, (1, 2, 3)), (1, 2, 3)), (1, 2, 3))
            ksp2 = ℱ * img
            @test ksp2 ≈ ksp_subsampled

            wrapped_ksp_subsampled = NamedDimsArray{(:kxyz,)}(ksp_subsampled)
            ℱ = get_encoding_operator(wrapped_ksp_subsampled; subsampling = (mask,))
            img2 = ℱ' * wrapped_ksp_subsampled
            temp .= 0
            temp[mask] .= wrapped_ksp_subsampled
            @test unname(img2) ≈ fftshift(ifft(fftshift(temp, (1, 2, 3)), (1, 2, 3)), (1, 2, 3))
            @test dimnames(img2) == (:x, :y, :z)
            wrapped_ksp2 = ℱ * img2
            @test unname(wrapped_ksp2) ≈ wrapped_ksp_subsampled
            @test dimnames(wrapped_ksp2) == (:kxyz,)
        end

        @testset "3D Cartesian undersampling with colon + Cartesian indices" begin
            ksp = rand(ComplexF32, 64, 64, 64)
            idx = CartesianIndices((64, 64))[1:5:(64 * 64)]
            ksp_subsampled = fftshift(ksp, (1, 2, 3))[:, idx]
            ℱ = get_encoding_operator(ksp_subsampled; is3D = true, image_size = (64, 64, 64), subsampling = (:, idx))
            img = ℱ' * ksp_subsampled
            temp = zeros(ComplexF32, 64, 64, 64)
            temp[:, idx] .= ksp_subsampled
            @test img ≈ fftshift(ifft(fftshift(temp, (1, 2, 3)), (1, 2, 3)), (1, 2, 3))
            ksp2 = ℱ * img
            @test ksp2 ≈ ksp_subsampled

            wrapped_ksp_subsampled = NamedDimsArray{(:kx, :kyz)}(ksp_subsampled)
            ℱ = get_encoding_operator(wrapped_ksp_subsampled; image_size = (64, 64, 64), subsampling = (:, idx))
            img2 = ℱ' * wrapped_ksp_subsampled
            temp .= 0
            temp[:, idx] .= wrapped_ksp_subsampled
            @test unname(img2) ≈ fftshift(ifft(fftshift(temp, (1, 2, 3)), (1, 2, 3)), (1, 2, 3))
            @test dimnames(img2) == (:x, :y, :z)
            wrapped_ksp2 = ℱ * img2
            @test unname(wrapped_ksp2) ≈ unname(wrapped_ksp_subsampled)
            @test dimnames(wrapped_ksp2) == (:kx, :kyz)
        end

        @testset "Multiplanar Cartesian with different mask for each slice" begin
            ksp = rand(ComplexF32, 64, 64, 8, 10)
            masks = map(1:10) do _
                mask = zeros(Bool, 64, 64)
                while count(mask) != 100
                    mask[rand(1:64), rand(1:64)] = true
                end
                mask
            end
            ksp_subsampled = zeros(ComplexF32, 100, 8, 10)
            for slice in axes(ksp_subsampled, 3)
                ksp_subsampled[:, :, slice] .= ksp[masks[slice], :, slice]
            end

            ℱ = get_encoding_operator(ksp_subsampled; is3D = false, subsampling = masks)
            img = ℱ' * ksp_subsampled
            temp = zeros(ComplexF32, 64, 64, 8, 10)
            for slice in axes(temp, 4)
                temp[masks[slice], :, slice] .= ksp_subsampled[:, :, slice]
            end
            @test img ≈ fftshift(ifft(fftshift(temp, (1, 2)), (1, 2)), (1, 2))
            @test ℱ * img ≈ ksp_subsampled

            wrapped_ksp_subsampled = NamedDimsArray{(:kxy, :coil, :z)}(ksp_subsampled)
            ℱ = get_encoding_operator(wrapped_ksp_subsampled; subsampling = masks)
            img2 = ℱ' * wrapped_ksp_subsampled
            temp .= 0
            for slice in axes(temp, 4)
                temp[masks[slice], :, slice] .= wrapped_ksp_subsampled[:, :, slice]
            end
            @test unname(img2) ≈ fftshift(ifft(fftshift(temp, (1, 2)), (1, 2)), (1, 2))
            @test dimnames(img2) == (:x, :y, :coil, :z)
            wrapped_ksp2 = ℱ * img2
            @test unname(wrapped_ksp2) ≈ unname(wrapped_ksp_subsampled)
            @test dimnames(wrapped_ksp2) == (:kxy, :coil, :z)
        end

        @testset "2D non-Cartesian" begin
            img = rand(ComplexF32, 8, 8)
            trajectory = rand(Float32, 2, 16, 3) .- 0.5f0
            ksp = rand(ComplexF32, 16, 3)
            info = AcquisitionInfo(ksp; trajectory, image_size = (8, 8))
            @test info isa NonCartesianAcquisitionInfo

            𝒩 = get_encoding_operator(info; threaded = false)
            raw = Ristretto.NFFTOp((8, 8), trajectory; threaded = false)

            @test size(𝒩, 1) == size(ksp)
            @test size(𝒩, 2) == size(img)
            @test 𝒩 * img ≈ raw * img
            @test 𝒩' * ksp ≈ raw' * ksp
        end

        @testset "2D non-Cartesian with explicit DCF" begin
            img = rand(ComplexF32, 8, 8)
            trajectory = rand(Float32, 2, 10, 4) .- 0.5f0
            dcf = rand(Float32, 10, 4)
            ksp = rand(ComplexF32, 10, 4)
            info = AcquisitionInfo(ksp; trajectory, dcf, image_size = (8, 8))

            𝒩 = get_encoding_operator(info; threaded = false)
            raw = Ristretto.NFFTOp((8, 8), trajectory, dcf; threaded = false)

            @test 𝒩 * img ≈ raw * img
            @test 𝒩' * ksp ≈ raw' * ksp
        end

        @testset "2D non-Cartesian PI" begin
            img = rand(ComplexF32, 8, 8)
            trajectory = rand(Float32, 2, 12, 2) .- 0.5f0
            smaps = rand(ComplexF32, 8, 8, 3)
            ksp = zeros(ComplexF32, 12, 2, 3)
            info = AcquisitionInfo(ksp; trajectory, image_size = (8, 8), sensitivity_maps = smaps)

            𝒜 = get_encoding_operator(info; threaded = false)
            raw = Ristretto.NFFTOp((8, 8), trajectory; threaded = false)
            coil_imgs = reshape(img, 8, 8, 1) .* smaps
            expected = similar(ksp)
            for coil in axes(expected, 3)
                expected[:, :, coil] .= raw * view(coil_imgs, :, :, coil)
            end

            @test 𝒜 * img ≈ expected
            @test size(𝒜' * expected) == size(img)
        end

        @testset "2D non-Cartesian NamedDims" begin
            img = NamedDimsArray{(:x, :y)}(rand(ComplexF32, 8, 8))
            trajectory = NamedDimsArray{(:coord, :sample, :shot)}(rand(Float32, 2, 9, 5) .- 0.5f0)
            ksp = NamedDimsArray{(:sample, :shot)}(rand(ComplexF32, 9, 5))
            info = AcquisitionInfo(ksp; trajectory, image_size = (8, 8))

            𝒩 = get_encoding_operator(info; threaded = false)
            @test 𝒩 isa Ristretto.NamedDimsOp

            ksp2 = 𝒩 * img
            img2 = 𝒩' * ksp2

            @test dimnames(ksp2) == (:sample, :shot)
            @test dimnames(img2) == (:x, :y)
        end
    end
end

@testitem "simulate_acquisition NamedDims and real image" tags = [:encoding, :simulation] begin
    using Ristretto
    using Ristretto: get_encoding_operator, get_fourier_operator, get_sensitivity_map_operator
    using NamedDims

    @testset "NamedDims 2D image with smaps" begin
        nx, ny, nc = 16, 16, 2
        img = NamedDimsArray{(:x, :y)}(rand(ComplexF32, nx, ny))
        smaps = NamedDimsArray{(:x, :y, :coil)}(coil_sensitivities((nx, ny), nc))
        acq = AcquisitionInfo(is3D = false, sensitivity_maps = smaps)
        result = simulate_acquisition(img, acq; inverse_crime_check = false, keep_sensitivity_maps = true)
        @test result.kspace_data isa NamedDimsArray
        @test dimnames(result.kspace_data) == (:kx, :ky, :coil)
    end

    @testset "NamedDims 2D image no smaps" begin
        nx, ny = 16, 16
        img = NamedDimsArray{(:x, :y)}(rand(ComplexF32, nx, ny))
        acq = AcquisitionInfo(is3D = false, image_size = (nx, ny))
        result = simulate_acquisition(img, acq; inverse_crime_check = false, keep_sensitivity_maps = true)
        @test result.kspace_data isa NamedDimsArray
        @test dimnames(result.kspace_data) == (:kx, :ky)
    end

    @testset "NamedDims 3D image with smaps" begin
        nx, ny, nz, nc = 8, 8, 4, 2
        img = NamedDimsArray{(:x, :y, :z)}(rand(ComplexF32, nx, ny, nz))
        smaps = NamedDimsArray{(:x, :y, :z, :coil)}(coil_sensitivities((nx, ny, nz), nc))
        acq = AcquisitionInfo(is3D = true, sensitivity_maps = smaps)
        result = simulate_acquisition(img, acq; inverse_crime_check = false, keep_sensitivity_maps = true)
        @test result.kspace_data isa NamedDimsArray
        @test dimnames(result.kspace_data) == (:kx, :ky, :kz, :coil)
    end

    @testset "NamedDims 3D image no smaps" begin
        nx, ny, nz = 8, 8, 4
        img = NamedDimsArray{(:x, :y, :z)}(rand(ComplexF32, nx, ny, nz))
        acq = AcquisitionInfo(is3D = true, image_size = (nx, ny, nz))
        result = simulate_acquisition(img, acq; inverse_crime_check = false, keep_sensitivity_maps = true)
        @test result.kspace_data isa NamedDimsArray
        @test dimnames(result.kspace_data) == (:kx, :ky, :kz)
    end

    @testset "Real (non-complex) image input" begin
        nx, ny, nc = 16, 16, 2
        img = rand(Float32, nx, ny)
        smaps = ComplexF32.(coil_sensitivities((nx, ny), nc))
        acq = AcquisitionInfo(is3D = false, sensitivity_maps = smaps)
        result = simulate_acquisition(img, acq; inverse_crime_check = false, keep_sensitivity_maps = true)
        @test eltype(result.kspace_data) == ComplexF32
    end

    @testset "NamedDims 2D with subsampling" begin
        nx, ny, nc = 16, 16, 2
        img = NamedDimsArray{(:x, :y)}(rand(ComplexF32, nx, ny))
        mask = rand(Bool, nx, ny)
        smaps = NamedDimsArray{(:x, :y, :coil)}(coil_sensitivities((nx, ny), nc))
        acq = AcquisitionInfo(is3D = false, sensitivity_maps = smaps, subsampling = (mask,))
        result = simulate_acquisition(img, acq; inverse_crime_check = false, keep_sensitivity_maps = true)
        @test result.kspace_data isa NamedDimsArray
    end
end

@testitem "simulate_acquisition for NonCartesianAcquisitionInfo" tags = [:encoding, :simulation, :nfft] begin
    using Ristretto
    using Ristretto: get_encoding_operator, NonCartesianAcquisitionInfo
    using NamedDims
    using LinearAlgebra
    using Random

    Random.seed!(0)
    nx, ny, nc, nspokes, nread = 16, 16, 3, 8, 16
    x = rand(ComplexF32, nx, ny)
    angles = range(0, pi; length = nspokes + 1)[1:(end - 1)]
    r = range(-0.5f0, 0.5f0; length = nread)
    traj = zeros(Float32, 2, nread, nspokes)
    for (s, ang) in enumerate(angles), (i, rr) in enumerate(r)
        traj[1, i, s] = rr * cos(ang)
        traj[2, i, s] = rr * sin(ang)
    end
    smaps = coil_sensitivities((nx, ny), nc)

    @testset "matches building the encoding operator by hand" begin
        acq = NonCartesianAcquisitionInfo(nothing; trajectory = traj, image_size = (nx, ny), sensitivity_maps = smaps)
        result = simulate_acquisition(x, acq; inverse_crime_check = false, keep_sensitivity_maps = true)
        @test size(result.kspace_data) == (nread, nspokes, nc)

        placeholder = zeros(ComplexF32, nread, nspokes, nc)
        acq_manual = NonCartesianAcquisitionInfo(placeholder; trajectory = traj, image_size = (nx, ny), sensitivity_maps = smaps)
        y_manual = get_encoding_operator(acq_manual; fft_planning = :estimate) * x
        @test result.kspace_data == y_manual
    end

    @testset "no sensitivity maps" begin
        acq = NonCartesianAcquisitionInfo(nothing; trajectory = traj, image_size = (nx, ny))
        result = simulate_acquisition(x, acq; inverse_crime_check = false, keep_sensitivity_maps = true)
        @test size(result.kspace_data) == (nread, nspokes)
    end

    @testset "real image input is cast to complex" begin
        acq = NonCartesianAcquisitionInfo(nothing; trajectory = traj, image_size = (nx, ny))
        result = simulate_acquisition(real.(x), acq; inverse_crime_check = false, keep_sensitivity_maps = true)
        @test eltype(result.kspace_data) == ComplexF32
    end

    @testset "named image and trajectory with plain maps" begin
        # The simulated k-space is named; plain maps compose with the named Fourier operator by
        # taking the standard names.
        named_traj = NamedDimsArray{(:coord, :sample, :spoke)}(traj)
        plain = simulate_acquisition(
            NamedDimsArray{(:x, :y)}(x),
            NonCartesianAcquisitionInfo(nothing; trajectory = named_traj, image_size = (nx, ny), sensitivity_maps = smaps); inverse_crime_check = false, keep_sensitivity_maps = true
        )
        named = simulate_acquisition(
            NamedDimsArray{(:x, :y)}(x),
            NonCartesianAcquisitionInfo(
                nothing; trajectory = named_traj, image_size = (nx, ny),
                sensitivity_maps = NamedDimsArray{(:x, :y, :coil)}(smaps),
            ); inverse_crime_check = false, keep_sensitivity_maps = true
        )
        @test dimnames(plain.kspace_data) == (:sample, :spoke, :coil)
        @test parent(plain.kspace_data) ≈ parent(named.kspace_data)
        x_back = reconstruct(plain, DirectReconstruction(); verbosity = Silent())
        @test dimnames(x_back) == (:x, :y)
    end
end

@testitem "Fourier operator helpers match raw FFT (even and odd sizes)" tags = [:reconstruction, :encoding] begin
    using Ristretto: CartesianAcquisitionInfo
    using Test
    using Ristretto
    using Ristretto: get_encoding_operator, get_fourier_operator, get_sensitivity_map_operator
    using NamedDims
    using FFTW

    for (Nx, Ny, Nc) in ((32, 32, 3), (31, 33, 3))
        k = randn(ComplexF64, Nx, Ny, Nc)
        x = randn(ComplexF64, Nx, Ny, Nc)

        # _cartesian_fourier_op must be a consistent forward/adjoint pair matching the centered
        # transforms built from raw `fft` / `ifft` calls.
        acq = CartesianAcquisitionInfo(
            NamedDimsArray{(:kx, :ky, :coil)}(k); is3D = false, image_size = (Nx, Ny),
        )
        ℱ = Ristretto._cartesian_fourier_op(acq, k)
        @test ℱ' * (ℱ * x) ≈ x
        @test ℱ' * k ≈ fftshift(ifft(ifftshift(k, (1, 2)), (1, 2)), (1, 2))
        @test ℱ * x ≈ fftshift(fft(ifftshift(x, (1, 2)), (1, 2)), (1, 2))

        # _axis_dft_op: readout-only, k-space-side shift — exact on even and odd
        ro = Ristretto._axis_dft_op(k, (1,); kspace_shift = true)
        @test ro' * k ≈ ifft(ifftshift(k, 1), 1)
        @test ro * x ≈ fftshift(fft(x, 1), 1)

        # _axis_dft_op: no shift — exact on even and odd
        plain = Ristretto._axis_dft_op(x, (1, 2))
        @test plain * x ≈ fft(x, (1, 2))
        @test plain' * k ≈ ifft(k, (1, 2))
    end
end

@testitem "Cartesian Fourier operator matches an explicit DFT sum" tags = [:encoding] begin
    using Ristretto: get_fourier_operator
    using LinearAlgebra: norm

    # Centered axes follow the `fftshift` convention for every length: k-space index `p` holds
    # frequency `p - 1 - N ÷ 2` and image voxel `j` sits at `j - 1 - N ÷ 2`. Axes in FFT order
    # start at 0 instead.
    axis_dft(N, k_fft, x_fft) =
        [cispi(-2 * (k_fft ? p - 1 : p - 1 - N ÷ 2) * (x_fft ? j - 1 : j - 1 - N ÷ 2) / N) for p in 1:N, j in 1:N]
    function dft_matrix(sz, shifted_k, shifted_x)
        M = ones(ComplexF64, 1, 1)
        for d in reverse(eachindex(sz))
            M = kron(M, axis_dft(sz[d], d in shifted_k, d in shifted_x))
        end
        return M
    end

    cases = (
        ((16, 16), (), ()), ((15, 16), (), ()), ((15, 17), (), ()),
        ((15, 17), (1,), ()), ((15, 17), (), (2,)), ((15, 17), (1, 2), (1, 2)),
        ((7, 8, 9), (), ()), ((7, 8, 9), (2,), (1, 3)),
    )
    for (sz, shifted_k, shifted_x) in cases
        nbatch = 2
        x = randn(ComplexF64, sz..., nbatch)
        ℱ = get_fourier_operator(
            x; is3D = length(sz) == 3, shifted_kspace_dims = shifted_k, shifted_image_dims = shifted_x,
            fft_planning = :estimate,
        )
        D = dft_matrix(sz, shifted_k, shifted_x)
        apply(M, v) = reshape(M * reshape(v, :, nbatch), size(v))
        y = ℱ * x
        @test y ≈ apply(D, x)
        # BACKWARD normalization: the adjoint is the inverse, `D' / N`.
        @test ℱ' * y ≈ apply(D', y) ./ prod(sz)
        @test ℱ' * y ≈ x
    end
end

@testitem "named sensitivity maps with an unnamed acquisition" tags = [:encoding] begin
    using Ristretto
    using Ristretto: get_encoding_operator
    using NamedDims

    # An acquisition built without named k-space reports positional image dimensions. Named
    # sensitivity maps must not send that combination down the named-batch-dimension path.
    nx, ny, nc = 16, 16, 4
    maps = NamedDimsArray{(:x, :y, :coil)}(randn(ComplexF32, nx, ny, nc))
    mask = trues(ny)
    mask[2:2:end] .= false

    acq = AcquisitionInfo(
        nothing; is3D = false, image_size = (nx, ny), sensitivity_maps = maps, subsampling = (:, mask)
    )
    img = randn(ComplexF32, nx, ny)
    data = simulate_acquisition(img, acq; inverse_crime_check = false, keep_sensitivity_maps = true)
    @test size(data.kspace_data, 1) == nx

    𝒜 = get_encoding_operator(data)
    @test size(𝒜, 2) == (nx, ny)

    # The same acquisition with the maps unnamed must give the same forward data.
    acq_plain = AcquisitionInfo(
        nothing; is3D = false, image_size = (nx, ny),
        sensitivity_maps = unname(maps), subsampling = (:, mask)
    )
    data_plain = simulate_acquisition(img, acq_plain; inverse_crime_check = false, keep_sensitivity_maps = true)
    @test unname(data.kspace_data) ≈ unname(data_plain.kspace_data)
end

@testitem "threaded = false reaches every operator of the encoding chain" tags = [:encoding, :operators] begin
    using Test
    using Ristretto
    using Ristretto: get_encoding_operator, get_subsampling_operator, CartesianAcquisitionInfo
    using Random

    # The parts of an operator that would run threaded, read off its type: a batch loop, a
    # FastBroadcast kernel (`DiagOp{FastBroadcast.Threaded()}`), and the element-wise operators that carry a
    # threaded flag as a type parameter.
    threaded_parts(op) = unique(
        m.match for m in eachmatch(
                r"\w*MultiThreaded\w*|\w+\{FastBroadcast\.Threaded\(\)|(SignAlternation|NoOperatorBroadCast)\{\w+, \d+, \d+, true",
                string(typeof(op)),
            )
    )

    Random.seed!(0)
    # Large enough that the element-wise operators would thread if asked to.
    n, ncoils = 64, 4

    # 2D multislice: the subsampling operator is batched over coils and slices.
    mask2 = rand(Bool, n, n)
    ksp2 = randn(ComplexF32, count(mask2), ncoils, 3)
    smaps2 = randn(ComplexF32, n, n, ncoils, 3)
    acq2 = CartesianAcquisitionInfo(ksp2; is3D = false, image_size = (n, n), subsampling = mask2, sensitivity_maps = smaps2)

    # 3D, subsampled over ky-kz: the shifted DFT's sign alternations fold into the maps.
    mask3 = rand(Bool, n, n)
    ksp3 = randn(ComplexF32, n, count(mask3), ncoils)
    smaps3 = randn(ComplexF32, n, n, n, ncoils)
    acq3 = CartesianAcquisitionInfo(ksp3; is3D = true, image_size = (n, n, n), subsampling = (:, mask3), sensitivity_maps = smaps3)

    for acq in (acq2, acq3)
        @test isempty(threaded_parts(get_subsampling_operator(acq; threaded = false)))
        # With one thread even `threaded = true` builds a serial batch loop.
        Threads.nthreads() > 1 && @test !isempty(threaded_parts(get_subsampling_operator(acq)))
        A = get_encoding_operator(acq; threaded = false, fft_planning = :estimate)
        @test isempty(threaded_parts(A))
        x = randn(ComplexF32, size(A, 2))
        @test A * x ≈ get_encoding_operator(acq; threaded = true, fft_planning = :estimate) * x
    end
end

@testitem "operator norm of a named encoding operator with threaded = true" tags = [:encoding, :operators] begin
    using Test
    using Ristretto
    using Ristretto: AbstractOperators, get_encoding_operator, CartesianAcquisitionInfo
    using NamedDims
    using Random

    # On the host the norm iteration runs on named arrays; FastBroadcast's threaded path
    # cannot slice a `NamedDimsStyle` broadcast, so the iteration must stay serial there even
    # when `threaded = true` is asked for. Several calls, because a failing chunked broadcast
    # throws only while Polyester splits the work.
    Random.seed!(0)
    n, ncoils, nechoes = 64, 4, 3
    mask = rand(Bool, n, n)
    ksp = NamedDimsArray{(:kxy, :coil, :echo)}(zeros(ComplexF32, count(mask), ncoils, nechoes))
    smaps = NamedDimsArray{(:x, :y, :coil)}(randn(ComplexF32, n, n, ncoils))
    acq = CartesianAcquisitionInfo(ksp; is3D = false, image_size = (n, n), subsampling = mask, sensitivity_maps = smaps)
    A = get_encoding_operator(acq; fft_planning = :estimate)
    ref = AbstractOperators.estimate_opnorm(Ristretto.unname(A); threaded = false)
    for _ in 1:3
        @test AbstractOperators.estimate_opnorm(A; threaded = true) ≈ ref rtol = 1.0e-3
    end
end

@testitem "frame-batched coil-fused encoding operator matches the chain" tags = [:encoding, :operators] begin
    using Test
    using Ristretto
    using Ristretto: get_encoding_operator, CartesianAcquisitionInfo, NamedDimsOp
    using Ristretto.AbstractOperators: get_normal_op
    using NamedDims
    using Random

    # A cine with its own ky mask per frame and maps shared by every frame. With threads the
    # default build batches one coil-fused operator per frame; it must agree with the generic
    # chain, which a serial build (`threaded = false`) always takes.
    Random.seed!(0)
    n, nc, nt, ns = 32, 4, 5, 12
    subs = [
        (
            :, begin
                m = falses(n); m[randperm(n)[1:ns]] .= true; m
            end,
        ) for _ in 1:nt
    ]
    smaps = randn(ComplexF32, n, n, nc)
    ksp = randn(ComplexF32, n, ns, nc, nt)
    acq = CartesianAcquisitionInfo(ksp; is3D = false, image_size = (n, n), subsampling = subs, sensitivity_maps = smaps)
    A = get_encoding_operator(acq)
    chain = get_encoding_operator(acq; threaded = false, fft_planning = :estimate)
    Threads.nthreads() > 1 && @test occursin("SpreadingBatchOp", string(nameof(typeof(A))))
    x = randn(ComplexF32, size(A, 2))
    y = randn(ComplexF32, size(A, 1))
    @test A * x ≈ chain * x
    @test A' * y ≈ chain' * y
    @test get_normal_op(A) * x ≈ get_normal_op(chain) * x

    # Named k-space keeps its dimension names through the batch over frames.
    acq_named = CartesianAcquisitionInfo(
        NamedDimsArray{(:kx, :ky, :coil, :time)}(ksp); is3D = false, image_size = (n, n),
        subsampling = subs, sensitivity_maps = NamedDimsArray{(:x, :y, :coil)}(smaps)
    )
    A_named = get_encoding_operator(acq_named)
    @test A_named isa NamedDimsOp
    @test unname(A_named * NamedDimsArray{(:x, :y, :time)}(x)) ≈ chain * x

    # As many coils as frames: the per-frame masks belong to the frame axis, not the coil axis
    # of the same length, on both the coil-fused and the generic build.
    smaps_nt = randn(ComplexF32, n, n, nt)
    ksp_nt = randn(ComplexF32, n, ns, nt, nt)
    acq_nt = CartesianAcquisitionInfo(ksp_nt; is3D = false, image_size = (n, n), subsampling = subs, sensitivity_maps = smaps_nt)
    per_frame = map(1:nt) do t
        frame = CartesianAcquisitionInfo(ksp_nt[:, :, :, t]; is3D = false, image_size = (n, n), subsampling = subs[t], sensitivity_maps = smaps_nt)
        get_encoding_operator(frame; threaded = false, fft_planning = :estimate)
    end
    y_nt = randn(ComplexF32, n, ns, nt, nt)
    expected_forward = stack(t -> per_frame[t] * x[:, :, t], 1:nt)
    expected_adjoint = stack(t -> per_frame[t]' * y_nt[:, :, :, t], 1:nt)
    for threaded in (true, false)
        A_nt = get_encoding_operator(acq_nt; threaded, fft_planning = :estimate)
        @test A_nt * x ≈ expected_forward
        @test A_nt' * y_nt ≈ expected_adjoint
    end

    # One mask per slice with frames after the slice axis: the specs span a middle k-space axis.
    nz, nf = 5, 3
    subs_z = [
        (
            :, begin
                m = falses(n); m[randperm(n)[1:ns]] .= true; m
            end,
        ) for _ in 1:nz
    ]
    ksp_z = randn(ComplexF32, n, ns, nc, nz, nf)
    acq_z = CartesianAcquisitionInfo(ksp_z; is3D = false, image_size = (n, n), subsampling = subs_z, sensitivity_maps = smaps)
    x_z = randn(ComplexF32, n, n, nz, nf)
    expected_z = similar(ksp_z)
    for z in 1:nz, t in 1:nf
        frame = CartesianAcquisitionInfo(ksp_z[:, :, :, z, t]; is3D = false, image_size = (n, n), subsampling = subs_z[z], sensitivity_maps = smaps)
        expected_z[:, :, :, z, t] = get_encoding_operator(frame; threaded = false, fft_planning = :estimate) * x_z[:, :, z, t]
    end
    for threaded in (true, false)
        A_z = get_encoding_operator(acq_z; threaded, fft_planning = :estimate)
        @test A_z * x_z ≈ expected_z
    end
end

@testitem "device encoding operator batches maps and masks over frames" tags = [:encoding, :operators, :gpu] setup = [GpuEnvSetup, GpuHelpers] begin
    using Test
    using Ristretto
    using Ristretto: get_encoding_operator, CartesianAcquisitionInfo
    using Ristretto.AbstractOperators: get_normal_op
    using NamedDims
    using Random

    # Maps shared by every frame, and a ky mask per frame or one for all of them: on a device
    # each is one operator over the whole batch rather than one per frame.
    Random.seed!(1)
    n, nc, nt, ns = 32, 4, 5, 12
    mask() = (m = falses(n); m[randperm(n)[1:ns]] .= true; m)
    smaps = randn(ComplexF32, n, n, nc)
    ksp = randn(ComplexF32, n, ns, nc, nt)
    x = randn(ComplexF32, n, n, nt)
    y = randn(ComplexF32, n, ns, nc, nt)
    apply(a, x, y) = (A = get_encoding_operator(a); (A * x, A' * y, get_normal_op(A) * x))
    for subsampling in ([(:, mask()) for _ in 1:nt], (:, mask()))
        acq = CartesianAcquisitionInfo(ksp; is3D = false, image_size = (n, n), subsampling, sensitivity_maps = smaps)
        test_on_devices(apply, acq, x, y)
        acq_named = CartesianAcquisitionInfo(
            NamedDimsArray{(:kx, :ky, :coil, :time)}(ksp); is3D = false, image_size = (n, n),
            subsampling, sensitivity_maps = NamedDimsArray{(:x, :y, :coil)}(smaps)
        )
        test_on_devices(acq_named, x, y) do a, x, y
            A = get_encoding_operator(a)
            return unname(A * NamedDimsArray{(:x, :y, :time)}(x))
        end
    end
end

@testitem "3D subsampling by linear ky–kz indices" tags = [:encoding, :gpu] setup = [GpuEnvSetup, GpuHelpers] begin
    using Ristretto: get_subsampling_operator

    # `(:, v)` with `v` a linear index into the ky–kz plane: the gather must take the samples that
    # index names in every coil, and per-frame specs must do so frame by frame.
    nx, ny, nz, nc = 8, 6, 4, 3
    img_size = (nx, ny, nz)
    v = [1, 5, 9, 13, 20, 24]
    full = rand(ComplexF32, nx, ny, nz, nc)
    y = reshape(full, nx, ny * nz, nc)[:, v, :]
    # The size and spec are captured in `let` rather than read as globals: inferring a call on
    # untyped globals here hits an internal error of the Julia 1.13 compiler.
    gather, scatter = let s = img_size, spec = (:, v)
        (full, y) -> get_subsampling_operator(y, s, spec; threaded = false) * full,
            y -> get_subsampling_operator(y, s, spec; threaded = false)' * y
    end
    @test gather(full, y) == y
    @test reshape(scatter(y), nx, ny * nz, nc)[:, v, :] == y
    test_on_devices(gather, full, y; backends = all_backends())
    test_on_devices(scatter, y; backends = all_backends())

    v2 = [2, 5, 9, 13, 20, 23]
    full5 = rand(ComplexF32, nx, ny, nz, nc, 2)
    specs = [(:, v), (:, v2)]
    y5 = stack([reshape(full5[:, :, :, :, f], nx, ny * nz, nc)[:, idx, :] for (f, idx) in enumerate((v, v2))])
    gather5 = let s = img_size, specs = specs
        (full, y) -> get_subsampling_operator(y, s, specs; threaded = false) * full
    end
    @test gather5(full5, y5) == y5
    test_on_devices(gather5, full5, y5; backends = all_backends())
end

@testitem "operator layer rejects inconsistent input" tags = [:encoding, :operators] begin
    using Ristretto
    using Ristretto: AbstractOperators, NamedDimsOp
    using Ristretto.AbstractOperators: Eye

    A = NamedDimsOp{(:a,), (:a,)}(Eye(Float64, (4,)))
    B = NamedDimsOp{(:b,), (:b,)}(Eye(Float64, (4,)))
    @test_throws DimensionMismatch AbstractOperators.combine(A, B)
    @test_throws "the domain dimensions (:a,) of the left operator" AbstractOperators.combine(A, B)
    # Composing relabels nothing: every `*` checks the names it joins.
    @test_throws "the domain dimensions (:a,) of the left operator" A * B
    @test_throws DimensionMismatch A' * B
    @test_throws DimensionMismatch A * B'
    @test_throws DimensionMismatch A' * B'
    @test (A * A) isa NamedDimsOp

    # One pattern per frame: the frames must agree on the image size and on how many
    # dimensions they subsample.
    @test_throws "the subsampling masks imply different image sizes" Ristretto._get_img_size_from_subsampling(
        [trues(8, 8), trues(8, 6)], nothing
    )
    @test_throws "the subsampling patterns cover different numbers of dimensions" Ristretto._get_subsampled_dims_count(
        [trues(8, 8), (:, trues(8))]
    )
end

@testitem "subsampling specs: bare masks and integer index types" tags = [:encoding, :simulation] begin
    using Test
    using Ristretto
    using Ristretto: get_encoding_operator, get_subsampling_operator, get_subsampled_fourier_operator, CartesianAcquisitionInfo
    using NamedDims
    using Random

    # The `get_subsampling_operator` docstring example: a bare Bool mask at the explicit entry points.
    Random.seed!(3)
    ksp_full = rand(ComplexF32, 64, 64, 8)
    mask = rand(Bool, 64, 64)
    ksp_sub = ksp_full[mask, :]
    𝒫 = get_subsampling_operator(ksp_sub, (64, 64), mask)
    @test 𝒫 * ksp_full ≈ ksp_sub
    ksp_nd = NamedDimsArray{(:kxy, :coil)}(ksp_sub)
    𝒫_nd = get_subsampling_operator(ksp_nd, (64, 64), mask)
    @test unname(𝒫_nd * NamedDimsArray{(:kx, :ky, :coil)}(ksp_full)) ≈ ksp_sub
    info = CartesianAcquisitionInfo(ksp_sub; is3D = false, image_size = (64, 64), subsampling = mask)
    @test get_subsampling_operator(info) * ksp_full ≈ ksp_sub
    @test size(get_subsampled_fourier_operator(ksp_sub, (64, 64), mask), 1) == size(ksp_sub)

    # Index vectors and ranges of any integer type select the same samples as `Int` ones.
    full = randn(ComplexF32, 32, 32)
    for idx in (Int32.(1:3:30), UInt8.(1:3:30), Int32(1):Int32(3):Int32(30))
        𝒫_idx = get_subsampling_operator(randn(ComplexF32, 32, 10), (32, 32), (:, idx))
        @test 𝒫_idx * full ≈ full[:, 1:3:30]
        acq = CartesianAcquisitionInfo(full[:, 1:3:30]; is3D = false, image_size = (32, 32), subsampling = (:, idx))
        @test reconstruct(acq; verbosity = Silent()) ≈ reconstruct(
            CartesianAcquisitionInfo(full[:, 1:3:30]; is3D = false, image_size = (32, 32), subsampling = (:, 1:3:30));
            verbosity = Silent()
        )
    end

    # One bare mask per frame simulates as the same masks wrapped in tuples.
    masks = [
        begin
            m = falses(32, 32); m[:, randperm(32)[1:10]] .= true; m
        end for _ in 1:3
    ]
    phantom = randn(ComplexF32, 32, 32, 3)
    bare = CartesianAcquisitionInfo(nothing; is3D = false, image_size = (32, 32), subsampling = masks)
    wrapped = CartesianAcquisitionInfo(nothing; is3D = false, image_size = (32, 32), subsampling = [(m,) for m in masks])
    sim_bare = simulate_acquisition(phantom, bare; inverse_crime_check = false)
    sim_wrapped = simulate_acquisition(phantom, wrapped; inverse_crime_check = false)
    @test size(sim_bare.kspace_data) == (320, 3)
    @test sim_bare.kspace_data ≈ sim_wrapped.kspace_data
    for t in 1:3
        frame = CartesianAcquisitionInfo(sim_bare.kspace_data[:, t]; is3D = false, image_size = (32, 32), subsampling = masks[t])
        @test sim_bare.kspace_data[:, t] ≈ get_encoding_operator(frame) * phantom[:, :, t]
    end

    # 3D: a kx–ky mask and a selector over kz.
    nx, ny, nz, nc = 16, 12, 8, 3
    mask_xy = rand(Bool, nx, ny)
    kz = 1:2:nz
    full_3d = randn(ComplexF32, nx, ny, nz, nc)
    sub_3d = full_3d[mask_xy, kz, :]
    @test get_subsampling_operator(sub_3d, (nx, ny, nz), (mask_xy, kz)) * full_3d ≈ sub_3d
    named_sub = NamedDimsArray{(:kxy, :kz, :coil)}(sub_3d)
    @test unname(get_subsampling_operator(named_sub, (nx, ny, nz), (mask_xy, kz)) * NamedDimsArray{(:kx, :ky, :kz, :coil)}(full_3d)) ≈ sub_3d
    smaps_3d = randn(ComplexF32, nx, ny, nz, nc)
    acq_3d = CartesianAcquisitionInfo(sub_3d; is3D = true, image_size = (nx, ny, nz), subsampling = (mask_xy, kz), sensitivity_maps = smaps_3d)
    dense = CartesianAcquisitionInfo(full_3d; is3D = true, sensitivity_maps = smaps_3d)
    x_3d = randn(ComplexF32, nx, ny, nz)
    @test get_encoding_operator(acq_3d) * x_3d ≈ (get_encoding_operator(dense) * x_3d)[mask_xy, kz, :]
    @test to_displayable_mask((mask_xy, kz), (nx, ny, nz)) == [mask_xy[i, j] && isodd(k) for i in 1:nx, j in 1:ny, k in 1:nz]
    @test_throws "needs a mask of size (12, 16)" to_displayable_mask((mask_xy, kz), (ny, nx, nz))
end

@testitem "Image convention: centered by default, FFT order along shifted_image_dims" tags = [:encoding, :operators, :acquisition, :nfft, :gpu] setup = [GpuEnvSetup, GpuHelpers] begin
    using Test
    using Ristretto
    using Ristretto: get_encoding_operator, get_fourier_operator
    using NamedDims
    using FFTW: fftshift, ifftshift
    using Random: Xoshiro

    for n in ((16, 16), (15, 13))
        rng = Xoshiro(3)
        # A point source at the center voxel has flat k-space phase.
        point = zeros(ComplexF64, n...)
        point[(n .÷ 2 .+ 1)...] = 1
        @test all(z -> abs(angle(z)) < 1.0e-10, get_fourier_operator(point; is3D = false) * point)

        x = randn(rng, ComplexF64, n...)
        ksp = randn(rng, ComplexF64, n...)
        for listed in ((:x, :y), (1,), (:y,))
            axes = Tuple(d isa Symbol ? findfirst(==(d), (:x, :y)) : d for d in listed)
            named = NamedDimsArray{(:kx, :ky)}(ksp)
            ℱ0 = get_fourier_operator(AcquisitionInfo(named))
            ℱ1 = get_fourier_operator(AcquisitionInfo(named; shifted_image_dims = listed))
            # Listed axes are stored in FFT order: a half-FOV circular shift of the centered image.
            @test unname(ℱ1 * NamedDimsArray{(:x, :y)}(ifftshift(x, axes))) ≈ unname(ℱ0 * NamedDimsArray{(:x, :y)}(x))
            @test unname(ℱ1' * named) ≈ ifftshift(unname(ℱ0' * named), axes)
        end

        # Non-Cartesian: the same convention, with maps on the image's grid.
        traj = NamedDimsArray{(:coord, :sample, :spoke)}((rand(rng, 2, 24, 10) .- 0.5) .* 0.98)
        k = NamedDimsArray{(:sample, :spoke, :coil)}(randn(rng, ComplexF64, 24, 10, 3))
        smaps = randn(rng, ComplexF64, n..., 3)
        named_maps(m) = NamedDimsArray{(:x, :y, :coil)}(m)
        𝒜0 = get_encoding_operator(AcquisitionInfo(k; trajectory = traj, image_size = n, sensitivity_maps = named_maps(smaps)); threaded = false)
        for listed in ((:x, :y), (2,))
            axes = Tuple(d isa Symbol ? findfirst(==(d), (:x, :y)) : d for d in listed)
            acq = AcquisitionInfo(
                k; trajectory = traj, image_size = n, shifted_image_dims = listed,
                sensitivity_maps = named_maps(ifftshift(smaps, axes)),
            )
            𝒜1 = get_encoding_operator(acq; threaded = false)
            @test unname(𝒜1 * NamedDimsArray{(:x, :y)}(ifftshift(x, axes))) ≈ unname(𝒜0 * NamedDimsArray{(:x, :y)}(x))
            @test unname(𝒜1' * k) ≈ ifftshift(unname(𝒜0' * k), axes)
        end
        # Estimated maps follow the image's grid.
        method = SelfCalibrating(calib_size = 8)
        m0 = unname(estimate_sensitivities(AcquisitionInfo(k; trajectory = traj, image_size = n); method).sensitivity_maps)
        m1 = unname(estimate_sensitivities(AcquisitionInfo(k; trajectory = traj, image_size = n, shifted_image_dims = (:x, :y)); method).sensitivity_maps)
        @test m1 ≈ ifftshift(m0, (1, 2))
        shown = sprint(show, AcquisitionInfo(k; trajectory = traj, image_size = n, shifted_image_dims = (:x, :y)))
        @test occursin("shifted_image_dims=(x,y)", shown)

        # A per-frame trajectory: one NFFT per frame, each behind the same shift.
        trajf = NamedDimsArray{(:coord, :sample, :spoke, :time)}((rand(rng, 2, 24, 10, 4) .- 0.5) .* 0.98)
        kf = NamedDimsArray{(:sample, :spoke, :coil, :time)}(randn(rng, ComplexF64, 24, 10, 3, 4))
        xf = randn(rng, ComplexF64, n..., 4)
        F0 = get_encoding_operator(AcquisitionInfo(kf; trajectory = trajf, image_size = n, sensitivity_maps = named_maps(smaps)); threaded = false)
        F1 = get_encoding_operator(
            AcquisitionInfo(
                kf; trajectory = trajf, image_size = n, shifted_image_dims = (:x, :y),
                sensitivity_maps = named_maps(ifftshift(smaps, (1, 2))),
            ); threaded = false,
        )
        @test unname(F1 * NamedDimsArray{(:x, :y, :time)}(ifftshift(xf, (1, 2)))) ≈ unname(F0 * NamedDimsArray{(:x, :y, :time)}(xf))
    end

    traj32 = NamedDimsArray{(:coord, :sample, :spoke)}(Float32.((rand(Xoshiro(5), 2, 24, 10) .- 0.5) .* 0.98))
    k32 = NamedDimsArray{(:sample, :spoke, :coil)}(randn(Xoshiro(6), ComplexF32, 24, 10, 3))
    s32 = NamedDimsArray{(:x, :y, :coil)}(randn(Xoshiro(7), ComplexF32, 16, 16, 3))
    acq32 = AcquisitionInfo(k32; trajectory = traj32, image_size = (16, 16), sensitivity_maps = s32, shifted_image_dims = (:x, :y))
    x32 = NamedDimsArray{(:x, :y)}(randn(Xoshiro(8), ComplexF32, 16, 16))
    test_on_devices(acq32, x32) do a, x
        A = get_encoding_operator(a; threaded = false)
        (unname(A * x), unname(A' * a.kspace_data))
    end
end

@testitem "sensitivity operator of an acquisition carries its batch dimensions" tags = [:encoding, :operators, :nfft] begin
    using Test
    using Ristretto
    using Ristretto: get_encoding_operator, get_fourier_operator, get_sensitivity_map_operator,
        CartesianAcquisitionInfo, NonCartesianAcquisitionInfo
    using NamedDims
    using Random

    Random.seed!(1)
    n, nc, nt = 16, 3, 4
    smaps = randn(ComplexF32, n, n, nc)
    ksp = randn(ComplexF32, n, n, nc, nt)
    function chain_matches(acq, x)
        𝒮 = get_sensitivity_map_operator(acq; threaded = false)
        ℱ = get_fourier_operator(acq; threaded = false, fft_planning = :estimate)
        𝒜 = get_encoding_operator(acq; threaded = false, fft_planning = :estimate)
        return unname(ℱ * (𝒮 * x)) ≈ unname(𝒜 * x)
    end

    # A cine: the maps are shared by every frame, so the operator spans the frame axis too.
    cine = CartesianAcquisitionInfo(ksp; is3D = false, sensitivity_maps = smaps)
    @test size(get_sensitivity_map_operator(cine), 2) == (n, n, nt)
    @test chain_matches(cine, randn(ComplexF32, n, n, nt))

    cine_named = CartesianAcquisitionInfo(
        NamedDimsArray{(:kx, :ky, :coil, :time)}(ksp); is3D = false,
        sensitivity_maps = NamedDimsArray{(:x, :y, :coil)}(smaps),
    )
    @test chain_matches(cine_named, NamedDimsArray{(:x, :y, :time)}(randn(ComplexF32, n, n, nt)))

    # A non-Cartesian acquisition has the same getter.
    nread, nspokes = 2n, 12
    traj = radial_trajectory(nread, nspokes)
    radial = NonCartesianAcquisitionInfo(
        randn(ComplexF32, nread, nspokes, nc); trajectory = traj, image_size = (n, n), sensitivity_maps = smaps
    )
    @test size(get_sensitivity_map_operator(radial), 2) == (n, n)
    @test chain_matches(radial, randn(ComplexF32, n, n))

    # Plain maps next to named k-space are refused with an explanation, not a keyword TypeError.
    @test_throws ArgumentError get_encoding_operator(
        NamedDimsArray{(:kx, :ky, :coil)}(ksp[:, :, :, 1]); sensitivity_maps = smaps
    )
end
