# Methods without iterations. ESPIRiT and GRAPPA are the functions of Ristretto for plain arrays.

image_size(p::Problem, ::Val{D}) where {D} = ntuple(d -> p.size[d], Val(D))

# The adjoint of the encoding, which combines the coils with their maps
function adjoint_image(p::Problem, nt::Int)
    check(p); check_maps(p)
    length(p.size) == 2 && return adjoint_image(p, image_size(p, Val(2)), nt)
    return adjoint_image(p, image_size(p, Val(3)), nt)
end
function adjoint_image(p::Problem, sz::NTuple{D, Int}, nt::Int) where {D}
    isempty(p.trajectory) && return backproject(Cart(p.kspace, p.maps, sz, p.frames, nt), sz, p.frames).a
    return backproject(NonCart(p.kspace, p.maps, p.trajectory, sz, p.frames, nt), sz, p.frames).a
end

# The coil images of the adjoint, combined by their root sum of squares
function root_sum_of_squares(p::Problem, nt::Int)
    check(p)
    nc = size(p.maps, 2); n = prod(p.size)
    k = reshape(p.kspace, :, nc, p.frames)
    s = zeros(Float32, n * p.frames)
    for c in 1:nc
        s .+= abs2.(adjoint_image(Problem(p.size, p.frames, vec(k[:, c, :]), ones(CF, n, 1), p.trajectory), nt))
    end
    return sqrt.(s)
end

# Which points of the grid a file has samples for, in each frame; the others are zero in all coils.
function sampled_points(p::Problem)
    k = reshape(p.kspace, :, size(p.maps, 2), p.frames)
    return [any(c -> !iszero(k[i, c, f]), axes(k, 2)) for i in axes(k, 1), f in axes(k, 3)]
end
# The same for data whose frames must have the same samples
function common_points(p::Problem)
    sampled = sampled_points(p)
    all(f -> view(sampled, :, f) == view(sampled, :, 1), axes(sampled, 2)) || fail("GRAPPA needs the same k-space lines in all frames")
    return sampled[:, 1]
end

function grappa_method(kernel::Vector{Int}, calibration::Vector{Int}, λ::Float64)
    (length(kernel) == 2 && length(calibration) == 2) || fail("GRAPPA needs two numbers for the size of the kernel and for that of the calibration region")
    return Ristretto.GRAPPA(; kernel_size = (kernel[1], kernel[2]), calib_size = (calibration[1], calibration[2]), calib_λ = λ)
end

# `p` with the lines filled in that are not `sampled`
function grappa(p::Problem, method::Ristretto.GRAPPA, sampled::Vector{Bool}, nt::Int)
    check(p)
    isempty(p.trajectory) || fail("GRAPPA needs Cartesian k-space")
    length(p.size) == 2 || fail("GRAPPA reconstructs 2D k-space")
    all(>=(1), method.kernel_size) && all(>=(1), method.calib_size) || fail("the sizes of the kernel and of the calibration region must be positive")
    nx, ny = p.size; nc = size(p.maps, 2)
    mask = reshape(sampled, nx, ny)
    acquired, R, acs, gaps, _ = Ristretto._grappa_ky_pattern(mask)
    R == 1 && return p
    Ristretto._check_grappa_lattice(acquired, R, acs, gaps)
    isempty(acs) && fail("GRAPPA needs a block of consecutive k-space lines at the center for the calibration")
    Ristretto._check_grappa_patches(method, R, mask, nc, :kspace)
    rx, ry = Ristretto._calibration_region(mask, method.calib_size)
    k = reshape(p.kspace, nx, ny, nc, p.frames); filled = similar(k)
    blocks(p.frames, nt) do _, fs
        for f in fs
            raw = k[:, :, :, f]; out = similar(raw)
            Ristretto._grappa_frame!(out, raw, raw[rx, ry, :], method, acquired, R, nothing)
            filled[:, :, :, f] = out
        end
    end
    return Problem(p.size, p.frames, vec(filled), p.maps, p.trajectory)
end

struct Espirit
    calibration::Vector{Int}    # one number for all dimensions or one for each
    kernel::Vector{Int}
    eigenvalue_threshold::Float64
    subspace_threshold::Float64
end

# Coil maps (voxels, coils) from Cartesian k-space, averaged over the frames that have a sample
function espirit(p::Problem, o::Espirit)
    check(p)
    isempty(p.trajectory) || fail("ESPIRiT needs Cartesian k-space")
    length(p.size) == 2 && return espirit(p, o, image_size(p, Val(2)))
    return espirit(p, o, image_size(p, Val(3)))
end
function espirit(p::Problem, o::Espirit, sz::NTuple{D, Int}) where {D}
    nc = size(p.maps, 2)
    (length(o.calibration) in (1, D) && length(o.kernel) in (1, D)) || fail("the sizes of the kernel and of the calibration region need one number, or one for each dimension")
    calibration = ntuple(d -> min(sz[d], o.calibration[min(d, end)]), Val(D))
    kernel = ntuple(d -> o.kernel[min(d, end)], Val(D))
    all(>=(1), kernel) && all(calibration .>= kernel) || fail("the kernel must have a positive size and fit in the calibration region")
    k = reshape(average_frames(p), sz..., nc)
    F = Fourier(zeros(CF, sz))
    maps = Ristretto._espirit_maps(
        a -> transform!(a, F.forward), k, map(Ristretto._centered_window, sz, calibration), kernel,
        o.eigenvalue_threshold, o.subspace_threshold
    )
    all(iszero, maps) && fail("no voxel passes the eigenvalue threshold; is the center of the k-space sampled and in the middle?")
    # From FFT order to the center of the image in the middle
    centered = ntuple(d -> mod1.((1:sz[d]) .- sz[d] ÷ 2, sz[d]), Val(D))
    return reshape(maps[centered..., :], :, nc)
end
function average_frames(p::Problem)
    p.frames == 1 && return p.kspace
    k = reshape(p.kspace, :, size(p.maps, 2), p.frames)
    counts = sum(sampled_points(p); dims = 2)
    return vec([sum(f -> k[i, c, f], axes(k, 3)) / max(counts[i], 1) for i in axes(k, 1), c in axes(k, 2)])
end
