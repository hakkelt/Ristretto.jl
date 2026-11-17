"""
    coil_sensitivities([T = ComplexF32,] dims, ncoils) -> Array{T}

Generate simulated sensitivity maps for multi-coil MRI receivers.

# Physics Background
In parallel MRI, multiple receiver coils are arranged around the imaging subject, each with
spatially varying sensitivity profiles. This function simulates realistic coil sensitivity
maps based on the physical principles of electromagnetic reception.

# Physical Model
The sensitivity maps are constructed using:

1. **Spatial Arrangement**: Coils are positioned in a circular array around the field of view,
   with centers at angles `2π(i-1)/nc` for coil `i`, mimicking typical clinical coil arrays.

2. **Magnitude Profile**: Each coil's sensitivity decreases with distance from its center
   following a Gaussian profile `exp(-r²/(2σ²))`, where `r` is the distance from the coil
   center. This reflects the physical reality that receiver coils are most sensitive to signal
   sources near them, with sensitivity falling off smoothly with distance.

3. **Phase Variation**: A linear phase ramp `exp(im(0.5x + 0.3y))` is applied to simulate
   phase variations due to:
   - B₀ field inhomogeneities
   - Receiver electronics phase offsets
   - Geometric positioning effects

4. **Scaling**: The maps are normalized using the root-sum-of-squares across all coils,
   ensuring that `√(Σᵢ|sᵢ(x,y)|²) ≈ 1` at each spatial location. This preserves signal
   intensity while maintaining spatial encoding information.

# Arguments
- `T`: (optional) complex element type of the maps. Default `ComplexF32`.
- `dims`: image size, `(nx, ny)` or `(nx, ny, nz)`. In 3D the 2D maps are repeated along `z`.
- `ncoils`: number of coils.

# Returns
- `Array{T}` of size `(dims..., ncoils)`: one complex-valued sensitivity profile per slice along
  the last dimension.

# Example
```julia
smaps = coil_sensitivities((128, 128), 8)              # 128×128×8 ComplexF32
smaps = coil_sensitivities(ComplexF64, (64, 64, 16), 4) # 64×64×16×4 ComplexF64
```

"""
coil_sensitivities(dims::Tuple{Vararg{Integer}}, ncoils::Integer) =
    coil_sensitivities(ComplexF32, dims, ncoils)

function coil_sensitivities(::Type{T}, dims::Tuple{Vararg{Integer}}, ncoils::Integer) where {T}
    @argcheck T <: Complex "coil_sensitivities: the element type must be complex, got $T"
    @argcheck length(dims) in (2, 3) "coil_sensitivities: dims must be (nx, ny) or (nx, ny, nz), got $(repr(dims))"
    @argcheck all(>(0), dims) "coil_sensitivities: dims must be positive, got $(repr(dims))"
    @argcheck ncoils > 0 "coil_sensitivities: ncoils must be positive, got $ncoils"
    nx, ny, nc = Int(dims[1]), Int(dims[2]), Int(ncoils)
    smaps = _coil_sensitivities_2d(T, nx, ny, nc)
    length(dims) == 2 && return smaps
    return repeat(reshape(smaps, nx, ny, 1, nc), 1, 1, Int(dims[3]), 1)
end

function _coil_sensitivities_2d(::Type{T}, nx::Int, ny::Int, nc::Int) where {T <: Complex}
    # An explicit loop in the real type of `T` rather than broadcasts over coordinate matrices:
    # the broadcast form infers `mag`/`phase` as `Any` (JET's `@test_opt` reports the runtime
    # dispatch) and allocates two `nx * ny` temporaries per coil.
    R = real(T)
    smaps = Array{T}(undef, nx, ny, nc)
    xs = range(-one(R), one(R); length = nx)
    ys = range(-one(R), one(R); length = ny)
    σ = R(0.6)
    for c in 1:nc
        cx = R(cos(2π * (c - 1) / nc))
        cy = R(sin(2π * (c - 1) / nc))
        for j in 1:ny, i in 1:nx
            X, Y = xs[i], ys[j]
            mag = exp(-((X - cx)^2 + (Y - cy)^2) / (2σ^2))
            smaps[i, j, c] = mag * cis(R(0.5) * X + R(0.3) * Y)
        end
    end
    denom = sqrt.(sum(abs2, smaps; dims = 3) .+ eps(R))
    smaps ./= denom
    return smaps
end
