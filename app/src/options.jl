# Command-line options. The strings before the fields are shown by `--help`.
#
# The parsers have no `@description` and the commands no `help`, because these wrap the help of the
# fields in another level of the same type, which Julia cannot trim.

const REGULARIZERS = [
    "none", "l2", "l1", "nonneg", "joint", "llr", "lowrank", "wavelet", "jointwavelet", "tv", "atv", "tv2", "tgv", "ttv", "tfourier",
]

@parser struct ReconOptions
    "K-space, BART file without extension: x, y, z, coils and, in dimension 10, frames"
    kspace = arg(str("KSPACE"))
    "Coil sensitivity maps, BART file: x, y, z, coils"
    maps = arg(str("MAPS"))
    "Output image, BART file"
    output = arg(str("OUTPUT"))
    "Regularizers, separated by commas: l2, l1, nonneg, joint, llr, lowrank, wavelet, jointwavelet, tv, atv, tv2, tgv, ttv, tfourier; or none"
    regularizer = default(option("-R", "--regularizer", str("NAMES")), "wavelet")
    "Weight of each regularizer, separated by commas, as in reconstruct: in units of the image noise unless --scaling is none (l2: squared, never scaled)"
    lambda = default(option("-r", "--lambda", str("WEIGHTS")), "1")
    "Number of iterations"
    maxit = default(option("-i", "--maxit", integer("N"; min = 1)), 100)
    "Trajectory for non-Cartesian data, BART file: 3 coordinates (in units of 1/FOV), samples, spokes"
    trajectory = optional(option("-t", "--trajectory", str("TRAJ")))
    "Scaling of the weight: noise (as reconstruct does) or none"
    scaling = default(option("--scaling", choice("RULE", ["noise", "none"])), "noise")
    "Orthogonal wavelet: haar, db1 to db10, sym4 to sym10, coif2 to coif8, batt2 to batt6, beyl or vaid"
    wavelet = default(option("--wavelet", str("NAME")), "db2")
    "Extension of an image whose size is not a multiple of 2^levels for the wavelet transform: free (unknown voxels) or zero"
    padding = default(option("--padding", choice("KIND", ["free", "zero"])), "free")
    "Wavelet decomposition levels"
    levels = default(option("--levels", integer("N"; min = 1)), 2)
    "Block size of the locally low-rank regularizer"
    block = default(option("--block", integer("N"; min = 1)), 8)
    "Print timings and the scale"
    verbose = flag("-v", "--verbose")
end

@parser struct EspiritOptions
    "K-space, BART file without extension: x, y, z, coils and, in dimension 10, frames, which are averaged"
    kspace = arg(str("KSPACE"))
    "Output coil sensitivity maps, BART file"
    output = arg(str("MAPS"))
    "Size of the calibration region at the center of the k-space: one number, or one for each dimension separated by commas"
    calibration = default(option("--calib-size", str("SIZE")), "24")
    "Size of the kernel, likewise"
    kernel = default(option("--kernel-size", str("SIZE")), "6")
    "Eigenvalue from 0 to 1 below which a voxel belongs to the background, where the maps are zero"
    eigenvalue_threshold = default(option("--eigenvalue-threshold", flt("X")), 0.8)
    "Singular values of the calibration matrix to keep, relative to the largest"
    subspace_threshold = default(option("--subspace-threshold", flt("X")), 0.05)
end

@parser struct GrappaOptions
    "2D k-space, BART file without extension: x, y, 1, coils and, in dimension 10, frames"
    kspace = arg(str("KSPACE"))
    "Output image, BART file"
    output = arg(str("OUTPUT"))
    "Coil sensitivity maps to combine the coils with, BART file; without them the root of the sum of squares"
    maps = optional(option("-m", "--maps", str("MAPS")))
    "Size of the kernel: samples along x, acquired lines along y"
    kernel = default(option("--kernel-size", str("KX,KY")), "4,3")
    "Largest size of the calibration region"
    calibration = default(option("--calib-size", str("X,Y")), "24,24")
    "Relative Tikhonov regularization of the fit of the kernel"
    lambda = default(option("--calib-lambda", flt("X")), 1.0e-4)
end

@parser struct AdjointOptions
    "K-space, BART file without extension: x, y, z, coils and, in dimension 10, frames"
    kspace = arg(str("KSPACE"))
    "Coil sensitivity maps, BART file: x, y, z, coils"
    maps = arg(str("MAPS"))
    "Output image, BART file"
    output = arg(str("OUTPUT"))
    "Trajectory for non-Cartesian data, BART file: 3 coordinates (in units of 1/FOV), samples, spokes"
    trajectory = optional(option("-t", "--trajectory", str("TRAJ")))
end

@parser struct EvaluateOptions
    "File with a request in the message format of the server"
    request = arg(str("REQUEST"))
    "File for the response"
    response = arg(str("RESPONSE"))
end

const COMMANDS = or(
    command("recon", lift(ReconOptions)),
    command("espirit", lift(EspiritOptions)),
    command("grappa", lift(GrappaOptions)),
    command("adjoint", lift(AdjointOptions)),
    command("evaluate", lift(EvaluateOptions)),
    command("info", @constant(:info)),
)
