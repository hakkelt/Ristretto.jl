# Reconstructions traced by generate_precompile_statements.jl: the cases of the precompile
# workload in src/precompile.jl, at an image size and coil count given on the command line and
# with the default FFT planning.
#
#     julia --project=. --threads=8 --trace-compile=out.jl tools/precompile_trace_workload.jl 128 8

using Ristretto

n = parse(Int, ARGS[1])
nc = parse(Int, ARGS[2])
nt = 3
img = ComplexF32.([hypot(i - n / 2, j - n / 3) < n / 4 for i in 1:n, j in 1:n])
smaps = coil_sensitivities((n, n), nc)
pattern = create_sampling_pattern(VariableDensitySampling(PolynomialDistribution(3), 2.0; center_fraction = 0.2), (n, n))

acq = AcquisitionInfo(is3D = false, image_size = (n, n), subsampling = pattern, sensitivity_maps = smaps)
data = simulate_acquisition(img, acq; inverse_crime_check = false, keep_sensitivity_maps = true)
reconstruct(data; verbosity = Silent())
reconstruct(data, IterativeReconstruction(L1Wavelet(0.005f0); maxit = 2); verbosity = Silent())

traj = Float32.(radial_trajectory(2n, n ÷ 2))
radial = simulate_acquisition(img, AcquisitionInfo(; trajectory = traj, image_size = (n, n), sensitivity_maps = smaps); inverse_crime_check = false, keep_sensitivity_maps = true)
reconstruct(radial, IterativeReconstruction(TotalVariation(0.001f0); maxit = 2); verbosity = Silent())

cine = NamedDimsArray{(:x, :y, :time)}(stack(circshift(img, (0, t)) for t in 1:nt))
acq_cine = AcquisitionInfo(
    is3D = false, image_size = (n, n), subsampling = pattern,
    sensitivity_maps = NamedDimsArray{(:x, :y, :coil)}(smaps),
)
data_cine = simulate_acquisition(cine, acq_cine; inverse_crime_check = false, keep_sensitivity_maps = true)
reconstruct(data_cine, IterativeReconstruction(LowRank(0.01f0; column_dim = :time); maxit = 2); verbosity = Silent())
