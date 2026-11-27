#!/usr/bin/env julia
#
# CMRxRecon-300 — long-axis bSSFP cine, training set (`TrainingSet/P003/cine_lax`)
#
# The 300-volunteer release differs from CMRxRecon2024 in two ways that matter here: the
# k-space is *prospectively* undersampled (`fully_sampled = false`) and the coils are the
# scanner's own 30 channels rather than 10 compressed virtual coils.
#
# Loaded k-space is `(:kx, :ky, :coil, :z, :contrast)` with 20 slices and 4 phases, and only
# 48 of the 132 phase-encoding lines are sampled — the `subsampling` of the acquisition
# records which ones, and the direct reconstruction therefore shows the aliasing the sampling
# pattern produces.
#
# CMRxRecon-300 also carries its auto-calibration lines as flagged profiles in the same file
# (1920 of the 2560 profiles here), on central phase-encoding lines the imaging profiles also
# fill. `AcquisitionInfo` keeps them apart from the image k-space, as `:calibration` extra
# profiles, and the maps here come from the k-space itself (`calibration = :kspace`);
# `t1map_calibration_lines.jl` shows why.
#
# With 30 channels, coil compression pays for itself before any iterative solve.
#
# Needs a Synapse token: `MRITestData.set_synapse_token!(...)` or `SYNAPSE_AUTH_TOKEN`.
#
# Run: julia --project=examples examples/cmrxrecon300/cine_lax.jl

isdefined(Main, :ExampleUtils) || include(joinpath(@__DIR__, "..", "ExampleUtils.jl"))
using .ExampleUtils
using Ristretto
using MRITestData
using MRIBase

setup()

raw = load_example(CMRXRECON300, "TrainingSet/P003/cine_lax")
describe(raw)

acq = AcquisitionInfo(raw)
describe(acq)
println("  image size $(acq.image_size) from $(size(acq.kspace_data, :ky)) sampled ky lines")

x = reconstruct(acq)
report("direct, all coils/slices/phases", x)
save_image("cmrx300_cine_lax_direct", x)

acq1 = AcquisitionInfo(first_slab(raw))
acq1 = compress_coils(acq1, 8; method = SVDCompression())
acq1 = estimate_sensitivities(acq1; calibration = :kspace)

xs = reconstruct(acq1)
report("SENSE, one slice/phase", xs)
save_image("cmrx300_cine_lax_sense", xs)

xcs = reconstruct(acq1, IterativeReconstruction(L1Wavelet(1.0f-3); maxit = 30))
report("CS, wavelet sparsity", xcs)
save_image("cmrx300_cine_lax_cs", xcs)
