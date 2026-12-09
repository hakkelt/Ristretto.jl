#!/usr/bin/env julia
#
# mridata.org — 3D brain with a separate calibration block
# (`25952770-5d0e-4cc1-917d-a77538f44a08`)
#
# The 7744 profiles are two different acquisitions in one file: 6720 imaging profiles with a
# 384-sample readout over a 192 x 192 phase-encoding grid, and 1024 profiles with a 128-sample
# readout over a 32 x 32 grid — a separate low-resolution calibration scan, flagged
# `ACQ_IS_PARALLEL_CALIBRATION`, with `calibrationMode = "separate"` in the header. Nothing can
# be assembled into one rectangular array from that.
#
# `AcquisitionInfo(raw)` keeps them apart: the imaging profiles assemble into a
# `(:kx, :ky, :kz, :coil)` k-space of 384 x 192 x 192 x 18, and the calibration block is kept
# next to it as a `:calibration` extra profile group. Its lines are numbered in a 32 x 32 grid of
# their own, which the reader centres on the k-space centre. The sensitivity maps come from it
# (`calibration = :extra_profiles`): maps estimated from a fully sampled low-resolution scan are
# better than maps estimated from the centre of an undersampled one.
#
# Coil compression before the 3D solve is not optional at this size: 384 x 192 x 192 x 18
# ComplexF32 is about 1 GB of k-space.
#
# Run: julia --project=examples examples/mridata/brain_3d_with_calibration_block.jl

isdefined(Main, :ExampleUtils) || include(joinpath(@__DIR__, "..", "ExampleUtils.jl"))
using .ExampleUtils
using Ristretto
using MRITestData
using MRIBase

setup()

raw = load_example(MRIDATA, "25952770-5d0e-4cc1-917d-a77538f44a08")
describe(raw)
println("  readout lengths present: $(sort(unique(size(p.data, 1) for p in raw.profiles)))")

acq = AcquisitionInfo(raw)
describe(acq)
println("  extra profiles: ", extra_profiles(acq))

# 18 channels down to 4 before anything touches the whole volume; the calibration block is
# compressed with the same matrix.
acq = compress_coils(acq, 4; method = SVDCompression())

x = reconstruct(acq)
report("direct 3D", x)
save_image("mridata_brain3d_direct", x; z = size(x, :z) ÷ 2)

acq = estimate_sensitivities(acq; calibration = :extra_profiles)
println("  maps: $(size(acq.sensitivity_maps))")

xs = reconstruct(acq)
report("SENSE 3D", xs)
save_image("mridata_brain3d_sense", xs; z = size(xs, :z) ÷ 2)
