"""Compares the command-line application (RISTRETTO_CLI) with a server on the same calls."""

import numpy as np
import pytest

import ristretto_mri as rs
from test_client import error, problem, session  # noqa: F401


@pytest.fixture(scope="module")
def local():
    with rs.local(threads=4) as s:
        yield s


@pytest.mark.parametrize("term", [
    rs.L1Wavelet(1.0),
    rs.L1Wavelet(1.0, wavelet=rs.WT.db2, levels=3),
    rs.TotalVariation(1.0),
    rs.L2Image(0.3),
    rs.TotalGeneralizedVariation(1.0),
    rs.L1Wavelet(1.0, wavelet=rs.WT.db4),
    (rs.L1Wavelet(1.0), rs.TotalVariation(0.5)),
    (),
], ids=repr)
def test_cartesian(session, local, problem, term):  # noqa: F811
    truth, acq = problem
    terms = term if isinstance(term, tuple) else (term,)
    method = rs.IterativeReconstruction(*terms, maxit=500)
    a, b = session.reconstruct(acq, method), local.reconstruct(acq, method)
    assert (a.dims, a.data.shape, a.data.dtype) == (b.dims, b.data.shape, b.data.dtype)
    assert error(b, a) < 1e-2


def test_frames(session, local):  # noqa: F811
    rng = np.random.default_rng(1)
    truth = np.ones((16, 16, 5)) + np.arange(5)
    k = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(truth, axes=(0, 1)), axes=(0, 1)), axes=(0, 1))
    k = k + rng.normal(size=k.shape) + 1j * rng.normal(size=k.shape)
    acq = rs.AcquisitionInfo(rs.named(k.astype(np.complex64), "kx", "ky", "time"), image_size=(16, 16))
    for term in (rs.TemporalTotalVariation(1.0), rs.LocallyLowRank(1.0, block_size=8), rs.LowRank(1.0), rs.L1TemporalFourier(1.0)):
        method = rs.IterativeReconstruction(term, maxit=500)
        a, b = session.reconstruct(acq, method), local.reconstruct(acq, method)
        assert a.dims == b.dims == ("x", "y", "time")
        assert error(b, a) < 1e-2


def test_radial(session, local, problem):  # noqa: F811
    truth, cartesian = problem
    n = truth.shape[0]
    maps = cartesian.kwargs["sensitivity_maps"]
    trajectory = session.radial_trajectory(2 * n, 100)
    names = dict(trajectory=trajectory, sensitivity_maps=maps, image_size=(n, n))
    # The Fourier sum, with the image centered at voxel n // 2
    r = np.arange(n) - n // 2
    phase = [np.exp(-2j * np.pi * np.multiply.outer(k, r)) for k in trajectory.data]
    kspace = np.einsum("srx,sry,xyc->src", phase[0], phase[1], truth[..., None] * maps.data, optimize=True)
    noise = np.random.default_rng(1).normal(size=(*kspace.shape, 2)) @ [1, 1j]
    acq = rs.AcquisitionInfo(rs.named((kspace + noise).astype(np.complex64), "sample", "spoke", "coil"), **names)
    method = rs.IterativeReconstruction(rs.TotalVariation(1.0), maxit=1000)
    a, b = session.reconstruct(acq, method), local.reconstruct(acq, method)
    assert error(b, truth) < 0.1
    assert error(b, a) < 2e-2


def same_image(a, b):
    assert (a.dims, a.data.shape, a.data.dtype) == (b.dims, b.data.shape, b.data.dtype)
    assert error(b, a) < 1e-3


def test_direct(session, local, problem):  # noqa: F811
    truth, acq = problem
    for method in (rs.DirectReconstruction(), rs.DirectReconstruction(rs.RootSumSquares())):
        same_image(session.reconstruct(acq, method), local.reconstruct(acq, method))


@pytest.fixture(scope="module")
def coil_kspace(problem):  # noqa: F811
    truth, acq = problem
    images = truth[..., None] * acq.kwargs["sensitivity_maps"].data
    k = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(images, axes=(0, 1)), axes=(0, 1)), axes=(0, 1))
    return k.astype(np.complex64)


def test_grappa(session, local, problem, coil_kspace):  # noqa: F811
    n = coil_kspace.shape[1]
    mask = (np.arange(n) % 2 == 0) | (abs(np.arange(n) - n // 2) < 12)
    data = rs.named(coil_kspace[:, mask], "kx", "ky", "coil")
    common = dict(subsampling=(slice(None), mask), image_size=coil_kspace.shape[:2])
    acq = rs.AcquisitionInfo(data, **common)
    for method in (rs.GRAPPA(), rs.GRAPPA(kernel_size=(5, 2), calib_size=(20, 20), calib_λ=1e-3)):
        same_image(session.reconstruct(acq, method), local.reconstruct(acq, method))
    acq = rs.AcquisitionInfo(data, sensitivity_maps=problem[1].kwargs["sensitivity_maps"], **common)
    method = rs.GRAPPA(coil_combination=rs.AdjointSensitivity())
    same_image(session.reconstruct(acq, method), local.reconstruct(acq, method))
    with pytest.raises(rs.RistrettoError, match="calibration"):
        mask = np.arange(n) % 2 == 0
        data = rs.named(coil_kspace[:, mask], "kx", "ky", "coil")
        local.reconstruct(rs.AcquisitionInfo(data, subsampling=(slice(None), mask), image_size=(n, n)), rs.GRAPPA())


def test_sensitivities(session, local, coil_kspace):  # noqa: F811
    rng = np.random.default_rng(1)
    k = coil_kspace + (rng.normal(size=(*coil_kspace.shape, 2)) @ [1, 1j]).astype(np.complex64)
    for method in (rs.ESPIRiT(), rs.ESPIRiT(calib_size=(20, 16), kernel_size=5, eigenvalue_threshold=0.9)):
        a, b = (s.estimate_sensitivities(rs.named(k, "kx", "ky", "coil"), method=method) for s in (session, local))
        assert (a.dims, a.data.shape, a.data.dtype) == (b.dims, b.data.shape, b.data.dtype)
        inside = (a.data != 0) & (b.data != 0)
        assert np.mean((a.data != 0) != (b.data != 0)) < 5e-3 and inside.mean() > 0.1
        assert np.linalg.norm((a.data - b.data)[inside]) < 1e-2 * np.linalg.norm(a.data[inside])


def test_unsupported(local, problem):  # noqa: F811
    _, acq = problem
    for term in (rs.LowRank(max_rank=2), rs.LowRank(1.0, row_dims=1), rs.L1Wavelet(1.0, wavelet=rs.WT.cdf97), rs.L1Image(np.ones((64, 64)))):
        with pytest.raises(rs.UnsupportedError, match="server session"):
            local.reconstruct(acq, rs.IterativeReconstruction(term))
    with pytest.raises(rs.UnsupportedError, match="reltol"):
        local.reconstruct(acq, rs.IterativeReconstruction(rs.L1Image(1.0), reltol=1e-3))
    with pytest.raises(rs.UnsupportedError, match="without IterativeReconstruction"):
        local.reconstruct(acq)
    with pytest.raises(rs.UnsupportedError, match="keyword density_compensation"):
        local.reconstruct(rs.AcquisitionInfo(*acq.args, **acq.kwargs, density_compensation=1), rs.IterativeReconstruction(rs.L1Image(1.0)))
    with pytest.raises(rs.UnsupportedError, match="keyword verbose"):
        local.reconstruct(acq, rs.IterativeReconstruction(rs.L1Image(1.0)), verbose=True)
    with pytest.raises(rs.RistrettoError, match="dimension names"):
        local.reconstruct(rs.AcquisitionInfo(acq.args[0].data, **acq.kwargs), rs.IterativeReconstruction(rs.L1Image(1.0)))
    with pytest.raises(rs.UnsupportedError, match="uncombined"):
        no_maps = {k: v for k, v in acq.kwargs.items() if k != "sensitivity_maps"}
        local.reconstruct(rs.AcquisitionInfo(*acq.args, **no_maps), rs.DirectReconstruction())
    with pytest.raises(rs.UnsupportedError, match="another method than ESPIRiT"):
        local.estimate_sensitivities(acq.args[0])
    with pytest.raises(AttributeError, match="server session"):
        local.compress_coils
    with pytest.raises(rs.RistrettoError, match="complex_handling"):
        local.reconstruct(acq, rs.IterativeReconstruction(rs.NonNegative()))
