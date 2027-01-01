"""Runs against a server started from RISTRETTO_IMAGE, or from RISTRETTO_SERVER_COMMAND."""

import os
import shlex
import shutil

import numpy as np
import pytest

import ristretto_mri as rs
from ristretto_mri._install import installation


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    command = os.environ.get("RISTRETTO_SERVER_COMMAND")
    data = tmp_path_factory.mktemp("data")
    with rs.start(command=command and shlex.split(command), data_dir=data, threads=4) as s:
        s.test_dir = data
        yield s


@pytest.fixture(scope="module")
def problem(session):
    """A disk seen by four coils, with every third line and the center of k-space sampled."""
    n = 64
    y, x = np.meshgrid(*(np.linspace(-1, 1, n),) * 2)
    truth = ((x / 0.8) ** 2 + (y / 0.6) ** 2 < 1).astype(np.complex64)
    truth[20:30, 25:40] += 0.5
    maps = session.coil_sensitivities((n, n), 4)
    full = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(truth[..., None] * maps, axes=(0, 1)), axes=(0, 1)), axes=(0, 1))
    mask = np.arange(n) % 3 == 0
    mask[n // 2 - 6 : n // 2 + 6] = True
    acq = rs.AcquisitionInfo(
        rs.named(full[:, mask].astype(np.complex64), "kx", "ky", "coil"),
        sensitivity_maps=rs.named(maps, "x", "y", "coil"),
        subsampling=(slice(None), mask),
        image_size=(n, n),
    )
    return truth, acq


def error(image, truth):
    return np.linalg.norm(np.asarray(image) - truth) / np.linalg.norm(truth)


def test_reconstruction(session, problem):
    truth, acq = problem
    direct = session.reconstruct(acq)
    for term in (rs.TotalVariation(1e-3), rs.TotalGeneralizedVariation(1e-3), rs.L1Wavelet(1e-3, wavelet=rs.WT.db2)):
        image = session.reconstruct(acq, rs.IterativeReconstruction(term, maxit=50))
        assert image.dims == ("x", "y")
        assert error(image, truth) < 0.12 < error(direct, truth)


def test_array_order(session):
    """Every array layout of NumPy gives the same array on the server."""
    a = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    for b in (a, np.asfortranarray(a), a[:, ::-1][:, ::-1], a.astype(">f4")):
        image = session.evaluate(rs.ReconImage(b))
        np.testing.assert_array_equal(image.data, a)
        assert image.data.flags.writeable


def test_remote_objects(session, problem):
    truth, acq = problem
    remote = session.evaluate(acq)
    compressed = session.compress_coils(remote, 3)
    assert compressed.kspace_data.data.shape[-1] == 3
    assert error(session.reconstruct(compressed, rs.IterativeReconstruction(rs.L2Image(1e-3))), truth) < 0.4
    assert "sensitivity_maps" in dir(remote)


def test_components(session, problem):
    _, acq = problem
    method = rs.IterativeReconstruction(
        rs.Component("smooth", rs.L2Image(1e-2)), rs.Component("sparse", rs.L1Image(1e-2)), maxit=5
    )
    image = session.reconstruct(acq, method)
    np.testing.assert_allclose(image.components["smooth"] + image.components["sparse"], image.data, atol=1e-4)


def test_errors(session):
    with pytest.raises(rs.RistrettoError, match="no exported name Nonsense"):
        session.evaluate(rs.Nonsense())
    with pytest.raises(AttributeError):
        session.nonsense
    with pytest.raises(TypeError, match="float16"):
        session.evaluate(rs.ReconImage(np.zeros(3, np.float16)))


def test_files(session):
    image = rs.ReconImage(np.ones((8, 8), np.float32), {"fov": (200.0, 200.0)})
    session.save_image(rs.Text("out.nii"), image)
    assert (session.test_dir / "out.nii").stat().st_size > 64 * 4


@pytest.mark.parametrize("gpu", ["nvidia", "cuda:gfx942", "auto:"])
def test_unknown_gpu_keeps_the_installation(gpu, tmp_path, monkeypatch):
    monkeypatch.setenv("RISTRETTO_HOME", str(tmp_path))
    (tmp_path / "install.json").write_text("{}")
    with pytest.raises(ValueError, match="gpu must be"):
        rs.install(gpu=gpu)
    assert (tmp_path / "install.json").exists()


def test_gpu(session, problem):
    """The images of a GPU session, with an installation made for it."""
    installed = installation()
    if os.environ.get("RISTRETTO_IMAGE") or not (installed and installed.get("gpu") and shutil.which("nvidia-smi")):
        pytest.skip("no installation with support for GPUs, or no GPU")
    truth, acq = problem
    with rs.start(gpu=True, threads=4) as device:
        assert device.gpu and session.gpu is None
        for method in ((), (rs.IterativeReconstruction(rs.TotalVariation(1e-3), maxit=50),)):
            image = device.reconstruct(acq, *method, **({"x0": truth} if method else {}))
            reference = session.reconstruct(acq, *method, **({"x0": truth} if method else {}))
            assert image.dims == ("x", "y")
            assert error(image, np.asarray(reference)) < 1e-4
        remote = device.compress_coils(device.evaluate(acq), 3)
        assert error(device.reconstruct(remote, rs.IterativeReconstruction(rs.L2Image(1e-3))), truth) < 0.4
