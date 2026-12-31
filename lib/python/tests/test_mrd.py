"""Streams scans to the server as an MRD client does, with the serialization of the ismrmrd package.

RISTRETTO_MRD_COMMAND replaces the command that runs the server. GADGETRON_PORT is the port of a Gadgetron on
this computer, which passes scans on to the server in one more test.
"""

import os
import shlex
import socket
import struct
import subprocess
import sys

import numpy as np
import pytest

ismrmrd = pytest.importorskip("ismrmrd")
from ismrmrd import xsd  # noqa: E402
from ismrmrd.serialization import ProtocolSerializer  # noqa: E402

N, COILS, SLICES = 64, 4, 2
GADGETRON = "<?xml version='1.0'?><configuration>{}</configuration>"


@pytest.fixture(scope="module")
def port():
    command = shlex.split(os.environ.get("RISTRETTO_MRD_COMMAND", ""))
    command = command or [sys.executable, "-m", "ristretto_mri", "mrd", "--port", "0", "--threads", "4"]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, text=True, env={"RISTRETTO_PORT": "0", **os.environ})
    line = process.stdout.readline()
    assert "listening for MRD streams on port" in line
    port = int(line.split("port ")[1].split(",")[0])
    yield port
    process.terminate()
    process.wait(timeout=60)
    with pytest.raises(ConnectionRefusedError):  # nothing of the server is left
        socket.create_connection(("127.0.0.1", port))


def scan_header(trajectory="cartesian"):
    def space(nx, fov_x):
        return xsd.encodingSpaceType(
            matrixSize=xsd.matrixSizeType(x=nx, y=N, z=1), fieldOfView_mm=xsd.fieldOfViewMm(x=fov_x, y=200.0, z=5.0)
        )

    def limit(n, center):
        return xsd.limitType(minimum=0, maximum=n - 1, center=center)

    limits = xsd.encodingLimitsType(
        kspace_encoding_step_1=limit(N, N // 2), kspace_encoding_step_2=limit(1, 0), slice=limit(SLICES, 0)
    )
    encoding = xsd.encodingType(
        encodedSpace=space(2 * N, 400.0),
        reconSpace=space(N, 200.0),
        encodingLimits=limits,
        trajectory=xsd.trajectoryType(trajectory),
    )
    return xsd.ismrmrdHeader(
        experimentalConditions=xsd.experimentalConditionsType(H1resonanceFrequency_Hz=127_000_000), encoding=[encoding]
    )


def phantom():
    """Images of the slices with the indices slice, y, x, and coil maps, both on the encoded field of view."""
    y, x = np.meshgrid(np.linspace(-1, 1, N, endpoint=False), np.linspace(-2, 2, 2 * N, endpoint=False), indexing="ij")
    disk = ((x / 0.8) ** 2 + (y / 0.6) ** 2 < 1).astype(np.float32)
    square = ((np.abs(x - 0.2) < 0.2) & (np.abs(y + 0.1) < 0.3)).astype(np.float32)
    images = np.stack([disk + 0.5 * square, disk - 0.5 * square])
    angles = 2 * np.pi * np.arange(COILS) / COILS
    maps = np.stack([np.exp(-((x - np.cos(a)) ** 2 + (y - np.sin(a)) ** 2) / 2 + 1j * a) for a in angles])
    return images, (maps / np.sqrt((np.abs(maps) ** 2).sum(0))).astype(np.complex64)


def acquisitions(lines=range(N), noise=0.0, noise_scans=0, frames=1):
    images, maps = phantom()
    kspace = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(images[:, None] * maps, axes=(-2, -1))), axes=(-2, -1))
    rng = np.random.default_rng(1)
    mixing = np.eye(COILS) + 0.5 * rng.standard_normal((COILS, COILS))

    def noise_like(samples):
        white = rng.standard_normal((COILS, samples)) + 1j * rng.standard_normal((COILS, samples))
        return (noise * mixing @ white).astype(np.complex64)

    for _ in range(noise_scans):
        profile = ismrmrd.Acquisition.from_array(noise_like(256))
        profile.set_flag(ismrmrd.ACQ_IS_NOISE_MEASUREMENT)
        yield profile
    for frame in range(frames):
        for s in range(SLICES):
            for line in lines(frame) if callable(lines) else lines:
                profile = ismrmrd.Acquisition.from_array((kspace[s, :, line] + noise_like(2 * N)).astype(np.complex64))
                profile.idx.kspace_encode_step_1 = line
                profile.idx.slice = s
                profile.idx.phase = frame
                profile.center_sample = N
                profile.read_dir[:], profile.phase_dir[:], profile.slice_dir[:] = (1, 0, 0), (0, 1, 0), (0, 0, 1)
                profile.position[:] = (0, 0, 10.0 * s)
                yield profile


def text(message_id, string):
    return struct.pack("<HI", message_id, len(string) + 1) + string.encode() + b"\0"


def stream(port, config, items, header=None, close=True):
    """Send a scan and return the images and the texts of errors, with the message each came in."""
    with socket.create_connection(("127.0.0.1", port)) as connection:
        with connection.makefile("rwb") as io:
            io.write(config)
            serializer = ProtocolSerializer(io)
            serializer.serialize(header or scan_header())
            for item in items:
                serializer.serialize(item)
            if close:
                serializer.close()
            io.flush()
            if not close:
                connection.shutdown(socket.SHUT_WR)
            images, errors = [], []
            while True:
                (message_id,) = struct.unpack("<H", io.read(2))
                if message_id == 4:
                    return images, errors
                if message_id == 1022:
                    images.append(ismrmrd.Image.deserialize_from(io.read))
                else:
                    (length,) = struct.unpack("<Q", io.read(8)) if message_id == 8 else struct.unpack("<I", io.read(4))
                    errors.append((message_id, io.read(length).decode()))


def config_file(name):
    return struct.pack("<H", 1) + name.encode().ljust(1024, b"\0")


def error(image, truth):
    """Relative error after the best scaling, because prewhitening changes the scale."""
    image = np.squeeze(image)
    return np.linalg.norm(image * (image * truth).sum() / (image**2).sum() - truth) / np.linalg.norm(truth)


def truth():
    return phantom()[0][:, :, N // 2 : N // 2 + N]


def test_root_sum_of_squares(port):
    waveform = ismrmrd.Waveform.from_array(np.ones((2, 5), dtype=np.uint32))
    images, errors = stream(port, config_file("ristretto.xml"), [waveform, *acquisitions()])
    assert not errors and len(images) == SLICES
    for s, image in enumerate(images):
        assert image.data.shape == (1, 1, N, N) and image.data.dtype == np.float32
        assert image.slice == s and image.image_type == ismrmrd.IMTYPE_MAGNITUDE
        assert tuple(image.field_of_view) == (200.0, 200.0, 5.0)
        assert tuple(image.position) == pytest.approx((0, 0, 10.0 * s), abs=1e-3)
        np.testing.assert_allclose(np.squeeze(image.data), np.abs(truth()[s]), atol=1e-5)


@pytest.mark.parametrize("method", ["sense", "grappa", "iterative"])
def test_undersampled(port, method):
    lines = [i for i in range(N) if i % 2 == 0 or abs(i - N // 2) < 12]
    config = text(2, '{"parameters": {"method": "%s", "regularizer": "TotalVariation", "iterations": "40"}}' % method)
    images, errors = stream(port, config, acquisitions(lines, noise=0.3, noise_scans=16))
    assert not errors and len(images) == SLICES
    for s, image in enumerate(images):
        assert error(image.data, truth()[s]) < {"sense": 0.3, "grappa": 0.15, "iterative": 0.15}[method]


def test_settings_after_the_header(port):
    config = config_file("ristretto") + text(5, '{"parameters": {"method": "sense", "coils": 3, "output": "complex"}}')
    images, errors = stream(port, config, acquisitions(frames=3))
    assert not errors and len(images) == 3 * SLICES
    assert images[0].data.dtype == np.complex64
    assert [(i.phase, i.slice) for i in images] == [(f, s) for f in range(3) for s in range(SLICES)]


def test_gadgetron_node(port):
    config = text(2, GADGETRON.format("<method>iterative</method><regularizer>TemporalTotalVariation</regularizer>"))
    images, errors = stream(port, config, acquisitions(frames=3, noise=0.3))
    assert not errors and len(images) == 3 * SLICES
    assert all(error(i.data, truth()[i.slice]) < 0.15 for i in images)


@pytest.mark.parametrize(
    "regularizer",
    [
        "L1Wavelet", "TotalVariation", "TotalGeneralizedVariation", "L2Image", "L1TemporalFourier",
        "TemporalTotalVariation", "LocallyLowRank", "LowRank",
    ],
)
def test_regularizers(port, regularizer):
    config = text(2, f'{{"method": "iterative", "regularizer": "{regularizer}", "iterations": 5}}')
    images, errors = stream(port, config, acquisitions(noise=0.1, frames=4))
    assert not errors and len(images) == 4 * SLICES
    assert all(error(i.data, truth()[i.slice]) < 0.05 for i in images)


def test_frames_with_different_lines(port):
    """Every frame alone has too few lines for coil maps, but the frames together have all of them."""
    config = text(2, '{"method": "iterative", "regularizer": "TemporalTotalVariation"}')
    images, errors = stream(port, config, acquisitions(lambda frame: range(frame % 4, N, 4), noise=0.1, frames=8))
    assert not errors and len(images) == 8 * SLICES
    assert all(error(i.data, truth()[i.slice]) < 0.15 for i in images)


def test_radial(port):
    # The disk of the phantom has the k-space of a jinc function, here on 64 spokes.
    spokes, samples, radius = 64, 128, 0.3
    from_center = (np.arange(samples) - samples // 2) / samples

    def profiles():
        for spoke in range(spokes):
            angle = np.pi * spoke / spokes
            trajectory = np.stack([np.cos(angle) * from_center, np.sin(angle) * from_center], axis=1).astype(np.float32)
            t = np.linspace(-1, 1, 2001)
            chord = np.sqrt(1 - t**2)
            values = [np.trapezoid(chord * np.exp(-2j * np.pi * k * N * radius * t), t) for k in from_center]
            yield_data = np.repeat(np.array(values, dtype=np.complex64)[None], COILS, axis=0)
            profile = ismrmrd.Acquisition.from_array(yield_data, trajectory)
            profile.idx.kspace_encode_step_1 = spoke
            profile.center_sample = samples // 2
            yield profile

    header = scan_header("radial")
    encoding = header.encoding[0]
    encoding.encodedSpace = encoding.reconSpace
    images, errors = stream(port, config_file("ristretto"), profiles(), header)
    assert not errors and len(images) == 1
    y, x = np.meshgrid(*(2 * [np.arange(N) - N // 2]), indexing="ij")
    assert error(images[0].data, (np.hypot(x, y) < N * radius).astype(np.float32)) < 0.25


GADGETRON_CHAIN = """<?xml version="1.0" encoding="UTF-8"?>
<configuration>
    <version>2</version>
    <readers>
        <reader><dll>gadgetron_core_readers</dll><classname>AcquisitionReader</classname></reader>
        <reader><dll>gadgetron_core_readers</dll><classname>WaveformReader</classname></reader>
    </readers>
    <writers>
        <writer><dll>gadgetron_core_writers</dll><classname>ImageWriter</classname></writer>
    </writers>
    <stream>
        <external><connect address="127.0.0.1" port="{}"/><configuration>{}</configuration></external>
    </stream>
</configuration>"""


@pytest.mark.skipif("GADGETRON_PORT" not in os.environ, reason="no Gadgetron")
def test_through_gadgetron(port):
    gadgetron = int(os.environ["GADGETRON_PORT"])
    waveform = ismrmrd.Waveform.from_array(np.ones((2, 5), dtype=np.uint32))
    config = text(2, GADGETRON_CHAIN.format(port, "<method>rss</method>"))
    images, errors = stream(gadgetron, config, [waveform, *acquisitions()])
    assert not errors and len(images) == SLICES
    for s, image in enumerate(images):
        assert image.slice == s
        np.testing.assert_allclose(np.squeeze(image.data), np.abs(truth()[s]), atol=1e-5)
    images, errors = stream(gadgetron, text(2, GADGETRON_CHAIN.format(port, "<method>magic</method>")), acquisitions())
    assert not images and any("method must be one of" in message for _, message in errors)


@pytest.mark.parametrize(
    "config, message",
    [
        (config_file("something_else.xml"), "unknown configuration something_else"),
        (text(2, '{"parameters": {"lamda": 1}}'), "unknown parameter lamda"),
        (text(2, '{"method": "magic"}'), "method must be one of"),
        (text(2, '{"iterations": "many"}'), "iterations must be a number"),
    ],
)
def test_errors(port, config, message):
    images, errors = stream(port, config, acquisitions())
    assert not images
    assert errors[0][0] == 5 and errors[0][1].startswith("ERR ") and message in errors[0][1]


def test_gadgetron_error(port):
    _, errors = stream(port, text(2, GADGETRON.format("<method>magic</method>")), acquisitions())
    assert errors[0][0] == 8 and "method must be one of" in errors[0][1]


def test_incomplete_scan(port):
    images, errors = stream(port, config_file("ristretto"), acquisitions(), close=False)
    assert not images and "ended before the scan was complete" in errors[0][1]
