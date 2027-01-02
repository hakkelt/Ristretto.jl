# Command Line, Python and MATLAB

Ristretto can be used without writing Julia, in two ways:

| | Command-line application | Server |
|---|---|---|
| Status | experimental: options and file formats may change between versions | |
| Contents | one compiled program, about 50 MB compressed | Julia with all of Ristretto |
| Setup | none | one command, about ten minutes; or a container image of about 600 MB |
| Regularizers | the list below, and their sums | all, and their sums |
| Other methods | GRAPPA, ESPIRiT coil maps, the adjoint | all that Ristretto exports |
| Computes on | the processor | the processor or a GPU |
| First result | at once | after 10 to 20 s for the start; a kind of problem that was not prepared for adds up to a minute of compilation, once per session |
| Used from | a shell, Python, MATLAB | Python, MATLAB, [reconstruction pipelines](@ref "Gadgetron and other MRD clients") |

The Python and MATLAB clients take the same description of a reconstruction for both, so moving from
one to the other changes only the line that opens the session. The local session refuses what the
application lacks with an error; it never computes something else.

## Installation of the server

From Python, or from MATLAB:

```python
import ristretto_mri as rs
rs.install()                 # rs.install(gpu="auto") to support the GPU of this computer
```

```matlab
addpath('lib/matlab/toolbox');
ristretto.install()          % ristretto.install('GPU', 'auto') to support the GPU of this computer
```

This downloads Julia and Ristretto to one directory, compiles them there and changes nothing else on the
computer. Both clients share the directory, which is named by the environment variable `RISTRETTO_HOME` and
is otherwise in the user's application data; deleting it uninstalls the server. An installed Julia of version 1.12 or later is used with
`rs.install(julia="julia")` or `ristretto.install('Julia', 'julia')`.

The code is compiled for the processor and the GPU of the computer that installs it. On another model,
as on the nodes of some clusters, the first start compiles again, which can take several minutes.

A [container](@ref Container) does without the installation.

### GPUs

`gpu="auto"` (`'GPU', 'auto'` in MATLAB) detects the kind of GPU, which can also be named. A session or a server
then uses the GPU when it is started with `rs.start(gpu=True)` or `ristretto.start('GPU', true)`.

| Name | GPUs | Status |
|---|---|---|
| `cuda` | NVIDIA | tested; about 2 GB more and ten minutes longer to install |
| `amdgpu` | AMD, on Linux; `amdgpu:gfx942` installs for GPUs of this architecture on a computer without one | not tested; about 4 GB more to download, and over 10 GB on the disk |
| `metal` | Apple, not in a container | not tested |
| `oneapi` | Intel, on Linux | not tested |

## Command-line application

Each [release](https://github.com/hakkelt/Ristretto.jl/releases) has the application for Linux (glibc 2.28 or
later) and Windows on x86-64 processors from 2013 on, and for Macs with Apple processors. Unpack the archive
anywhere and run `bin/ristretto`. It is not signed: on a Mac,
`xattr -dr com.apple.quarantine <directory>` lets a downloaded copy start.

```sh
ristretto espirit kspace maps
ristretto recon --regularizer tv --lambda 1 --maxit 100 kspace maps image
```

The files are in [BART](https://mrirecon.github.io/bart/)'s format, named without their extension:
k-space with the dimensions x, y, z, coils and, in dimension 10 (counted from 0), frames; coil maps
with x, y, z, coils. Cartesian k-space has its center in the middle and zeros where it was not
sampled. Non-Cartesian k-space has the dimensions 1, samples, spokes, coils and comes with
`--trajectory`, in cycles per field of view. The transform between image and k-space is unitary, as in
BART.

| `--regularizer` | Term |
|---|---|
| `wavelet` | [`L1Wavelet`](@ref) with `--wavelet` (any orthogonal wavelet, default `db2`), `--levels` (default 2) and `--padding` |
| `tv`, `atv`, `tv2` | [`TotalVariation`](@ref), [`AnisotropicTotalVariation`](@ref), [`SecondOrderTotalVariation`](@ref) |
| `tgv` | [`TotalGeneralizedVariation`](@ref) |
| `l1`, `l2`, `nonneg` | [`L1Image`](@ref), [`L2Image`](@ref), non-negative real image |
| `lowrank` | [`LowRank`](@ref) over the frames |
| `llr` | [`LocallyLowRank`](@ref) over the frames with `--block` (default 8) |
| `ttv`, `tfourier` | [`TemporalTotalVariation`](@ref), [`L1TemporalFourier`](@ref) |
| `joint`, `jointwavelet` | [`JointSparsity`](@ref) over the frames, of the image or of its wavelet coefficients |
| `none` | least squares without regularization |

Several terms are separated by commas, with one weight for all or one for each:
`--regularizer wavelet,tv --lambda 1,0.5`.

Three commands reconstruct without iterations or prepare the data:

| Command | Computes |
|---|---|
| `espirit KSPACE MAPS` | coil maps with [`ESPIRiT`](@ref) from the center of Cartesian k-space, averaged over the frames |
| `grappa KSPACE IMAGE` | [`GRAPPA`](@ref) of regularly undersampled 2D k-space with a fully sampled center; `--maps MAPS` combines the coils with maps, otherwise it is the root of their sum of squares |
| `adjoint KSPACE MAPS IMAGE` | the adjoint of the encoding, as [`DirectReconstruction`](@ref): for fully sampled Cartesian data the image, for non-Cartesian data (`--trajectory`) without density compensation |

`--lambda` has the meaning it has in [`reconstruct`](@ref): it counts in units of the image noise,
unless `--scaling none` is given. The environment variable `JULIA_NUM_THREADS` sets the number of
threads, by default one.

The licenses of the libraries and packages in the application are in its directory `share/licenses`.

## Python

```python
import numpy as np
import ristretto_mri as rs

acq = rs.AcquisitionInfo(
    rs.named(kspace, "kx", "ky", "coil"),
    sensitivity_maps=rs.named(maps, "x", "y", "coil"),
    subsampling=(slice(None), mask),
    image_size=(256, 256),
)
method = rs.IterativeReconstruction(rs.TotalVariation(1.0), maxit=100)

with rs.local("/path/to/ristretto") as session:      # the command-line application
    image = session.reconstruct(acq, method)
    maps = session.estimate_sensitivities(rs.named(calibration, "kx", "ky", "coil"), method=rs.ESPIRiT())

with rs.start() as session:                          # the server; rs.start(gpu=True) computes on a GPU
    image = session.reconstruct(acq, rs.IterativeReconstruction(rs.L1Wavelet(1.0), maxit=100, reltol=1e-4))
    acq = session.estimate_sensitivities(acq, method=rs.ESPIRiT())

np.abs(image.data)
```

Names with an upper-case letter describe a value and compute nothing. Functions are methods of the
session and run at once. A plain `str` names a dimension or an option (a Julia `Symbol`); `rs.Text("…")`
is a Julia string, for file names. Keywords such as `x₀` are written `x0`. **Dimension numbers and
indices count from 1**, as in Julia.

A result without a Python counterpart, such as an acquisition from `load_mrd` or `compress_coils`, stays
in the server; it can be passed to further calls, and its properties read.

A trajectory needs its dimensions named, as in
`trajectory=rs.named(points, "coord", "sample", "readout")` with k-space named
`"sample", "readout", "coil"`; what the session's `radial_trajectory` and its relatives return has names.

## MATLAB

```matlab
addpath('lib/matlab/toolbox');
acq = ristretto.expr('AcquisitionInfo', ristretto.array(kspace, {'kx', 'ky', 'coil'}), ...
    ristretto.kw('sensitivity_maps', ristretto.array(maps, {'x', 'y', 'coil'}), ...
                 'subsampling', {':', mask}, 'image_size', {256, 256}));
method = ristretto.expr('IterativeReconstruction', ristretto.expr('TotalVariation', 1), ristretto.kw('maxit', 100));

session = ristretto.local('/path/to/ristretto');     % or ristretto.start(), ristretto.start('GPU', true)
image = session.run('reconstruct', acq, method);
imagesc(abs(image.data));
```

`help ristretto.expr` lists how MATLAB values are passed. MATLAB does not keep trailing dimensions of
size 1; `ristretto.array` sets them.

## JavaScript

`lib/javascript` compiles the solvers of the command-line application to WebAssembly and runs them in a
web page, on one thread. It is experimental, not published as a package, and needs Chrome or Edge, version
137 or newer. Its README shows how to use it and how to build `demo.html`: a single page for lectures and
talks that simulates an undersampled scan and reconstructs it on the computer of the viewer, also without a
network.

## Container

The files in `container/` build the image:

```sh
apptainer build ristretto.sif container/ristretto.def
docker build -f container/Dockerfile -t ristretto .
```

`rs.start("ristretto.sif")` and `ristretto.start('ristretto.sif')` run it on the same computer and stop it
with the session; a Docker image is given by its name. An image supports one
kind of [GPU](@ref GPUs), given when it is built: `apptainer build --build-arg GPU=cuda …` or
`docker build --build-arg GPU=cuda …` for NVIDIA, which makes it about 2.7 GB large, and `GPU=amdgpu:gfx942` for AMD GPUs
of this architecture. Files are exchanged through the directory given as `data_dir` (`'DataDir'` in MATLAB), which `load_mrd` and
`save_image` see as their working directory.

For a server on another computer, start the container there with a token of your own, forward the port,
and connect:

```sh
APPTAINERENV_RISTRETTO_TOKEN=$TOKEN APPTAINERENV_RISTRETTO_PORT=8642 apptainer run --cleanenv ristretto.sif
ssh -L 8642:localhost:8642 compute-server
```

```python
session = rs.connect("http://127.0.0.1:8642", token)
```

Whoever has the token can use the server and read and write its data directory. The connection itself is
not encrypted, hence the SSH tunnel.

## Gadgetron and other MRD clients

A second server takes the profiles of a scan over the streaming protocol of
[MRD](https://ismrmrd.readthedocs.io) (ISMRMRD) and sends back the images. [Gadgetron](https://gadgetron.github.io)
and the clients of
[python-ismrmrd-server](https://github.com/kspaceKelvin/python-ismrmrd-server) speak this protocol, and so
do scanners with OpenRecon or FIRE.

```sh
python -m ristretto_mri mrd --port 9002              # --gpu to use the GPU
docker run -p 127.0.0.1:9002:9002 -e RISTRETTO_HOST=0.0.0.0 ristretto mrd
```

The configuration is named `ristretto`. Its parameters come as JSON, by themselves or under
`"parameters"`:

| Parameter | Values |
|---|---|
| `method` | `rss` (root sum of squares of the coil images, default), `sense`, `grappa` or `iterative` |
| `regularizer` | for `iterative`: `L1Wavelet` (default), `TotalVariation`, `TotalGeneralizedVariation`, `L2Image`, `L1TemporalFourier`, `TemporalTotalVariation`, `LocallyLowRank` or `LowRank` |
| `lambda` | weight of the regularizer; by default a starting value for it |
| `iterations` | default 30 |
| `coils` | number of virtual coils to compress to; default 0, which keeps all coils |
| `output` | `magnitude` (default) or `complex` |

Noise measurements in the scan are used to decorrelate the channels, sensitivity maps are estimated from the
scan, and the image is cropped to the field of view the header asks for. Any other parameter or value is an
error, which the client receives as a text. `sense` applies the adjoint of the encoding, so undersampled
scans need `grappa` or `iterative`. The maps come from the mean over all frames, contrasts and sets, so they
are wrong where the signal changes sign between these, as after an inversion pulse; use `rss` or `grappa` for
such scans. Images keep the size they were encoded with: they are not interpolated to
the matrix size of the header.

In Gadgetron the server is an `external` node of a stream, with the parameters as elements of its
`configuration`:

```xml
<external>
    <connect address="127.0.0.1" port="9002"/>
    <configuration>
        <method>iterative</method>
        <regularizer>TotalVariation</regularizer>
    </configuration>
</external>
```

The address is a number because Gadgetron tries only the first address a name such as `localhost` stands for.

The server is tested with Gadgetron and with recorded scans sent by an MRD client, but not on a scanner. It is
for research and not a medical device. **It has no authentication:** it listens to the same computer only unless
`--host` or `RISTRETTO_HOST` says otherwise, and should then be reachable from trusted computers only.

## Limits

- Functions cannot be sent, so a `PlugAndPlay` denoiser written in Python or MATLAB, and `on_iteration`,
  are not available.
- The application needs a processor with AVX2 and FMA (Intel Haswell or AMD Zen, or later).
