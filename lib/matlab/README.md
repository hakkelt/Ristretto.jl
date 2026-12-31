# Ristretto for MATLAB

MATLAB client for the MRI reconstruction package
[Ristretto](https://github.com/hakkelt/Ristretto.jl). It runs reconstructions with the compiled
command-line application (`ristretto.local`), or with a server that has all of Ristretto
(`ristretto.start`), which `ristretto.install` sets up. No Julia code is needed.

```matlab
addpath('lib/matlab/toolbox');
ristretto.install();         % once, about ten minutes
session = ristretto.start();
image = session.run('reconstruct', ristretto.expr('AcquisitionInfo', ristretto.array(kspace, {'kx', 'ky', 'coil'})));
```

See the [documentation](https://hakkelt.github.io/Ristretto.jl/dev/other_languages/).
