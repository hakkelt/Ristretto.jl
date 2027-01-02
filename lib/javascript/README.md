# ristretto-mri for JavaScript

MRI reconstruction in the browser, with solvers of [Ristretto](https://github.com/hakkelt/Ristretto.jl)
compiled to WebAssembly. It is experimental and not published yet.

```js
import { Ristretto, call, colon, complex, mask, tuple } from './src/index.js';

const session = await Ristretto.load();
const acquisition = call('AcquisitionInfo', [complex(kspace, [256, lines, 8], ['kx', 'ky', 'coil'])], {
  sensitivity_maps: complex(maps, [256, 256, 8], ['x', 'y', 'coil']),
  subsampling: tuple(colon, mask(sampled)),
  image_size: tuple(256, 256),
});
const method = call('IterativeReconstruction', [call('TotalVariation', [1])], { maxit: 50 });
const { data } = await session.reconstruct(acquisition, method);
```

`kspace`, `maps` and `data.data` are typed arrays in column-major order (the first index changes
fastest) with real and imaginary parts one after the other. `session.estimateSensitivities(kspace)` computes coil
maps with ESPIRiT, and `call('GRAPPA')` is another method. The methods and regularizers are those of the
[command-line application](https://hakkelt.github.io/Ristretto.jl/dev/other_languages/). The computation
runs in a Web Worker on one thread; `session.cancel()` ends it.

The module needs 64-bit WebAssembly memory: Chrome or Edge, version 137 or newer.

## Demo

`dist/demo.html` is a page for teaching: it simulates an undersampled scan of a phantom or of a picture
of your own and reconstructs it while you change the sampling, the noise, the regularizer and its weight.
It is a single file of 4 MB that needs neither a server nor a network.

## Licenses

Ristretto is under the MIT license. The module also contains Julia packages, the runtime of Julia and libraries,
among them GMP and MPFR under the LGPL; the files `LICENSE-*` and `THIRD_PARTY.md` in `dist` have their terms.
The build below links the module again, also with other versions of these libraries.

## Build and test

On Linux x86-64 with Julia 1.13 and Node 22 or newer, from the root of the repository:

```sh
julia --project=app/wasm -e 'using Pkg; Pkg.instantiate()'
julia --project=app/wasm app/wasm/build.jl      # dist/ristretto.wasm
cd lib/javascript
npm install
npm run demo                                    # dist/demo.html
npm test                                        # in Chrome, at CHROME_PATH
```
