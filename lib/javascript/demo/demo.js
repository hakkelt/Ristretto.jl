import { Ristretto, call, colon, complex, name, tuple } from '../src/index.js';
import { acquire, coilMaps, coilSpectra, magnitude, phantom, reference } from './simulation.js';

const $ = (id) => document.getElementById(id);
const text = (id) => $(id).textContent;

const REGULARIZERS = {
  none: { terms: () => [], julia: () => [] },
  tv: { terms: (w) => [call('TotalVariation', [w])], julia: (w) => [`TotalVariation(${w})`] },
  tgv: { terms: (w) => [call('TotalGeneralizedVariation', [w])], julia: (w) => [`TotalGeneralizedVariation(${w})`] },
  wavelet: {
    terms: (w) => [call('L1Wavelet', [w], { wavelet: name('WT.db4'), levels: 3 })],
    julia: (w) => [`L1Wavelet(${w}; wavelet = WT.db4, levels = 3)`],
  },
  both: {
    terms: (w) => [...REGULARIZERS.wavelet.terms(w), ...REGULARIZERS.tv.terms(w)],
    julia: (w) => [...REGULARIZERS.wavelet.julia(w), ...REGULARIZERS.tv.julia(w)],
  },
};

const rounded = (value) => Number(value.toPrecision(2));
function readControls() {
  const number = (id) => Number($(id).value);
  return {
    source: $('source').value,
    n: number('size'),
    pattern: $('pattern').value,
    acceleration: number('acceleration'),
    coils: number('coils'),
    noise: rounded(10 ** number('noise')),
    regularizer: $('regularizer').value,
    weight: rounded(10 ** number('weight')),
    iterations: number('iterations'),
  };
}

function draw(id, n, values, scale) {
  const canvas = $(id);
  if (canvas.width !== n || canvas.height !== n) canvas.width = canvas.height = n;
  const image = new ImageData(n, n);
  values.forEach((value, i) => image.data.set([255 * value * scale, 255 * value * scale, 255 * value * scale, 255], 4 * i));
  canvas.getContext('2d').putImageData(image, 0, 0);
}

let picture = null; // the user's own, an ImageBitmap
function pictureOnGrid(m) {
  const canvas = new OffscreenCanvas(m, m);
  const context = canvas.getContext('2d');
  context.imageSmoothingQuality = 'high';
  // The largest square in the middle of the picture
  const side = Math.min(picture.width, picture.height);
  context.drawImage(picture, (picture.width - side) / 2, (picture.height - side) / 2, side, side, 0, 0, m, m);
  const { data } = context.getImageData(0, 0, m, m);
  return Float32Array.from({ length: m * m }, (_, i) => (0.299 * data[4 * i] + 0.587 * data[4 * i + 1] + 0.114 * data[4 * i + 2]) / 255);
}

// The last value of `make`, computed again when the key changes
function cached(make) {
  let last = { key: null, value: null };
  return (...args) => {
    const key = JSON.stringify(args);
    if (last.key !== key) last = { key, value: make(...args) };
    return last.value;
  };
}
const pause = () => new Promise((resolve) => setTimeout(resolve));
const objectOf = cached((source, version, n) => (source === 'file' ? pictureOnGrid(2 * n) : phantom(2 * n)));
const referenceOf = cached((source, version, n) => reference(objectOf(source, version, n), n));
const mapsOf = cached((n, coils) => coilMaps(n, coils));
const spectraOf = cached((source, version, n, coils, radial) => coilSpectra(objectOf(source, version, n), n, coils, radial, pause));

function acquisitionOf(data, n, coils) {
  const keywords = { sensitivity_maps: complex(mapsOf(n, coils), [n, n, coils], ['x', 'y', 'coil']), image_size: tuple(n, n) };
  if (data.trajectory) keywords.trajectory = data.trajectory;
  else keywords.subsampling = tuple(colon, data.lines);
  return call('AcquisitionInfo', [data.kspace], keywords);
}
const methodOf = ({ regularizer, weight }, maxit) => call('IterativeReconstruction', REGULARIZERS[regularizer].terms(weight), { maxit });

function juliaCode({ n, pattern, regularizer, weight, iterations }) {
  const sampling = pattern === 'radial' ? 'trajectory' : 'subsampling = (:, mask)';
  const literal = Number.isInteger(weight) ? `${weight}.0` : `${weight}`;
  const terms = REGULARIZERS[regularizer].julia(literal).map((term) => `    ${term}`).join(',\n');
  return `using Ristretto

acq = AcquisitionInfo(
    kspace;
    ${sampling},
    sensitivity_maps = maps,
    image_size = (${n}, ${n}),
)
method = IterativeReconstruction(${terms && `\n${terms}`};
    maxit = ${iterations},
)
image = reconstruct(acq, method)`;
}

const percent = (value) => `${(100 * value).toFixed(1)} %`;
const duration = (ms) => (ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`);
function relativeError(image, truth) {
  let difference = 0;
  let total = 0;
  truth.forEach((value, i) => {
    difference += (image[i] - value) ** 2;
    total += value ** 2;
  });
  return Math.sqrt(difference / total);
}

function status(message, failed = false) {
  $('status').textContent = message;
  $('status').classList.toggle('failed', failed);
}

let session = null;
let current = 0; // number of the latest update; an older one stops when it notices
let version = 0; // of the user's picture

async function update({ animate = false } = {}) {
  const id = ++current;
  const outdated = () => id !== current;
  const settings = readControls();
  const { source, n, pattern, acceleration, coils, noise, iterations } = settings;
  $('code').querySelector('pre').textContent = juliaCode(settings);
  session.cancel();
  status('Simulating the scan…');
  await pause();
  const truth = referenceOf(source, version, n);
  const spectra = await spectraOf(source, version, n, coils, pattern === 'radial');
  if (outdated()) return;
  const data = acquire(spectra, n, { pattern, acceleration, noise });
  draw('reference', n, truth, 1);
  const peak = data.shown.reduce((a, b) => Math.max(a, b), 0);
  draw('kspace', n, data.shown.map((value) => Math.log1p((1000 * value) / peak)), 1 / Math.log(1001));
  $('kspace-text').textContent = `${data.count} of ${n} ${pattern === 'radial' ? 'spokes' : 'lines'}`;

  status('Reconstructing…');
  const acquisition = acquisitionOf(data, n, coils);
  const run = async (method) => {
    const result = await session.reconstruct(acquisition, method);
    const image = magnitude(result.data.data);
    return { image, error: relativeError(image, truth), milliseconds: result.milliseconds };
  };
  const first = await run(call('IterativeReconstruction', [], { maxit: 1 }));
  if (outdated()) return;
  draw('adjoint', n, first.image, 1);
  $('adjoint-text').textContent = `error ${percent(first.error)}`;

  const steps = animate ? [1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 75, 100, 150].filter((step) => step < iterations) : [];
  for (const step of [...steps, iterations]) {
    const shown = performance.now();
    const { image, error, milliseconds } = await run(methodOf(settings, step));
    if (outdated()) return;
    draw('result', n, image, 1);
    draw('error', n, image.map((value, i) => Math.abs(value - truth[i])), 4);
    $('result-text').textContent = `${step} iteration${step === 1 ? '' : 's'}, error ${percent(error)}`;
    status(`Reconstructed in ${duration(milliseconds)}.`);
    if (animate) await new Promise((resolve) => setTimeout(resolve, 400 - (performance.now() - shown)));
    if (outdated()) return;
  }
}

function start(options) {
  update(options).catch((error) => {
    if (error.name !== 'AbortError') status(`${error.name}: ${error.message}`, true);
  });
}
let timer;
function changed() {
  for (const output of document.querySelectorAll('output')) {
    const settings = readControls();
    output.textContent = {
      acceleration: `${settings.acceleration}×`,
      noise: percent(settings.noise),
      weight: settings.regularizer === 'none' ? '–' : settings.weight,
      iterations: settings.iterations,
    }[output.htmlFor.value];
  }
  $('weight').disabled = $('regularizer').value === 'none';
  clearTimeout(timer);
  timer = setTimeout(start, 120);
}

async function usePicture(file) {
  if (!file) return;
  try {
    picture = await createImageBitmap(file);
  } catch {
    status(`${file.name} is not an image this browser can read.`, true);
    return;
  }
  version++;
  $('source').value = 'file';
  changed();
}

async function unpack(base64) {
  const bytes = Uint8Array.from(atob(base64), (character) => character.charCodeAt(0));
  return new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
}

async function main() {
  const workerUrl = URL.createObjectURL(new Blob([text('worker')], { type: 'text/javascript' }));
  session = await Ristretto.load(await unpack(text('wasm')), { createWorker: () => new Worker(workerUrl) });
  $('controls').addEventListener('input', (event) => {
    if (event.target.id === 'file') return;
    if (event.target.id === 'source' && event.target.value === 'file') {
      if (!picture) event.target.value = 'phantom';
      $('file').click();
      return;
    }
    changed();
  });
  $('controls').addEventListener('submit', (event) => event.preventDefault());
  $('file').addEventListener('change', (event) => usePicture(event.target.files[0]));
  $('play').addEventListener('click', () => start({ animate: true }));
  document.addEventListener('dragover', (event) => event.preventDefault());
  document.addEventListener('drop', (event) => {
    event.preventDefault();
    usePicture(event.dataTransfer.files[0]);
  });
  changed();
}
main().catch((error) => status(error.message, true));
