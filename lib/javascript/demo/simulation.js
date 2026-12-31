// Simulated acquisition of a 2D object with several receive coils.
//
// The object is given on a grid twice as fine as the image, so that the k-space also has the signal
// of detail the image cannot show. Images are arrays with x as the first, fastest index.
import { complex, mask, real } from '../src/messages.js';

/** Random numbers in [0, 1) that are the same for the same seed (mulberry32). */
export function generator(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), state | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 2 ** 32;
  };
}

/** In-place Fourier transform of `count` complex vectors of length `n`, a power of two. */
function transformVectors(a, n, count, sign) {
  const cos = new Float64Array(n / 2);
  const sin = new Float64Array(n / 2);
  for (let i = 0; i < n / 2; i++) {
    cos[i] = Math.cos((2 * Math.PI * i) / n);
    sin[i] = sign * Math.sin((2 * Math.PI * i) / n);
  }
  for (let v = 0; v < count; v++) {
    const base = 2 * n * v;
    for (let i = 1, j = 0; i < n; i++) {
      let bit = n >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      if (i < j) {
        for (let part = 0; part < 2; part++) {
          const t = a[base + 2 * i + part];
          a[base + 2 * i + part] = a[base + 2 * j + part];
          a[base + 2 * j + part] = t;
        }
      }
    }
    for (let half = 1; half < n; half *= 2) {
      const step = n / (2 * half);
      for (let start = 0; start < n; start += 2 * half) {
        for (let k = 0; k < half; k++) {
          const p = base + 2 * (start + k);
          const q = p + 2 * half;
          const c = cos[k * step];
          const s = sin[k * step];
          const re = a[q] * c - a[q + 1] * s;
          const im = a[q] * s + a[q + 1] * c;
          a[q] = a[p] - re;
          a[q + 1] = a[p + 1] - im;
          a[p] += re;
          a[p + 1] += im;
        }
      }
    }
  }
}

function transpose(a, n) {
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < j; i++) {
      for (let part = 0; part < 2; part++) {
        const p = 2 * (i + n * j) + part;
        const q = 2 * (j + n * i) + part;
        const t = a[p];
        a[p] = a[q];
        a[q] = t;
      }
    }
  }
}

// Moves the origin to index n / 2, before and after a transform whose size is a multiple of 4.
function alternate(a, n) {
  for (let j = 0; j < n; j++) {
    for (let i = (j + 1) % 2; i < n; i += 2) {
      a[2 * (i + n * j)] *= -1;
      a[2 * (i + n * j) + 1] *= -1;
    }
  }
}

/** In-place 2D Fourier transform, without scaling, with the origin at index n / 2 on both sides. */
export function transform(a, n, sign = -1) {
  alternate(a, n);
  transformVectors(a, n, n, sign);
  transpose(a, n);
  transformVectors(a, n, n, sign);
  transpose(a, n);
  alternate(a, n);
}

// Shepp-Logan phantom with the contrast of Toft: intensity, half axes, center, angle in degrees
const ELLIPSES = [
  [1, 0.69, 0.92, 0, 0, 0],
  [-0.8, 0.6624, 0.874, 0, -0.0184, 0],
  [-0.2, 0.11, 0.31, 0.22, 0, -18],
  [-0.2, 0.16, 0.41, -0.22, 0, 18],
  [0.1, 0.21, 0.25, 0, 0.35, 0],
  [0.1, 0.046, 0.046, 0, 0.1, 0],
  [0.1, 0.046, 0.046, 0, -0.1, 0],
  [0.1, 0.046, 0.023, -0.08, -0.605, 0],
  [0.1, 0.023, 0.023, 0, -0.606, 0],
  [0.1, 0.023, 0.046, 0.06, -0.605, 0],
];

/** The Shepp-Logan phantom with `m` x `m` points, each the mean over 3 x 3 positions. */
export function phantom(m) {
  const image = new Float32Array(m * m);
  for (const [value, a, b, x0, y0, degrees] of ELLIPSES) {
    const c = Math.cos((degrees * Math.PI) / 180);
    const s = Math.sin((degrees * Math.PI) / 180);
    for (let j = 0; j < m; j++) {
      for (let i = 0; i < m; i++) {
        let inside = 0;
        for (let sub = 0; sub < 9; sub++) {
          const x = ((i + ((sub % 3) - 1) / 3) * 2) / m - 1 - x0;
          const y = 1 - ((j + (Math.floor(sub / 3) - 1) / 3) * 2) / m - y0;
          inside += ((x * c + y * s) / a) ** 2 + ((y * c - x * s) / b) ** 2 <= 1;
        }
        image[i + m * j] += (value * inside) / 9;
      }
    }
  }
  return image;
}

/** Sensitivities of `coils` coils around the object, on n x n points. Their squares add up to one. */
export function coilMaps(n, coils) {
  const maps = new Float32Array(2 * n * n * coils);
  const re = new Float64Array(coils);
  const im = new Float64Array(coils);
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) {
      const x = i / n - 0.5;
      const y = j / n - 0.5;
      let power = 0;
      for (let c = 0; c < coils; c++) {
        const angle = (2 * Math.PI * c) / coils;
        const dx = x - 0.55 * Math.cos(angle);
        const dy = y - 0.55 * Math.sin(angle);
        const size = coils === 1 ? 1 : Math.exp(-(dx * dx + dy * dy) / 0.3);
        const phase = coils === 1 ? 0 : angle + 1.5 * (dx * Math.sin(angle) - dy * Math.cos(angle));
        re[c] = size * Math.cos(phase);
        im[c] = size * Math.sin(phase);
        power += size * size;
      }
      for (let c = 0; c < coils; c++) {
        maps[2 * (i + n * (j + n * c))] = re[c] / Math.sqrt(power);
        maps[2 * (i + n * (j + n * c)) + 1] = im[c] / Math.sqrt(power);
      }
    }
  }
  return maps;
}

// Kaiser-Bessel kernel over WIDTH grid points for twofold oversampling
const WIDTH = 6;
const BETA = Math.PI * Math.sqrt((WIDTH / 2) ** 2 * 1.5 ** 2 - 0.8);
function bessel(x) {
  let sum = 1;
  for (let k = 1, term = 1; term > 1e-9 * sum; k++) {
    term *= (x / (2 * k)) ** 2;
    sum += term;
  }
  return sum;
}
const kernel = (t) => (Math.abs(t) < WIDTH / 2 ? bessel(BETA * Math.sqrt(1 - ((2 * t) / WIDTH) ** 2)) : 0);
const kernelTransform = (x) => {
  const root = Math.sqrt(BETA ** 2 - (Math.PI * WIDTH * x) ** 2);
  return (WIDTH * Math.sinh(root)) / root;
};

/**
 * K-space of an object on 2n x 2n points as each coil receives it, on a grid with half the spacing
 * of the image's k-space; scaled as the transform of an n x n image without normalization.
 * With `forInterpolation`, `interpolate` can evaluate it between the grid points.
 */
export async function coilSpectra(object, n, coils, forInterpolation, pause = () => {}) {
  const m = 2 * n;
  const size = 4 * n;
  const maps = coilMaps(m, coils);
  const spectra = [];
  const weight = Float64Array.from({ length: m }, (_, i) => (forInterpolation ? 1 / kernelTransform((i - n) / size) : 1));
  for (let c = 0; c < coils; c++) {
    const grid = new Float64Array(2 * size * size);
    for (let j = 0; j < m; j++) {
      for (let i = 0; i < m; i++) {
        const value = (object[i + m * j] * weight[i] * weight[j]) / 4;
        const to = 2 * (i + n + size * (j + n));
        const from = 2 * (i + m * (j + m * c));
        grid[to] = value * maps[from];
        grid[to + 1] = value * maps[from + 1];
      }
    }
    transform(grid, size);
    spectra.push(grid);
    await pause();
  }
  return spectra;
}

/** Value of a spectrum at a point in cycles per field of view, written to `out` at `index`. */
function interpolate(spectrum, size, kx, ky, out, index) {
  const u = 2 * kx + size / 2;
  const v = 2 * ky + size / 2;
  const i0 = Math.ceil(u - WIDTH / 2);
  const j0 = Math.ceil(v - WIDTH / 2);
  let re = 0;
  let im = 0;
  for (let j = j0; j < j0 + WIDTH; j++) {
    const wy = kernel(j - v);
    for (let i = i0; i < i0 + WIDTH; i++) {
      const w = wy * kernel(i - u);
      const p = 2 * (i + size * j);
      re += w * spectrum[p];
      im += w * spectrum[p + 1];
    }
  }
  out[index] = re;
  out[index + 1] = im;
}

/** Which of the `n` k-space lines are acquired: about n / acceleration, with a block in the center. */
export function sampledLines(n, acceleration, pattern, seed) {
  const lines = new Array(n).fill(false);
  const wanted = Math.round(n / acceleration);
  const block = Math.min(Math.round(n / 16), Math.floor(wanted / 2));
  for (let i = 0; i < block; i++) lines[n / 2 - Math.floor(block / 2) + i] = true;
  if (pattern === 'regular') {
    const step = Math.max(1, (n - block) / (wanted - block));
    for (let i = 0; Math.floor(i * step) < n; i++) lines[Math.floor(i * step)] = true;
    return lines;
  }
  const random = generator(seed);
  for (let count = block; count < wanted; ) {
    const i = Math.floor(n * random());
    const distance = Math.abs(i - n / 2) / (n / 2);
    if (lines[i] || random() > (1 - distance) ** 2 + 0.05) continue;
    lines[i] = true;
    count++;
  }
  return lines;
}

/** Radial trajectory with the golden angle, in cycles per voxel: 2 x samples x spokes. */
export function radialTrajectory(n, spokes) {
  const samples = 2 * n;
  const trajectory = new Float32Array(2 * samples * spokes);
  for (let s = 0; s < spokes; s++) {
    const angle = s * Math.PI * (Math.sqrt(5) - 1) / 2;
    for (let r = 0; r < samples; r++) {
      const radius = (r - n) / samples;
      trajectory[2 * (r + samples * s)] = radius * Math.cos(angle);
      trajectory[2 * (r + samples * s) + 1] = radius * Math.sin(angle);
    }
  }
  return trajectory;
}

/**
 * The acquired data: `kspace`, `trajectory` or `lines`, and `shown`, the magnitude of the k-space
 * on n x n points. `noise` is the standard deviation in a fully sampled image.
 */
export function acquire(spectra, n, { pattern, acceleration, noise, seed = 1 }) {
  const size = 4 * n;
  const coils = spectra.length;
  const shown = new Float32Array(n * n);
  const show = (i, j, re, im) => {
    if (i >= 0 && i < n && j >= 0 && j < n) shown[i + n * j] = Math.max(shown[i + n * j], Math.hypot(re, im));
  };
  const random = generator(seed + 1);
  const addNoise = (data) => {
    const sigma = (noise * n) / Math.SQRT2;
    for (let i = 0; i < data.length; i += 2) {
      const radius = sigma * Math.sqrt(-2 * Math.log(1 - random()));
      const angle = 2 * Math.PI * random();
      data[i] += radius * Math.cos(angle);
      data[i + 1] += radius * Math.sin(angle);
    }
  };

  if (pattern === 'radial') {
    const spokes = Math.round(n / acceleration);
    const samples = 2 * n;
    const trajectory = radialTrajectory(n, spokes);
    const data = new Float32Array(2 * samples * spokes * coils);
    spectra.forEach((spectrum, c) => {
      for (let p = 0; p < samples * spokes; p++)
        interpolate(spectrum, size, n * trajectory[2 * p], n * trajectory[2 * p + 1], data, 2 * (p + samples * spokes * c));
    });
    addNoise(data);
    for (let p = 0; p < data.length / 2; p++) {
      const q = p % (samples * spokes);
      show(Math.round(n * trajectory[2 * q] + n / 2), Math.round(n * trajectory[2 * q + 1] + n / 2), data[2 * p], data[2 * p + 1]);
    }
    return {
      kspace: complex(data, [samples, spokes, coils], ['sample', 'spoke', 'coil']),
      trajectory: real(trajectory, [2, samples, spokes], ['coord', 'sample', 'spoke']),
      count: spokes,
      shown,
    };
  }

  const lines = sampledLines(n, acceleration, pattern, seed);
  const index = lines.flatMap((sampled, j) => (sampled ? [j] : []));
  const data = new Float32Array(2 * n * index.length * coils);
  spectra.forEach((spectrum, c) => {
    index.forEach((j, l) => {
      for (let i = 0; i < n; i++) {
        const from = 2 * (2 * i + n + size * (2 * j + n));
        const to = 2 * (i + n * (l + index.length * c));
        data[to] = spectrum[from];
        data[to + 1] = spectrum[from + 1];
      }
    });
  });
  addNoise(data);
  for (let p = 0; p < data.length / 2; p++)
    show(p % n, index[Math.floor(p / n) % index.length], data[2 * p], data[2 * p + 1]);
  return { kspace: complex(data, [n, index.length, coils], ['kx', 'ky', 'coil']), lines: mask(lines), count: index.length, shown };
}

/** The object as an n x n image: what complete data without noise would show. */
export function reference(object, n) {
  const m = 2 * n;
  const fine = new Float64Array(2 * m * m);
  for (let p = 0; p < m * m; p++) fine[2 * p] = object[p];
  transform(fine, m);
  const grid = new Float64Array(2 * n * n);
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < 2 * n; i++) grid[2 * n * j + i] = fine[2 * (n / 2 + m * (j + n / 2)) + i] / (4 * n * n);
  }
  transform(grid, n, 1);
  return magnitude(grid);
}

export function magnitude(data) {
  return Float32Array.from({ length: data.length / 2 }, (_, i) => Math.hypot(data[2 * i], data[2 * i + 1]));
}
