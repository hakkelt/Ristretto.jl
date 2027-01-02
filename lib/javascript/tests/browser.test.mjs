// Runs the module and the demo in Chrome or Edge (CHROME_PATH). With the path of the command-line
// application in RISTRETTO_CLI, its images are compared with the module's.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { extname, join } from 'node:path';
import { after, before, test } from 'node:test';
import { fileURLToPath } from 'node:url';
import puppeteer from 'puppeteer-core';
import { readMessage } from '../src/messages.js';

const ROOT = fileURLToPath(new URL('..', import.meta.url));
const TYPES = { '.js': 'text/javascript', '.mjs': 'text/javascript', '.wasm': 'application/wasm', '.html': 'text/html' };
let browser, server, page, directory;

before(async () => {
  directory = mkdtempSync(join(tmpdir(), 'ristretto-'));
  // Without the headers for cross-origin isolation, which static hosts do not send
  server = createServer((request, response) => {
    if (request.url === '/') return response.writeHead(200, { 'content-type': 'text/html' }).end('<!doctype html>');
    try {
      response.writeHead(200, { 'content-type': TYPES[extname(request.url)] }).end(readFileSync(join(ROOT, request.url)));
    } catch {
      response.writeHead(404).end();
    }
  });
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  browser = await puppeteer.launch({
    executablePath: process.env.CHROME_PATH ?? '/usr/bin/google-chrome',
    args: process.env.CHROME_ARGS?.split(' ') ?? [],
  });
  page = await browser.newPage();
  await page.goto(`http://127.0.0.1:${server.address().port}/`);
  await page.evaluate(async () => {
    const [client, simulation] = await Promise.all([import('/src/index.js'), import('/demo/simulation.js')]);
    const session = await client.Ristretto.load();
    const n = 64;
    const coils = 4;
    const object = simulation.phantom(2 * n);
    const truth = simulation.reference(object, n);
    const acquisition = async (pattern) => {
      const spectra = await simulation.coilSpectra(object, n, coils, pattern === 'radial');
      const data = simulation.acquire(spectra, n, { pattern, acceleration: 2, noise: 0.01 });
      const maps = client.complex(simulation.coilMaps(n, coils), [n, n, coils], ['x', 'y', 'coil']);
      return client.call('AcquisitionInfo', [data.kspace], {
        sensitivity_maps: maps,
        image_size: client.tuple(n, n),
        trajectory: data.trajectory ?? null,
        subsampling: data.lines ? client.tuple(client.colon, data.lines) : null,
      });
    };
    Object.assign(globalThis, { client, simulation, session, truth, acquisition });
  });
});
after(async () => {
  await browser?.close();
  server?.close();
  if (directory) rmSync(directory, { recursive: true, force: true });
});

const CASES = {
  'least squares': ['regular', [], 0.16],
  'total variation': ['random', [['TotalVariation', [1]]], 0.16],
  'total generalized variation': ['random', [['TotalGeneralizedVariation', [1]]], 0.16],
  'wavelets and total variation': ['random', [['L1Wavelet', [0.5]], ['TotalVariation', [0.5]]], 0.16],
  'radial total variation': ['radial', [['TotalVariation', [1]]], 0.25],
  // Conjugate gradients magnify rounding errors a thousandfold when they go on for longer.
  'radial least squares': ['radial', [], 0.4, 5],
};
for (const [title, [pattern, terms, bound, maxit = 50]] of Object.entries(CASES)) {
  test(title, async () => {
    const { error, request, response } = await page.evaluate(
      async (pattern, terms, maxit) => {
        const method = client.call('IterativeReconstruction', terms.map(([name, args]) => client.call(name, args)), { maxit });
        const message = client.writeMessage(client.call('reconstruct', [await acquisition(pattern), method]));
        const { response } = await session.evaluateMessage(message);
        const result = client.readMessage(response);
        if (result.kind === 'error') throw new Error(result.message);
        const image = simulation.magnitude(result.data.data);
        const norm = (values) => Math.sqrt(values.reduce((sum, value) => sum + value ** 2, 0));
        const text = (bytes) => bytes.reduce((all, byte) => all + String.fromCharCode(byte), '');
        return { error: norm(image.map((v, i) => v - truth[i])) / norm(truth), request: btoa(text(message)), response: btoa(text(response)) };
      },
      pattern,
      terms,
      maxit,
    );
    assert.ok(error < bound, `relative error ${error}`);
    if (!process.env.RISTRETTO_CLI) return;
    const paths = ['request', 'response'].map((name) => join(directory, name));
    writeFileSync(paths[0], Buffer.from(request, 'base64'));
    execFileSync(process.env.RISTRETTO_CLI, ['evaluate', ...paths]);
    const [a, b] = [readFileSync(paths[1]), Buffer.from(response, 'base64')].map((bytes) => readMessage(new Uint8Array(bytes)).data.data);
    let difference = 0;
    let total = 0;
    a.forEach((value, i) => {
      difference += (value - b[i]) ** 2;
      total += value ** 2;
    });
    assert.ok(Math.sqrt(difference / total) < 1e-4, `difference to the application ${Math.sqrt(difference / total)}`);
  });
}

test('coil maps and GRAPPA agree with the fully sampled image', async () => {
  const errors = await page.evaluate(async () => {
    const n = 64;
    const coils = 4;
    const spectra = await simulation.coilSpectra(simulation.phantom(2 * n), n, coils, false);
    const full = simulation.acquire(spectra, n, { pattern: 'regular', acceleration: 1, noise: 0.01 }).kspace;
    const { call, complex, mask, tuple, colon } = client;
    const size = { image_size: tuple(n, n) };
    const image = async (acquisition, method) => Float64Array.from((await session.reconstruct(acquisition, method)).data.data);
    const reference = await image(call('AcquisitionInfo', [full], size), call('DirectReconstruction', [call('RootSumSquares')]));

    const maps = await session.estimateSensitivities(full);
    const combined = simulation.magnitude(await image(call('AcquisitionInfo', [full], { ...size, sensitivity_maps: maps }), call('DirectReconstruction')));

    const lines = Array.from({ length: n }, (_, j) => j % 2 === 0 || Math.abs(j - n / 2) < 12);
    const index = lines.flatMap((sampled, j) => (sampled ? [j] : []));
    const data = new Float32Array(2 * n * index.length * coils);
    for (let c = 0; c < coils; c++)
      index.forEach((j, l) => data.set(full.data.subarray(2 * n * (j + n * c), 2 * n * (j + 1 + n * c)), 2 * n * (l + index.length * c)));
    const undersampled = call('AcquisitionInfo', [complex(data, [n, index.length, coils], ['kx', 'ky', 'coil'])], { ...size, subsampling: tuple(colon, mask(lines)) });
    const filled = await image(undersampled, call('GRAPPA'));

    const norm = (values) => Math.sqrt(values.reduce((sum, value) => sum + value ** 2, 0));
    return [combined, filled].map((values) => norm(reference.map((v, i) => values[i] - v)) / norm(reference));
  });
  for (const error of errors) assert.ok(error < 0.1, `relative errors ${errors}`);
});

test('errors of Ristretto reach the caller', async () => {
  const error = await page.evaluate(async () => {
    const method = client.call('IterativeReconstruction', [client.call('StructuredLowRank', [1])]);
    return session.reconstruct(await acquisition('random'), method).catch((e) => [e.name, e.message]);
  });
  assert.equal(error[0], 'UnsupportedError');
  assert.match(error[1], /StructuredLowRank/);
});

test('a canceled reconstruction rejects and the session goes on', async () => {
  const [name, kind] = await page.evaluate(async () => {
    const acq = await acquisition('random');
    const method = (maxit) => client.call('IterativeReconstruction', [client.call('TotalVariation', [1])], { maxit });
    const long = session.reconstruct(acq, method(100000)).catch((e) => e.name);
    await new Promise((resolve) => setTimeout(resolve, 500));
    session.cancel();
    return [await long, (await session.reconstruct(acq, method(5))).kind];
  });
  assert.deepEqual([name, kind], ['AbortError', 'image']);
});

test('the demo runs when it is opened from a file', async () => {
  const demo = await browser.newPage();
  await demo.goto(new URL('../dist/demo.html', import.meta.url).href);
  const settled = () =>
    demo.waitForFunction(() => /^Reconstructed in|failed/.test(document.getElementById('status').textContent + document.getElementById('status').className), { timeout: 60000 });
  const error = () => demo.$eval('#result-text', (e) => Number(e.textContent.match(/error ([\d.]+) %/)[1]));
  await settled();
  assert.ok((await error()) < 15);
  await demo.select('#pattern', 'radial');
  await demo.waitForFunction(() => document.getElementById('kspace-text').textContent.includes('spokes'));
  await settled();
  assert.ok((await error()) < 30);
  await demo.close();
});
