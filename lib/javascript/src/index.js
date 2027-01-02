import { call, readMessage, writeMessage } from './messages.js';

export * from './messages.js';

/** An error raised by Ristretto; `name` is the type of the Julia exception. */
export class RistrettoError extends Error {
  constructor({ error, message }) {
    super(message);
    this.name = error;
  }
}

/** True if this browser can run the module: 64-bit WebAssembly memory is needed. */
export function isSupported() {
  try {
    // A module that has nothing but a 64-bit memory
    return WebAssembly.validate(new Uint8Array([0, 0x61, 0x73, 0x6d, 1, 0, 0, 0, 5, 3, 1, 4, 1]));
  } catch {
    return false;
  }
}

const defaultWorker = () => new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });

/** Reconstruction in a Web Worker. */
export class Ristretto {
  #module;
  #createWorker;
  #worker = null;
  #pending = new Map();
  #lastId = 0;

  /**
   * `wasm` is the module: a URL, a Response, its bytes, or a compiled WebAssembly.Module.
   * `createWorker` makes the worker from another place than `worker.js` next to this file.
   */
  static async load(wasm = new URL('../dist/ristretto.wasm', import.meta.url), { createWorker = defaultWorker } = {}) {
    if (!isSupported()) throw new Error('this browser lacks 64-bit WebAssembly memory; use Chrome or Edge, version 137 or newer');
    let source = wasm;
    if (typeof source === 'string' || source instanceof URL) source = await fetch(source);
    if (source instanceof Response) {
      if (!source.ok) throw new Error(`${source.url}: ${source.status} ${source.statusText}`);
      source = await source.arrayBuffer();
    }
    const module = source instanceof WebAssembly.Module ? source : await WebAssembly.compile(source);
    return new Ristretto(module, createWorker);
  }

  constructor(module, createWorker = defaultWorker) {
    this.#module = module;
    this.#createWorker = createWorker;
    this.#start();
  }

  #start() {
    this.#worker = this.#createWorker();
    this.#worker.onmessage = ({ data }) => {
      const request = this.#pending.get(data.id);
      if (!request) return;
      this.#pending.delete(data.id);
      if (data.failure) request.reject(new Error(data.failure));
      else request.resolve(data);
    };
    this.#worker.onerror = (event) => this.#stop(new Error(event.message || 'the worker did not start'));
    this.#worker.postMessage({ module: this.#module });
  }

  #stop(reason) {
    this.#worker?.terminate();
    this.#worker = null;
    const requests = [...this.#pending.values()];
    this.#pending.clear();
    for (const { reject } of requests) reject(reason);
  }

  /** Evaluate the bytes of a message. Resolves to `{ response, milliseconds }`, the response also as bytes. */
  evaluateMessage(message) {
    if (!this.#worker) this.#start();
    const id = ++this.#lastId;
    return new Promise((resolve, reject) => {
      this.#pending.set(id, { resolve, reject });
      this.#worker.postMessage({ id, message });
    });
  }

  /**
   * The image of `acquisition`, a call of AcquisitionInfo, for `method`, a call of
   * IterativeReconstruction, GRAPPA or DirectReconstruction. Resolves to
   * `{ data, header, components, milliseconds }`; `data` is an NDArray.
   */
  async reconstruct(acquisition, method) {
    const { result, milliseconds } = await this.#evaluate(call('reconstruct', [acquisition, method]));
    return { ...result, milliseconds };
  }

  /**
   * The coil maps, an NDArray, from fully sampled `kspace` or k-space whose center is fully sampled;
   * `method` is a call of ESPIRiT.
   */
  async estimateSensitivities(kspace, method = call('ESPIRiT'), { is3D = false } = {}) {
    return (await this.#evaluate(call('estimate_sensitivities', [kspace], { method, is3D }))).result;
  }

  async #evaluate(expression) {
    const { response, milliseconds } = await this.evaluateMessage(writeMessage(expression));
    const result = readMessage(response);
    if (result.kind === 'error') throw new RistrettoError(result);
    return { result, milliseconds };
  }

  /** End the running reconstruction and those waiting; their promises reject with an AbortError. */
  cancel() {
    if (this.#pending.size === 0) return;
    this.#stop(new DOMException('The reconstruction was canceled.', 'AbortError'));
    this.#start();
  }

  close() {
    this.#stop(new DOMException('The session was closed.', 'AbortError'));
  }
}
