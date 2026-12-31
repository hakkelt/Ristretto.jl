// Runs the WebAssembly module, one request at a time, in a thread of its own.
import { instantiate } from '../dist/whisk.mjs';

let julia;

self.onmessage = async ({ data: { module, id, message } }) => {
  try {
    if (module) {
      julia = instantiate(module, { remember: false });
      return;
    }
    const { exports, memory } = await julia;
    const start = performance.now();
    const address = Number(exports.ristretto_request(BigInt(message.length)));
    new Uint8Array(memory.buffer, address, message.length).set(message);
    // The memory can grow in a call, which detaches the buffer read before.
    const length = Number(exports.ristretto_evaluate());
    const response = new Uint8Array(memory.buffer, Number(exports.ristretto_response()), length).slice();
    self.postMessage({ id, response, milliseconds: performance.now() - start }, [response.buffer]);
  } catch (error) {
    self.postMessage({ id, failure: String(error) });
  }
};
