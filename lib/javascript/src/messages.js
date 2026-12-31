// The binary message format, described in server/PROTOCOL.md of the Ristretto repository.

const MAGIC = [0x52, 0x49, 0x53, 0x54, 0x52, 0, 0, 1]; // "RISTR", 0, 0, version 1
const PREAMBLE_SIZE = 16;

const TYPES = [
  ['float32', Float32Array],
  ['float64', Float64Array],
  ['int32', Int32Array],
  ['bool', Uint8Array],
];
const COMPLEX_TYPES = [
  ['complex64', Float32Array],
  ['complex128', Float64Array],
];

const align = (n) => Math.ceil(n / 16) * 16;

/**
 * An array for a message. `data` is a typed array in column-major order: the first index changes
 * fastest. Complex data have real and imaginary parts one after the other. `dims` names the dimensions.
 */
export class NDArray {
  constructor(data, shape, dims = null, complex = false) {
    const elements = shape.reduce((a, b) => a * b, 1) * (complex ? 2 : 1);
    if (data.length !== elements)
      throw new RangeError(`${data.length} numbers do not fill an array of size ${shape.join('x')}`);
    if (dims && dims.length !== shape.length)
      throw new RangeError(`${dims.length} names for ${shape.length} dimensions`);
    Object.assign(this, { data, shape, dims, complex });
  }
}
export const real = (data, shape, dims) => new NDArray(data, shape, dims, false);
export const complex = (data, shape, dims) => new NDArray(data, shape, dims, true);
/** A sampling mask: one truth value per k-space line. */
export const mask = (values) => new NDArray(Uint8Array.from(values, Boolean), [values.length]);

/** What JSON has no value for: `call`, `symbol`, `tuple`, `name` and `colon` make these. */
class Expression {
  constructor(kind, entries) {
    this.kind = kind;
    this.entries = entries;
  }
}
/** The call of a function or constructor of Ristretto, e.g. `call('TotalVariation', [1])`. */
export const call = (name, args = [], kwargs = {}) => new Expression('call', { name, args, kwargs });
export const symbol = (name) => new Expression('symbol', { name });
export const tuple = (...items) => new Expression('tuple', { items });
/** The value of an exported name, e.g. `name('WT.db4')`. */
export const name = (text) => new Expression('name', { name: text });
export const colon = new Expression('colon', {});

function encode(value, arrays) {
  if (value === null || typeof value === 'boolean' || typeof value === 'string') return value;
  if (typeof value === 'number') {
    if (Number.isFinite(value)) return value;
    return { kind: 'float', value: Number.isNaN(value) ? 'NaN' : value > 0 ? 'Inf' : '-Inf' };
  }
  if (Array.isArray(value)) return value.map((item) => encode(item, arrays));
  if (value instanceof NDArray) return { kind: 'array', index: arrays.push(value) - 1 };
  if (value instanceof Expression) {
    const { args, kwargs, items, ...node } = value.entries;
    node.kind = value.kind;
    if (args) node.args = encode(args, arrays);
    if (items) node.items = encode(items, arrays);
    if (kwargs) node.kwargs = Object.fromEntries(Object.entries(kwargs).map(([key, v]) => [key, encode(v, arrays)]));
    return node;
  }
  throw new TypeError(`${value?.constructor?.name ?? typeof value} cannot be sent; make arrays with real() or complex()`);
}

/** The message with `value`, as a Uint8Array. */
export function writeMessage(value) {
  const arrays = [];
  const content = encode(value, arrays);
  let offset = 0;
  const specs = arrays.map(({ data, shape, dims, complex: isComplex }) => {
    const type = (isComplex ? COMPLEX_TYPES : TYPES).find(([, constructor]) => data instanceof constructor);
    if (!type) throw new TypeError(`${data.constructor.name} cannot be sent`);
    const spec = { dtype: type[0], shape, offset };
    if (dims) spec.names = dims;
    offset += align(data.byteLength);
    return spec;
  });
  const json = new TextEncoder().encode(JSON.stringify({ content, arrays: specs }));
  const start = align(PREAMBLE_SIZE + json.length);
  const message = new Uint8Array(start + offset);
  message.set(MAGIC);
  new DataView(message.buffer).setBigUint64(MAGIC.length, BigInt(json.length), true);
  message.set(json, PREAMBLE_SIZE);
  arrays.forEach(({ data }, i) => {
    message.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength), start + specs[i].offset);
  });
  return message;
}

/** The content of a message, with an NDArray in place of each reference to an array. */
export function readMessage(message) {
  if (MAGIC.some((byte, i) => message[i] !== byte)) throw new Error('not a Ristretto message of version 1');
  const size = Number(new DataView(message.buffer, message.byteOffset).getBigUint64(MAGIC.length, true));
  const json = new TextDecoder().decode(message.subarray(PREAMBLE_SIZE, PREAMBLE_SIZE + size));
  const { content, arrays } = JSON.parse(json);
  const start = align(PREAMBLE_SIZE + size);
  const read = ({ dtype, shape, offset, names = null }) => {
    const isComplex = dtype.startsWith('complex');
    const type = [...TYPES, ...COMPLEX_TYPES].find(([typeName]) => typeName === dtype);
    if (!type) throw new TypeError(`arrays of type ${dtype} cannot be read`);
    const length = shape.reduce((a, b) => a * b, 1) * (isComplex ? 2 : 1);
    const bytes = message.slice(start + offset, start + offset + length * type[1].BYTES_PER_ELEMENT);
    return new NDArray(new type[1](bytes.buffer), shape, names, isComplex);
  };
  const decode = (value) => {
    if (value === null || typeof value !== 'object') return value;
    if (Array.isArray(value)) return value.map(decode);
    if (value.kind === 'array') return read(arrays[value.index]);
    return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, decode(item)]));
  };
  return decode(content);
}
