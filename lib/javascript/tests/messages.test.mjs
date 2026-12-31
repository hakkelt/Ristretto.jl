import assert from 'node:assert/strict';
import { test } from 'node:test';
import { call, colon, complex, mask, name, readMessage, real, symbol, tuple, writeMessage } from '../src/messages.js';

test('expressions are written as the protocol describes', () => {
  const message = writeMessage(call('F', [1, null, true, 'text', [1, 2], -Infinity], { a: symbol('time'), b: tuple(colon, 3), c: name('WT.db2') }));
  assert.deepEqual([...message.subarray(0, 8)], [82, 73, 83, 84, 82, 0, 0, 1]);
  assert.deepEqual(readMessage(message), {
    kind: 'call',
    name: 'F',
    args: [1, null, true, 'text', [1, 2], { kind: 'float', value: '-Inf' }],
    kwargs: { a: { kind: 'symbol', name: 'time' }, b: { kind: 'tuple', items: [{ kind: 'colon' }, 3] }, c: { kind: 'name', name: 'WT.db2' } },
  });
});

test('arrays keep their type, size and names', () => {
  const arrays = [
    complex(new Float32Array([1, 2, 3, 4]), [2, 1], ['x', 'y']),
    real(new Float64Array([1, 2, 3]), [3]),
    real(new Int32Array(0), [0, 2]),
    mask([true, false, true]),
  ];
  assert.deepEqual(readMessage(writeMessage(arrays)), arrays);
});

test('what cannot be sent is refused', () => {
  assert.throws(() => complex(new Float32Array(3), [3]), /3 numbers do not fill an array of size 3/);
  assert.throws(() => real(new Float32Array(3), [3], ['x', 'y']), /2 names for 1 dimensions/);
  assert.throws(() => writeMessage(new Float32Array(3)), /Float32Array cannot be sent; make arrays with/);
  assert.throws(() => writeMessage(real(new Uint16Array(3), [3])), /Uint16Array cannot be sent/);
});
