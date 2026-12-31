# Protocol of the Ristretto server, version 1

The server evaluates calls of Ristretto's exported functions, sent over HTTP. The Python and MATLAB
clients in `lib/` use it. The server for MRD streams, `mrd.jl`, is separate and follows the ISMRMRD
streaming protocol.

## Requests

| Request | Purpose |
|---|---|
| `GET /health` | Answers 200 when the server is up. The only request without a token. |
| `GET /v1/info` | JSON object with `version`, `threads`, `gpu` (name of the device reconstructions run on, or null) and `names` (the names that can be called). |
| `POST /v1/evaluate` | Evaluates the message in the body and answers with a message. |
| `DELETE /v1/objects/<handle>` | Releases an object kept on the server. |

Every other request needs the header `Authorization: Bearer <token>`. Evaluations run one after
another. An error has a status of 400 or above and the JSON body
`{"error": "<Julia exception type>", "message": "<text>"}`.

## Messages

| Bytes | Content |
|---|---|
| 8 | `RISTR`, 0, 0, 1 (the last one is the version) |
| 8 | length of the JSON text, unsigned 64-bit little-endian |
| | JSON text: `{"content": <value>, "arrays": [<array>, ...]}` |
| | padding to the next multiple of 16 bytes from the start of the message |
| | data of the arrays |

An array is described by `{"dtype", "shape", "offset", "names"}`. `dtype` is `bool` (one byte per
element), `int32`, `int64`, `float32`, `float64`, `complex64` or `complex128`; `offset` counts bytes
from the start of the data and is a multiple of 16; `names` are the dimension names and may be
absent. Elements are little-endian and in column-major order: the first index changes fastest.

## Values

JSON null, Booleans, numbers, strings and lists are Julia's `nothing`, `Bool`, numbers, `String` and
`Vector`. Everything else is an object with an entry `kind`:

| `kind` | Other entries | Julia value |
|---|---|---|
| `array` | `index`, from 0 | the array at this place of `arrays` |
| `symbol` | `name` | `Symbol` |
| `colon` | | `:` |
| `range` | `start`, `step`, `stop` | range |
| `float` | `value`: `"NaN"`, `"Inf"` or `"-Inf"` | a number JSON lacks |
| `complex` | `re`, `im` | complex number |
| `tuple` | `items`, a list | `Tuple` |
| `namedtuple` | `items`, an object | `NamedTuple` |
| `name` | `name` | the value of an exported name |
| `call` | `name`, `args`, `kwargs` | result of the call |
| `object` | `handle` | an object kept on the server |
| `property` | `of`, `name` | a property of a value |

Names are the exports of Ristretto, `WT.<filter>`, `ProximalAlgorithms.<export>`, `header`,
`load_mrd`, `save_image` and `Xoshiro`. The keywords `x₀`, `λ` and `δ` can be written `x0`, `lambda`
and `delta`. Dimension numbers and indices count from 1.

A result that is a reconstructed image has the kind `image` with the entries `data` (an `array`),
`header` (a `namedtuple`) and `components` (a `namedtuple` of arrays, or null). A result without a
form in this table stays on the server and is answered as an `object`, with `type`, `text` and
`properties` next to its `handle`.

## Without a server

The command-line application answers the same messages: `ristretto evaluate REQUEST RESPONSE` reads one
from a file and writes the other. It knows the call
`reconstruct(AcquisitionInfo(...), IterativeReconstruction(...))` with a part of the regularizers.
`app/wasm/ristretto.jl` offers the same as a WebAssembly module. Since there is no HTTP status, an error is a
message with the content `{"kind": "error", "error": "<type>", "message": "<text>"}`. The type
`UnsupportedError` marks what only the server can do.

## Settings

| Environment variable | Meaning |
|---|---|
| `RISTRETTO_TOKEN` | the token, at least 16 characters; required |
| `RISTRETTO_HOST`, `RISTRETTO_PORT` | address to listen on, by default 127.0.0.1 and a free port |
| `RISTRETTO_DATA_DIR` | directory whose files `load_mrd` and `save_image` reach; without it, none |
| `RISTRETTO_EXIT_WITH_STDIN` | `1` ends the server when its standard input is closed |

The connection is not encrypted. To reach a server on another computer, forward its port through
SSH, or put it behind a proxy with TLS.
