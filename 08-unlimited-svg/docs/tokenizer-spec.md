# M4 — own DeepSeek byte-level BPE tokenizer (UVT1)

Status: **implemented and verified** (13/13 `tests/toktest.py` against the HF oracle)

This document fixes the contract for the own tokenizer/detokenizer used by Part B.
The Python `tokenizers` package is only allowed as a **test oracle**; production
encoding, prompt assembly and detokenization must run in the freestanding NASM
binary `bin/tokenizer` and the offline Python packer `tools/make_tok.py` (stdlib only).

## Scope

* Pack `tokenizer.json` into a self-contained binary file `tokenizer.uvt` (`UVT1`).
* `bin/tokenizer TOK.uvt encode IN OUT` — raw UTF-8 bytes -> little-endian `u32` token ids.
* `bin/tokenizer TOK.uvt decode IN OUT [--skip-special]` — `u32` ids -> raw UTF-8 bytes.
* Replace HF `tokenizers` from `tools/make_prompt.py` and `tools/detok.py`.
* Prompt assembly `[bos] + [<image>] * n_slots + tok(" SVG:")` (all-token prompt mode)
  and vector prompts from Part A.
* SVG extraction `<svg ...></svg>` + XML well-formedness check (`tools/svg_extract.py`).

Verified facts from the real `tokenizer.json`:

* Base BPE vocab: 128,000 ids (0..127999), byte-level GPT-2 alphabet (256 byte tokens).
* 4,279 added tokens (`added_tokens`), ids 0..128826; 827 extra ids are 128000..128826.
  All added-token contents are matched atomically in input before BPE.
* `model.merges`: 124,292 ordered merge rules (pair -> merged token).
* Pretokenizer pipeline (in order, each a `Split` with `behavior: Isolated`):
  1. `\p{N}{1,3}` — digit runs split into chunks of up to 3
  2. `[一-龥\u3040-ゟ゠-ヿ]+` — CJK/Hiragana/Katakana runs isolated
  3. `[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
* Special/prompt ids: bos `0`, eos `1`, pad `2`, `<image>` `128815`;
  `" SVG:"` encodes to `[125430, 28]` (`add_special_tokens=False`).

## `UVT1` file layout (all little-endian)

Fixed 80-byte header, then sections at byte offsets stored in the header:

| off | type | meaning |
|----:|------|---------|
| 0 | `char[4]` | magic `"UVT1"` |
| 4 | `u32` | version = 1 |
| 8 | `u32` | `n_tokens` (ids 0..n_tokens-1; = 128827 here) |
| 12 | `u32` | `n_added` (4279) |
| 16 | `u32` | `n_merges` (124292) |
| 20 | `u32` | `n_buckets` (power of two, >= 2*n_merges) |
| 24 | `u32` | `hash_shift` (`64 - log2(n_buckets)`) |
| 28 | `u32` | `off_tok_off` — `ton_off`: `u32[n_tokens+1]` offsets into `tok_blob` |
| 32 | `u32` | `off_tok_blob` — concatenated **raw byte** token strings |
| 36 | `u32` | `off_added` — `added[n_added]`, each `{u32 id, u32 off, u32 len, u32 special}` |
| 40 | `u32` | `off_added_idx` — `u32[257]` Bucket index by first byte; entries sorted `(first_byte, len desc)` |
| 44 | `u32` | `off_merges` — `merges[n_merges]`, each `{u32 a, u32 b, u32 merged}`, rank = index |
| 48 | `u32` | `off_hash` — `n_buckets` entries `{u64 key, u32 rank, u32 merged}` |
| 52 | `u32` | `off_tflags` — `u8[n_tokens]`, bit0 = special |
| 56 | `u32` | `off_byte_ids` — `u32[256]`, raw byte -> single-byte token id |
| 60 | `u32` | `off_cls` — `u8[0x110000]` Unicode class table |
| 64 | `u32` | `off_added_blob` — concatenated raw bytes for `added[].off` |
| 68 | `u32` | `total_size` |
| 72 | `u32[2]` | reserved, zero |

`tok_blob` contains raw bytes for every base-vocab token (decoded from GPT-2
byte-level Unicode) and every extra added-token id. `tflags` marks added tokens
with `special=true`; detokenization concatenates `tok_blob` bytes directly.

`cls` bits (per Unicode code point): `1=L, 2=M, 4=P, 8=S, 16=N, 32=space(\s)`;
CR and LF are tested literally. The packer generates this table from Python's
`unicodedata` (and the explicit Unicode `White_Space` list for `\s`) so all
regex classes are available in O(1) in NASM.

### Merge hash table

Key = `(u64(a) << 32) | b`; empty bucket has `rank = 0xFFFFFFFF`.
Bucket index = high 64 bits of `key * 0x9E3779B97F4A7C15`, shifted by
`hash_shift`; linear probing with `& (n_buckets-1)`.
The packer and NASM use the same formula.

## Encoding algorithm (`bin/tokenizer ... encode`)

1. **Added tokens**: scan the input left-to-right. At each byte position, find the
   longest added-token content matching there (first-byte bucket sorted by length
   descending). If one matches, emit its id and advance by its length. Otherwise
   accumulate normal text until the next added-token match and process it with
   steps 2–4.
2. **Pretokenization**: apply the three `Split(Isolated)` patterns in order. P1/P2
   isolate digit chunks (up to 3 digits) and CJK runs; P3 matches the six
   alternatives in their listed order (ASCII punctuation+letters; optional
   non-L/P/S char + L/M run; optional space + P/S run + CR/LF run; whitespace*
   CR/LF run; whitespace+ with `(?!\S)` backtracking; whitespace+). Every match
   and every non-match gap becomes one BPE piece.
3. **BPE**: map each piece byte to its single-byte token id, then repeatedly
   replace the adjacent pair with the lowest merge rank (leftmost on ties) using
   the `(a,b) -> merged` hash table. Emit the remaining symbol ids.

## Detokenizing

For each little-endian `u32` id: reject out-of-range ids with an error; if
`--skip-special` and the id's `special` flag is set, skip it; otherwise append
that id's raw bytes. The concatenated byte stream is then transcoded to valid
UTF-8 with U+FFFD replacement (lossy, matching `tokenizers` ByteLevel decode),
so incomplete/malformed multi-byte sequences never produce invalid output.

## Test plan (`tests/toktest.py`, written before implementation)

Golden oracle: HF `tokenizers==0.23.3` `Tokenizer.from_file(tokenizer.json)`,
used only by tests.

1. **packer** — `tools/make_tok.py` produces byte-identical `UVT1` on repeated
   runs, and header counts match the source JSON (128827 tokens / 4279 added /
   124292 merges / 262144 buckets).
2. **golden encode** — exact id-list match on: `" SVG:"` -> `[125430, 28]`,
   ASCII words/punctuation, digit and CJK split cases, whitespace/CR/LF cases,
   Unicode spaces, emoji, NUL, special/added tokens (`<image>`, `</svg>`, `<svg`,
   `<path`, `<|User|>`, etc.), and XML/SVG snippets.
3. **fuzz encode** — deterministic RNG (seed 20261221) over mixed ASCII/Unicode/
   whitespace/special-token fragments; exact id match for every string.
4. **real SVG corpus** — encode `output/e2e-circles/output.svg` and `output.txt`
   and compare exact ids with HF.
5. **decode parity** — for every encoded sample and for the real
   `output/e2e-circles/tokens.bin`, `bin/tokenizer decode` bytes equal HF
   `Tokenizer.decode` (UTF-8), with and without `--skip-special` where applicable.
6. **prompt assembly** — `tools/make_prompt.py --tok tokenizer.uvt --image-slots 1057
   --suffix " SVG:"` gives `n_pos=1060` and positions
   `[0, 128815 x1057, 125430, 28]`; vector-prompt layout stays unchanged.
7. **detok wrapper** — `tools/detok.py --tok tokenizer.uvt` equals HF decode on
   real generated tokens and no longer imports `tokenizers`.
8. **SVG extraction** — `tools/svg_extract.py` extracts and XML-validates the
   generated SVG from `output.txt`; result equals `output.svg`; malformed input
   fails with non-zero exit.
9. **binary hygiene** — `bin/tokenizer` is statically linked (no `PT_INTERP`) and
   uses no libc; `make_prompt.py`/`detok.py` contain no `tokenizers` import.

All checks must print `PASS`; `make test` runs this suite after the existing
kernel/decoder parity tests.
