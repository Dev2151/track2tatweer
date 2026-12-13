![Cactus Compute - Sub-50mb Super Intelligence For Consumer Devices](assets/banner.svg)

Run text, speech and vision models locally with one Python package. Cactus provides tool calling, structured extraction, transcription, image understanding and model fine-tuning.

## Install

```sh
pip install -U cactus-compute
```

Python 3.9 or later. The package downloads and caches the engine and requested model weights on first use. Inference runs locally and does not require JAX.

## Agents

[Needle 3](https://cactuscompute.com/needle) calls tools, extracts structured data and embeds text.

```python
import cactus

@cactus.tool
def get_weather(city: str):
    "Get the current weather for a city."
    return {"city": city, "temp_c": 27, "sky": "clear"}

with cactus.Cactus(tools=[get_weather]) as agent:
    print(agent.run("What's the weather in Lagos?")["results"])
```

`run()` executes your functions and returns their results. Use `complete()` when you want to inspect the proposed calls before executing them.

## Statement JSON (this fork)

This fork adds one job for our app: the words that were spoken go in, and a JSON
record comes out. No tool is called, and no fact is added to the words.

```python
import cactus

print(cactus.statement("i set up twelve table before the gate open"))
# {'said': 'i set up twelve table before the gate open',
#  'text': 'I set up twelve table before the gate open.',
#  'words': 8, 'fixes': [], 'changed': False, 'verified': True}
```

```sh
cactus statement "i set up twelve table before the gate open"
```

`said` is what was heard. `text` is the record. `fixes` lists every word that
changed. `verified` is true only when the record keeps every word: the check runs
in Python, so a record that adds or drops a word is refused after one repair turn.

Grammar: the base Needle 3 model copies the words and does not rewrite them. The
capital letter and the full stop come from a Python step that changes no word. A
tuned `.cact` can fix the grammar as well; pass `weights=...` and read `fixes` to
see each word it changed.

Pass `audio="clip.wav"` to transcribe first. The record then matches the
transcript.

## Voice

[Whistle](https://cactuscompute.com/blog/whistle) transcribes speech in seven languages, with word timestamps and speech embeddings.

```python
import cactus

print(cactus.transcribe("clip.wav")["text"])
```

Use a 16 kHz WAV file. Install `cactus-compute[mic]` for other sample rates or microphone capture.

## Vision

[Mirage](https://huggingface.co/Cactus-Compute/mirage) describes images and extracts structured data.

```python
import cactus

print(cactus.Mirage().describe("photo.png"))
```

## MLX language models on Mac

Run CQ checkpoints with the `cactus-mlx` command, included in this package.
Requires Apple silicon, macOS 26 or newer, and Python 3.12 or newer.

```sh
pip install -U 'cactus-compute[mlx]'
cactus-mlx generate \
  --model Cactus-Compute/nemotron-3.5-120b-cq \
  --prompt 'Write a Python function is_prime(n).' \
  --max-tokens 256
```

The selected model downloads and caches on first use. `--model` also accepts a
local model directory. Use `--image photo.jpg` with a vision-capable checkpoint.
Greedy generation uses verified MTP by default; `--no-mtp` disables it.

For a local OpenAI-compatible API:

```sh
cactus-mlx server --model Cactus-Compute/nemotron-3.5-120b-cq --port 8080
```

Python applications can use `from cactus.mlx import load, generate, stream_generate`.
The current adapter supports Nemotron-H CQ checkpoints. The existing `cactus`
command and Needle, Whistle and Mirage APIs continue to use their native engine.
The `[mlx]` extra also retains the existing MLX training backend.

If you installed the earlier standalone `cactus-mlx` wheel, uninstall it before
installing this release. Its Python imports move from `cactus_mlx` to `cactus.mlx`.

## Documentation

- [Python API and CLI](https://cactuscompute.com/blog/needle-python-docs)
- [Runtime binaries and supported platforms](https://huggingface.co/Cactus-Compute/cactus)
- [Fine-tune Needle](https://cactuscompute.com/blog/finetuning-needle) or [Whistle](https://cactuscompute.com/blog/finetuning-whistle) with `cactus-compute[train]`
- [Reference for coding assistants](llms.txt)

Migrating from `cactus-needle`? Use `import cactus` and the `cactus` command. Needle 2 remains on the [legacy branch](https://github.com/cactus-compute/cactus/tree/legacy) with `cactus-compute<4`. The earlier general inference SDK is now [cactus-engine](https://pypi.org/project/cactus-engine/).

Anonymous Python usage counts can be disabled with `CACTUS_TELEMETRY=0`.

## License

[Apache 2.0](LICENSE), including the prebuilt runtime binaries.
