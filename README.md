# RinseAndRepeat

Run a specific transformer layer multiple times during a single forward pass — a research tool for studying the effect of layer repetition in LLMs and VLMs.

Supports **T5** (`google/flan-t5-xl`) and **Gemma 4** (`google/gemma-4-E2B-it`) out of the box.

## Quick start

### Python API

```python
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor
from main import AutoRinseAndRepeatModel

# Gemma 4 (vision-language)
base_model = AutoModelForImageTextToText.from_pretrained(
    "google/gemma-4-E2B-it",
    torch_dtype=torch.bfloat16,
    device_map="auto",
    attn_implementation="sdpa",
)
model = AutoRinseAndRepeatModel(base_model)
processor = AutoProcessor.from_pretrained("google/gemma-4-E2B-it", padding_side="left")

# Repeat decoder layer 17 ten times
output = model.generate(**inputs, max_new_tokens=200,
                        layer_path="language_model.layers[17]", num_repeats=10)

# Standard forward pass (no repetition)
output = model.generate(**inputs, max_new_tokens=200)
```

`layer_path` is a dot-and-bracket path relative to the top-level model
(e.g. `"language_model.layers[17]"`, `"model.vision_tower.encoder.layers[3]"`).
`num_repeats=1` or omitting both kwargs runs the unmodified forward pass.

### Run from the command line

```bash
# Default: T5, repeat encoder.block[23] ten times
python main.py

# Gemma 4 with default layer (language_model.layers[17])
python main.py --model gemma4

# Any layer in the model tree, by path
python main.py --model gemma4 --layer-path "language_model.layers[20]" --num-repeats 5

# Vision encoder layer (model. prefix is also accepted)
python main.py --model gemma4 --layer-path "model.vision_tower.encoder.layers[8]" --num-repeats 3

# T5 with a custom layer
python main.py --model t5 --layer-path "encoder.block[10]" --num-repeats 5

# Disable repetition (standard forward pass)
python main.py --num-repeats 1
```

#### CLI arguments

| Argument | Default | Description |
|---|---|---|
| `--model` | `t5` | Model backend: `t5` or `gemma4` |
| `--layer-path` | model-dependent† | Dot-and-bracket path to the layer to repeat |
| `--num-repeats` | `10` | Times to run the selected layer (≤1 disables repetition) |
| `--max-new-tokens` | `1000` | Maximum tokens to generate |

† Default layer paths: `t5` → `encoder.block[23]`, `gemma4` → `language_model.layers[17]`

## How it works

The wrapper temporarily monkey-patches the target layer's `forward` method to loop
`num_repeats` times over that layer's computation. On each repeat the hidden states
from the previous pass are fed back in; all other inputs (attention mask, position ids,
KV cache) thread through unchanged. The original forward is always restored after the
call, keeping model weights untouched.

### Layer resolution

`_resolve_layer(layer_path)` walks the underlying model using a dot-and-bracket path
string. If the path does not start with `model.`, a `model.` prefix is tried first
(covering architectures like Gemma 4 where sub-modules live under `.model`); on
`AttributeError` the path is used as-is (covering architectures like T5 where
sub-modules sit directly on the top-level object). The resolved object must be an
`nn.Module` or a `TypeError` is raised.

### Transparency

`AutoRinseAndRepeatModel` is a thin, transparent wrapper — `model.device`,
`model.config`, `model.eval()`, `model.parameters()`, etc. all delegate directly to
the underlying model via `__getattr__`. Only `__call__` and `generate` are overridden
to inject the repeat logic.

## License

MIT License — Copyright (c) 2026 Niels Pichon. See [LICENSE](LICENSE).
