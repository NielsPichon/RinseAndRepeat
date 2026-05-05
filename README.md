# RinseAndRepeat

Run a specific transformer layer multiple times during a single forward pass — a research tool for studying the effect of layer repetition in vision-language models.

## Quick start

```python
from main import AutoRinseAndRepeatModel
from transformers import AutoProcessor
import torch

model = AutoRinseAndRepeatModel.from_pretrained(
    "google/gemma-4-E2B-it",
    dtype=torch.bfloat16,
    device_map="auto",
    attn_implementation="sdpa",
)
processor = AutoProcessor.from_pretrained("google/gemma-4-E2B-it", padding_side="left")
```

### Run from the command line

```bash
# Default: repeat language_model.layers[15] ten times
python main.py

# Any layer in the model tree, by path
python main.py --layer-path "language_model.layers[20]" --num-repeats 5 --max-new-tokens 100

# Vision encoder layer (model. prefix is also accepted)
python main.py --layer-path "model.vision_tower.encoder.layers[8]" --num-repeats 3

# Disable repetition (standard forward pass)
python main.py --num-repeats 1
```

### Python API

```python
# Repeat language-model layer 15 ten times
output = model.generate(**inputs, max_new_tokens=50,
                        layer_path="language_model.layers[15]", num_repeats=10)

# Standard forward pass
output = model.generate(**inputs, max_new_tokens=50)
```

`layer_path` is a dot-and-bracket path relative to the top-level model (e.g. `"language_model.layers[15]"`, `"model.vision_tower.encoder.layers[3]"`). `num_repeats=1` or omitting both kwargs runs the unmodified forward pass.

## How it works

The wrapper temporarily patches the target layer's `forward` method to loop `num_repeats` times over that layer's computation. Hidden states are passed through the repeated layer; all other inputs (attention mask, position ids, KV cache) thread through unchanged. The original forward is always restored after the call.

The wrapper is fully transparent — `model.device`, `model.config`, `model.eval()`, etc. all delegate directly to the underlying `AutoModelForImageTextToText` instance.
