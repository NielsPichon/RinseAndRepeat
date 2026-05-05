# AGENTS.md

## Project overview

Research project exploring layer repetition in vision-language models. The core idea: take any model loaded via `AutoModelForImageTextToText` and, at inference time, route the hidden states through a specific transformer layer multiple times before continuing the rest of the forward pass.

## Key file

`main.py` — contains `AutoRinseAndRepeatModel` and a demo inference loop using `google/gemma-4-E2B-it`.

## Architecture

`AutoRinseAndRepeatModel` is a transparent wrapper:
- `from_pretrained` delegates to `AutoModelForImageTextToText.from_pretrained`.
- `__call__` and `generate` accept two optional kwargs — `layer_index` (int) and `num_repeats` (int) — and are the only overridden entry points.
- All other attribute access (`device`, `config`, `eval()`, `parameters()`, etc.) passes through to the underlying model via `__getattr__`.
- Layer repetition is implemented by temporarily monkey-patching `target_layer.forward` inside a context manager, then restoring it. This keeps the model weights untouched and the patch is always cleaned up.

## Layer resolution

`_resolve_layer(layer_path)` walks `self.model` using a dot-and-bracket path string. Paths are relative to `self.model.model` (the inner `Gemma4Model`); a `model.` prefix is prepended automatically if absent, so `"language_model.layers[15]"` and `"model.language_model.layers[15]"` are equivalent. `re.findall` splits the path into attribute tokens and integer bracket indices applied via `getattr` and `__getitem__`. The result must be an `nn.Module` or a `TypeError` is raised.

For Gemma4: language-model decoder layers → `language_model.layers[N]`, vision encoder → `model.vision_tower.encoder.layers[N]`, audio → `model.audio_tower.layers[N]`.

## Conventions

- Do not modify model weights — this project is inference-only.
- The repeat patch captures both positional and keyword args from the actual internal call, so attention masks and position ids thread through correctly across repeats.
- Keep `layer_index` 0-based, matching Python list indexing.
