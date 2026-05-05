from __future__ import annotations

import argparse
import re
import torch
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

from transformers import AutoModelForImageTextToText, AutoModelForSeq2SeqLM, AutoProcessor, AutoTokenizer
from transformers.modeling_utils import PreTrainedModel


class AutoRinseAndRepeatModel:
    """
    Wraps any AutoModelForImageTextToText model with optional transformer layer repetition.

    Delegates all attribute access to the underlying model so the wrapper is transparent —
    only __call__ and generate are overridden to inject the repeat logic.
    """

    model: PreTrainedModel

    def __init__(self, model: PreTrainedModel) -> None:
        # Use object.__setattr__ to avoid triggering __setattr__ override during init
        object.__setattr__(self, 'model', model)

    @classmethod
    def from_pretrained(cls, *args: Any, **kwargs: Any) -> AutoRinseAndRepeatModel:
        model: PreTrainedModel = AutoModelForImageTextToText.from_pretrained(*args, **kwargs)
        return cls(model)

    def _resolve_layer(self, layer_path: str) -> torch.nn.Module:
        """
        Resolve a path string to a specific module inside self.model.

        Supports dot-separated attribute names and bracket integer indices.
        If the path does not start with "model.", a "model." prefix is tried first
        (covers architectures like Gemma4 where the inner model is at .model);
        on AttributeError the path is used as-is (covers architectures like T5
        where sub-modules sit directly on the top-level object).

        Examples:
            "language_model.layers[15]"       -> self.model.model.language_model.layers[15]
            "encoder.block[23]"               -> self.model.encoder.block[23]
            "model.vision_tower.encoder.layers[3]" -> self.model.model.vision_tower...
        """
        def _walk(path: str) -> Any:
            obj: Any = self.model
            for token in re.findall(r'\[(\d+)\]|([^\[\].]+)', path):
                index_str, attr = token
                obj = obj[int(index_str)] if index_str else getattr(obj, attr)
            return obj

        if layer_path.startswith('model.'):
            obj = _walk(layer_path)
        else:
            try:
                obj = _walk('model.' + layer_path)
            except AttributeError:
                obj = _walk(layer_path)

        if not isinstance(obj, torch.nn.Module):
            raise TypeError(
                f"'{layer_path}' resolved to {type(obj).__name__}, expected nn.Module"
            )
        return obj

    @contextmanager
    def _layer_repeat_patch(
        self, layer_path: str, num_repeats: int
    ) -> Generator[None, None, None]:
        target: torch.nn.Module = self._resolve_layer(layer_path)
        original_forward = target.forward

        def repeated_forward(*args: Any, **kwargs: Any) -> Any:
            output: Any = original_forward(*args, **kwargs)
            for _ in range(num_repeats - 1):
                hidden: torch.Tensor = output[0] if isinstance(output, tuple) else output
                new_args: tuple[Any, ...] = (hidden,) + args[1:]
                output = original_forward(*new_args, **kwargs)
            return output

        target.forward = repeated_forward
        try:
            yield
        finally:
            target.forward = original_forward

    def __call__(
        self, *args: Any, layer_path: str | None = None, num_repeats: int = 1, **kwargs: Any
    ) -> Any:
        if layer_path is None or num_repeats <= 1:
            return self.model(*args, **kwargs)
        with self._layer_repeat_patch(layer_path, num_repeats):
            return self.model(*args, **kwargs)

    def generate(
        self, *args: Any, layer_path: str | None = None, num_repeats: int = 1, **kwargs: Any
    ) -> Any:
        if layer_path is None or num_repeats <= 1:
            return self.model.generate(*args, **kwargs)
        with self._layer_repeat_patch(layer_path, num_repeats):
            return self.model.generate(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        # Delegate everything not defined on the wrapper to the underlying model,
        # making the wrapper transparent for .device, .config, .eval(), etc.
        return getattr(object.__getattribute__(self, 'model'), name)

    def __setattr__(self, name: str, value: Any) -> None:
        # 'model' is the only attribute that belongs to the wrapper itself
        if name == 'model':
            object.__setattr__(self, name, value)
        else:
            setattr(object.__getattribute__(self, 'model'), name, value)

    def __repr__(self) -> str:
        return f"AutoRinseAndRepeatModel(\n  {repr(self.model)}\n)"


_LAYER_PATH_DEFAULTS: dict[str, str] = {
    "t5": "encoder.block[23]",
    "gemma4": "language_model.layers[17]",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run T5-XL or Gemma4 with optional transformer layer repetition."
    )
    parser.add_argument(
        "--model",
        choices=["t5", "gemma4"],
        default="t5",
        help="Which model backend to use (default: t5)",
    )
    parser.add_argument(
        "--layer-path",
        type=str,
        default=None,
        help=(
            "Dot-and-bracket path to the layer to repeat, relative to the top-level model. "
            "A 'model.' prefix is tried automatically for architectures where sub-modules "
            "live under .model (e.g. Gemma4). "
            "Defaults: t5 → encoder.block[23], gemma4 → language_model.layers[17]"
        ),
    )
    parser.add_argument(
        "--num-repeats",
        type=int,
        default=10,
        help="Number of times to run the selected layer (default: 10; <=1 disables repetition)",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=1000,
        help="Maximum number of tokens to generate (default: 1000)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args: argparse.Namespace = parse_args()

    layer_path: str = args.layer_path or _LAYER_PATH_DEFAULTS[args.model]

    if args.model == "t5":
        base_model: PreTrainedModel = AutoModelForSeq2SeqLM.from_pretrained(
            "google/flan-t5-xl",
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        param_count: float = sum(p.numel() for p in base_model.parameters()) / 1e9
        print(f"parameter count: {param_count:.1f}B params")

        model = AutoRinseAndRepeatModel(base_model)
        tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-xl")

        input_text = "summarize: The tower is 324 metres (1,063 ft) tall, about the same height as an 81-storey building. Its base is square, measuring 125 metres (410 ft) on each side. During its construction, the Eiffel Tower surpassed the Washington Monument to become the tallest man-made structure in the world, a title it held for 41 years until the Chrysler Building in New York City was finished in 1930."
        inputs = tokenizer(input_text, return_tensors="pt").to(model.device)

        output = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            layer_path=layer_path,
            num_repeats=args.num_repeats,
        )
        print(tokenizer.decode(output[0], skip_special_tokens=True))

    else:  # gemma4
        base_model = AutoModelForImageTextToText.from_pretrained(
            "google/gemma-4-E2B-it",
            torch_dtype=torch.bfloat16,
            device_map="auto",
            attn_implementation="sdpa",
        )
        param_count = sum(p.numel() for p in base_model.parameters()) / 1e9
        print(f"parameter count: {param_count:.1f}B params")

        model = AutoRinseAndRepeatModel(base_model)
        processor = AutoProcessor.from_pretrained(
            "google/gemma-4-E2B-it",
            padding_side="left",
        )

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "url": "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/pipeline-cat-chonk.jpeg",
                    },
                    {"type": "text", "text": "What is shown in this image?"},
                ],
            },
        ]
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
        ).to(model.device)
        input_len: int = inputs["input_ids"].shape[-1]

        output = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            cache_implementation="static",
            layer_path=layer_path,
            num_repeats=args.num_repeats,
        )
        print(processor.decode(output[0][input_len:], skip_special_tokens=True))
