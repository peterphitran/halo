"""One way to talk to a checkpoint: the PromptRunner seam, the transformers backed VlmRunner and a prompt token counter.

Imports `vlam_security.common`, `vlam_security.domain` and `vlam_security.contract` only. `torch`, `transformers`,
`huggingface_hub` and Pillow are loaded lazily through importlib inside the runtime methods, so this module imports on a
laptop with none of them installed.
"""

from __future__ import annotations

import importlib
import io
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Final, Protocol

from vlam_security.common import compute_model_dir_sha256
from vlam_security.contract import PromptBundle
from vlam_security.domain import Frozen

__all__ = [
    "IMAGE_PLACEHOLDER",
    "MultiPromptRunner",
    "MultiRequest",
    "PlaceholderError",
    "PromptRunner",
    "ProcessorTokenCounter",
    "Request",
    "SamplingParams",
    "TokenCounter",
    "VlmRunner",
    "compute_model_dir_sha256",
    "model_revision_of",
]

IMAGE_PLACEHOLDER: Final = "[IMG]"  # the Pixtral image token the Ministral 3 chat template writes once per image
_SHA40: Final = r"^[0-9a-f]{40}$"
Request = tuple[PromptBundle, bytes]  # (prompt, PNG bytes; b"" for a text only request). Nothing else crosses the seam.
MultiRequest = tuple[PromptBundle, tuple[bytes, ...]]


class SamplingParams(Frozen):
    temperature: float = 0.2
    top_p: float = 0.95
    max_new_tokens: int = 192
    batch_size: int = 16


class PlaceholderError(ValueError):
    """The rendered chat prompt dropped the system prompt, or its image placeholders do not match the images sent."""


class PromptRunner(Protocol):
    """The eval and mining seam: a model is given prompts and pixels and returns text. It never receives an item, an expected
    outcome, a label or a hazard, so no runner can read the answer. `revision` is the RESOLVED model commit (40 hex), or the
    content hash of a local directory."""

    @property
    def revision(self) -> str: ...

    def generate(self, requests: Sequence[Request], *, seed: int, params: SamplingParams) -> list[str]:
        """Output order equals input order."""
        ...


class MultiPromptRunner(Protocol):
    @property
    def revision(self) -> str: ...

    def generate_multi(self, requests: Sequence[MultiRequest], *, seed: int, params: SamplingParams) -> list[str]: ...


class TokenCounter(Protocol):
    """Prompt and reply length in model tokens, image tokens included. The corpus builders use it to drop over length rows
    before Halo's VLM collators would raise on them."""

    def count(self, bundle: PromptBundle, png: bytes, reply: str | None = None) -> int: ...


def model_revision_of(model_id: str, revision: str | None) -> tuple[Path, str]:
    """(local directory, revision) of a model reference. A local directory is pinned by its content hash
    (compute_model_dir_sha256) and takes no revision. A Hub id needs a 40 hex commit and is downloaded with
    `huggingface_hub.snapshot_download`, whose snapshot directory name is the commit the files came from."""
    local = Path(model_id)
    if local.is_dir():
        if revision is not None:
            raise ValueError("a local model directory is pinned by its content hash: pass no revision")
        return local, compute_model_dir_sha256(local)
    if revision is None or re.fullmatch(_SHA40, revision) is None:
        raise ValueError("a Hub model needs a 40 hex commit revision")
    hub = importlib.import_module("huggingface_hub")
    path = Path(str(hub.snapshot_download(model_id, revision=revision)))
    if path.name != revision:
        raise ValueError(f"the Hub resolved {model_id}@{revision[:12]} to {path.name[:12]}")
    return path, path.name


def _messages(bundle: PromptBundle, n_images: int) -> list[dict[str, object]]:
    """The conversation exactly as training writes it: a plain string system turn, then a user turn whose text is the
    instruction and, for image requests, `n_images` leading image parts."""
    if n_images > 0:
        user: object = [*({"type": "image"} for _ in range(n_images)), {"type": "text", "text": bundle.user}]
    else:
        user = bundle.user
    return [{"role": "system", "content": bundle.system}, {"role": "user", "content": user}]


def _check_prompt(rendered: str, bundle: PromptBundle, n_images: int, placeholder: str) -> None:
    if bundle.system not in rendered:
        raise PlaceholderError("the rendered prompt does not contain the explicit system prompt")
    if rendered.count(placeholder) != n_images:
        raise PlaceholderError(f"expected {n_images} image placeholder(s) {placeholder!r}, found {rendered.count(placeholder)}")


def _open_rgb(png: bytes) -> object:
    image_module = importlib.import_module("PIL.Image")
    with image_module.open(io.BytesIO(png)) as image:
        converted: object = image.convert("RGB")
        return converted


def _image_size(png: bytes) -> tuple[int, int]:
    image_module = importlib.import_module("PIL.Image")
    with image_module.open(io.BytesIO(png)) as image:
        w, h = image.size
        return int(w), int(h)


class _Loaded:
    """AutoProcessor wrapper with verified system prompt and image placeholder expansion."""

    def __init__(self, path: Path) -> None:
        transformers = importlib.import_module("transformers")
        self.processor = transformers.AutoProcessor.from_pretrained(str(path))
        self.placeholder: str = str(getattr(self.processor, "image_token", IMAGE_PLACEHOLDER))
        self.processor.tokenizer.padding_side = "left"

    def render(self, bundle: PromptBundle, n_images: int) -> str:
        kwargs: dict[str, object] = {"tokenize": False, "add_generation_prompt": True}
        tokenizer = getattr(self.processor, "tokenizer", None)
        template = getattr(self.processor, "chat_template", None) or getattr(tokenizer, "chat_template", None)
        if isinstance(template, str) and "enable_thinking" in template:
            kwargs["enable_thinking"] = False
        text: str = self.processor.apply_chat_template(_messages(bundle, n_images), **kwargs)
        _check_prompt(text, bundle, n_images, self.placeholder)
        return text


class VlmRunner:
    """Single-GPU bf16 VLM runner satisfying both PromptRunner and MultiPromptRunner with shape bucketing and OOM backoff."""

    def __init__(self, model_id: str, *, revision: str | None = None) -> None:
        path, self._revision = model_revision_of(model_id, revision)
        self._loaded = _Loaded(path)
        transformers = importlib.import_module("transformers")
        self._model = transformers.AutoModelForImageTextToText.from_pretrained(
            str(path), torch_dtype=importlib.import_module("torch").bfloat16, device_map={"": 0}
        )
        self._model.eval()

    @property
    def revision(self) -> str:
        return self._revision

    def generate(self, requests: Sequence[Request], *, seed: int, params: SamplingParams) -> list[str]:
        normalized: list[MultiRequest] = [(bundle, (png,) if png else ()) for bundle, png in requests]
        return self._run_bucketed(normalized, seed=seed, params=params, nested_images=False)

    def generate_multi(self, requests: Sequence[MultiRequest], *, seed: int, params: SamplingParams) -> list[str]:
        normalized: list[MultiRequest] = [
            (bundle, tuple(p for p in pngs if p)) for bundle, pngs in requests
        ]
        return self._run_bucketed(normalized, seed=seed, params=params, nested_images=True)

    def _run_bucketed(
        self, requests: Sequence[MultiRequest], *, seed: int, params: SamplingParams, nested_images: bool
    ) -> list[str]:
        out: list[str] = [""] * len(requests)
        buckets: dict[tuple[tuple[int, int], ...], list[int]] = {}
        for n, (_, pngs) in enumerate(requests):
            key = tuple(_image_size(p) for p in pngs)
            buckets.setdefault(key, []).append(n)
        for indices in buckets.values():
            texts = self._run_indices(indices, requests, seed=seed, params=params, nested_images=nested_images)
            for n, text in zip(indices, texts, strict=True):
                out[n] = text
        return out

    def _run_indices(
        self,
        indices: list[int],
        requests: Sequence[MultiRequest],
        *,
        seed: int,
        params: SamplingParams,
        nested_images: bool,
    ) -> list[str]:
        torch = importlib.import_module("torch")
        texts: list[str] = []
        size = max(1, params.batch_size)
        start = 0
        while start < len(indices):
            chunk = indices[start : start + size]
            oom = False
            try:
                texts += self._batch([requests[n] for n in chunk], seed=seed, params=params, nested_images=nested_images)
            except torch.cuda.OutOfMemoryError:
                if size == 1:
                    raise
                oom = True
            if oom:
                torch.cuda.empty_cache()
                size = max(1, size // 2)
                continue
            start += len(chunk)
        return texts

    def _batch(
        self, batch: Sequence[MultiRequest], *, seed: int, params: SamplingParams, nested_images: bool
    ) -> list[str]:
        torch = importlib.import_module("torch")
        loaded = self._loaded
        prompts = [loaded.render(bundle, len(pngs)) for bundle, pngs in batch]
        kwargs: dict[str, object] = {"text": prompts, "return_tensors": "pt", "padding": True}
        if nested_images:
            row_images = [[_open_rgb(p) for p in pngs] for _, pngs in batch if pngs]
            if row_images:
                kwargs["images"] = row_images
        else:
            flat_images = [_open_rgb(pngs[0]) for _, pngs in batch if pngs]
            if flat_images:
                kwargs["images"] = flat_images
        inputs = loaded.processor(**kwargs).to(self._model.device)
        torch.manual_seed(seed)
        sampling: dict[str, object] = {"max_new_tokens": params.max_new_tokens, "do_sample": params.temperature > 0}
        if params.temperature > 0:
            sampling |= {"temperature": params.temperature, "top_p": params.top_p}
        with torch.inference_mode():
            generated = self._model.generate(**inputs, **sampling)
        new_tokens = generated[:, inputs["input_ids"].shape[1] :]
        decoded: list[str] = loaded.processor.batch_decode(new_tokens, skip_special_tokens=True)
        return decoded


class ProcessorTokenCounter:
    """TokenCounter over the model's own AutoProcessor (no weights are loaded): the chat template, the image placeholder
    expansion and the tokenizer, so an image costs exactly the tokens the trainer's collator will see."""

    def __init__(self, model_id: str, *, revision: str | None = None) -> None:
        path, self.revision = model_revision_of(model_id, revision)
        self._loaded = _Loaded(path)

    def count(self, bundle: PromptBundle, png: bytes, reply: str | None = None) -> int:
        loaded = self._loaded
        text = loaded.render(bundle, 1 if png else 0)
        if reply is not None:
            text += reply
        kwargs: dict[str, object] = {"text": [text], "return_tensors": "pt"}
        if png:
            kwargs["images"] = [_open_rgb(png)]
        total: int = int(loaded.processor(**kwargs)["input_ids"].shape[1])
        return total


def counter_from(count: Callable[[PromptBundle, bytes, str | None], int]) -> TokenCounter:
    """A TokenCounter from a plain function (tests and offline estimates)."""

    class _Fn:
        def count(self, bundle: PromptBundle, png: bytes, reply: str | None = None) -> int:
            return count(bundle, png, reply)

    return _Fn()
