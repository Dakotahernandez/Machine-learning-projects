"""Model loading and chunking shared by the Gemma scripts."""

from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def pick_dtype() -> torch.dtype:
    """bfloat16 where the GPU has it (Gemma 2 was trained in it), full precision on CPU."""
    if torch.cuda.is_available():
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if torch.backends.mps.is_available():
        return torch.float16
    return torch.float32


def model_kwargs(quant: str | None, device: str = "auto", dtype: torch.dtype | None = None) -> dict:
    """Arguments for from_pretrained. quant is None, "none", "fp16", "int8" or "int4"."""
    dtype = dtype or pick_dtype()
    kwargs: dict = {"device_map": device}
    if quant == "int8":
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    elif quant == "int4":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_quant_type="nf4",
        )
    else:
        kwargs["dtype"] = dtype
    return kwargs


def load_tokenizer(model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_model(model_name: str, quant: str | None, device: str = "auto"):
    print(f"Loading {model_name} ...")
    tokenizer = load_tokenizer(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs(quant, device))
    return model, tokenizer


def split_words(text: str, max_words: int, overlap: int = 0) -> list[str]:
    """Cut text into pieces of at most max_words words, each repeating the last `overlap` words of the one before."""
    if not 0 <= overlap < max_words:
        raise ValueError("overlap must be at least 0 and below max_words")
    words = text.split()
    pieces = []
    for start in range(0, len(words), max_words - overlap):
        pieces.append(" ".join(words[start : start + max_words]))
        if start + max_words >= len(words):
            break
    return pieces
