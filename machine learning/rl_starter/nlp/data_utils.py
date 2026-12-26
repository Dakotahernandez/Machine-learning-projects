"""Small helpers shared by the NLP scripts."""

from __future__ import annotations

import random
import urllib.request
from pathlib import Path


def download(url: str, dest: Path) -> None:
    """Download to a temporary name first, so an interrupted download is never mistaken for a finished one."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".part")
    urllib.request.urlretrieve(url, partial)
    partial.replace(dest)


def synthetic_texts(topics: list[list[str]], n: int, seed: int) -> tuple[list[str], list[int]]:
    """Make n short labelled texts, each mixing filler with words from its label's topic list."""
    rng = random.Random(seed)
    filler = "the a it was and of this that very with for on".split()
    texts, labels = [], []
    for i in range(n):
        label = i % len(topics)
        words = rng.choices(filler, k=rng.randint(3, 12)) + rng.choices(topics[label], k=4)
        rng.shuffle(words)
        texts.append(" ".join(words))
        labels.append(label)
    return texts, labels
