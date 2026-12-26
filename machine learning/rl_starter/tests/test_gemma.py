"""Gemma itself needs a licence and a multi-gigabyte download, so nothing here touches the real weights.

The first half checks plain text handling with a fake tokenizer. The second half runs the same functions
on a randomly initialised two-layer Gemma 2 made in memory: the words it writes are noise, but every
tensor shape, dtype and library call is real.
"""

import json
import os
import re
from types import SimpleNamespace

import numpy as np
import pytest

os.environ["HF_HUB_OFFLINE"] = "1"  # prove that no test needs the Hugging Face Hub

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

import chat
import gemma_utils
import structured_output
import summarizer
import text_generation


class WordTokenizer:
    """One token per word."""

    bos_token = "<bos>"

    def encode(self, text, add_special_tokens=False):
        return text.split()


# ── text handling ───────────────────────────────────────────────


@pytest.mark.parametrize("text", [
    '{"name": "Ada", "tags": ["x"]}',
    'Sure! ```json\n{"name": "Ada", "tags": ["x"]}\n``` Anything else?',
    'Using {placeholders}: {"name": "Ada", "tags": ["x"]} and {more',
    '[{"name": "Ada", "tags": ["x"]}]',
])
def test_extract_json_finds_the_object(text):
    assert structured_output.extract_json(text) == {"name": "Ada", "tags": ["x"]}


def test_extract_json_with_braces_in_strings_and_deep_nesting():
    data = {"code": "if (x) { y }", "a": {"b": {"c": {"d": 1}}}}
    assert structured_output.extract_json(f"Here: {json.dumps(data)} done") == data


@pytest.mark.parametrize("text", ["", "no json", "42", '"text"', "[1, 2]", '{"name": '])
def test_extract_json_returns_none_without_an_object(text):
    assert structured_output.extract_json(text) is None


def test_validate_schema_names_missing_fields():
    schema = structured_output.SCHEMAS["person"]
    assert structured_output.validate_schema({"name": "Ada", "age": 36}, schema) == (False, ["occupation", "location"])
    assert structured_output.validate_schema(dict.fromkeys(schema), schema) == (True, [])


def test_structured_output_retries_until_valid():
    replies = iter(["no idea", '{"name": "Ada"}', '{"name": "Ada", "age": 36}'])

    class Tokenizer:
        def __call__(self, text, **_):
            assert "Text: Ada, 36" in text and '"age": "integer"' in text
            return SimpleBatch(input_ids=torch.zeros(1, 3, dtype=torch.long))

        def decode(self, *_, **__):
            return next(replies)

    class SimpleBatch(dict):
        def to(self, _):
            return self

    temperatures = []
    model = SimpleNamespace(device="cpu", generate=lambda **kw: temperatures.append(kw["temperature"]) or torch.zeros(1, 5))
    data, _ = structured_output.generate_structured(
        "Ada, 36", {"name": "string", "age": "integer"}, "person", model, Tokenizer())
    assert data == {"name": "Ada", "age": 36}
    assert temperatures == sorted(temperatures, reverse=True) and len(temperatures) == 3


def test_chunks_keep_every_word_and_respect_the_budget():
    text = "First one here. Is this second? " + "word " * 50 + "end. Last one!"
    chunks = summarizer.chunk_text(text, WordTokenizer(), max_chunk_tokens=10)
    assert " ".join(chunks).split() == text.split()
    assert all(len(c.split()) <= 10 for c in chunks)
    assert summarizer.chunk_text("Short. Text.", WordTokenizer(), 100) == ["Short. Text."]


def test_long_text_is_summarised_in_parts_then_merged(monkeypatch):
    seen = []
    monkeypatch.setattr(summarizer, "summarise_chunk", lambda text, *a, **k: seen.append(text) or f"s{len(seen)}")
    text = " ".join(f"word{i}." for i in range(3200))
    assert summarizer.summarise(text, None, WordTokenizer(), "prose", 300) == "s4"
    assert " ".join(seen[:3]) == text and seen[3].endswith("s1\n\ns2\n\ns3")


def test_split_words_overlap():
    assert gemma_utils.split_words("a b c d e", 3, overlap=1) == ["a b c", "c d e"]
    assert gemma_utils.split_words("a b", 3) == ["a b"]
    assert gemma_utils.split_words("  ", 3) == []
    with pytest.raises(ValueError):
        gemma_utils.split_words("a", 3, overlap=3)


def test_chat_fallback_template():
    class NoTemplate:
        def apply_chat_template(self, *_, **__):
            raise ValueError("no template")

    prompt = chat.format_chat([{"role": "user", "content": "hi"}, {"role": "model", "content": "yo"},
                               {"role": "user", "content": "bye"}], NoTemplate())
    assert prompt == ("<start_of_turn>user\nhi<end_of_turn>\n<start_of_turn>model\nyo<end_of_turn>\n"
                      "<start_of_turn>user\nbye<end_of_turn>\n<start_of_turn>model\n")


def test_quantisation_arguments():
    assert "quantization_config" not in gemma_utils.model_kwargs("none")
    assert gemma_utils.model_kwargs("fp16", dtype=torch.float16)["dtype"] == torch.float16
    assert gemma_utils.model_kwargs("int4")["quantization_config"].load_in_4bit
    assert gemma_utils.model_kwargs("int8")["quantization_config"].load_in_8bit


# ── the same functions on a tiny random Gemma 2 ─────────────────


@pytest.fixture(scope="module")
def tiny():
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import Gemma2Config, Gemma2ForCausalLM, PreTrainedTokenizerFast

    special = ["<pad>", "<eos>", "<bos>", "<unk>"]
    words = sorted(set(re.findall(r"\w+|[^\w\s]+", " ".join(rag_words()))))
    vocab = {w: i for i, w in enumerate(special + words)}
    raw = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    raw.post_processor = processors.TemplateProcessing(single="<bos> $A", special_tokens=[("<bos>", 2)])
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw, pad_token="<pad>", eos_token="<eos>", bos_token="<bos>", unk_token="<unk>")
    torch.manual_seed(0)
    model = Gemma2ForCausalLM(Gemma2Config(
        vocab_size=len(vocab), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16, max_position_embeddings=512))
    return model.eval(), tokenizer


def rag_words():
    return ["How do transformers work? What is attention. user model context question neural networks"]


def test_every_decoding_strategy(tiny):
    for name, options in text_generation.STRATEGIES.items():
        text, seconds = text_generation.generate(*tiny, "How do transformers work?", 4, **options)
        assert isinstance(text, str) and seconds > 0, name


@pytest.mark.parametrize("temperature", [0.0, 0.7])
def test_chat_has_exactly_one_bos(tiny, monkeypatch, temperature):
    model, tokenizer = tiny
    seen = []
    original = model.generate
    monkeypatch.setattr(model, "generate", lambda **kw: seen.append(kw["input_ids"][0].tolist()) or original(**kw))
    messages = [{"role": "user", "content": "How do transformers work?"}]
    for template in ("", "<bos>"):  # Gemma's own template begins with <bos>, the fallback does not
        monkeypatch.setattr(chat, "format_chat", lambda m, t: template + "user: " + m[0]["content"])
        chat.generate_response(model, tokenizer, messages, 4, temperature, 0.9, stream=False)
    assert [ids.count(tokenizer.bos_token_id) for ids in seen] == [1, 1]


def test_embeddings_ignore_padding(tiny):
    pytest.importorskip("sklearn")
    import embeddings

    texts = ["neural networks", "What is attention? How do transformers work?"]
    together = embeddings.embed_texts(texts, *tiny)
    alone = embeddings.embed_texts(texts[:1], *tiny)
    np.testing.assert_allclose(np.linalg.norm(together, axis=1), 1, rtol=1e-5)
    np.testing.assert_allclose(together[0], alone[0], atol=1e-4)
    assert embeddings.semantic_search(alone, together, texts, top_k=1)[0][0] == texts[0]


def test_rag_end_to_end(tiny, tmp_path):
    pytest.importorskip("faiss")
    import rag_pipeline

    (tmp_path / "long.txt").write_text("attention " * 450, encoding="utf-8")
    (tmp_path / "short.txt").write_text("neural networks", encoding="utf-8")
    chunks = rag_pipeline.load_documents(str(tmp_path))
    assert [len(c.split()) for c in chunks] == [200, 200, 130, 2]

    index = rag_pipeline.build_index(rag_pipeline.embed_texts(chunks, *tiny))
    query = rag_pipeline.embed_texts(["neural networks"], *tiny)
    results = rag_pipeline.retrieve(query, index, chunks, top_k=10)
    assert results[0]["chunk"] == "neural networks"
    assert sorted(r["index"] for r in results) == [0, 1, 2, 3]  # asking for 10 of 4 gives each once
    assert isinstance(rag_pipeline.generate_answer("What is attention?", [results[0]["chunk"]], *tiny, max_new=4), str)
    assert rag_pipeline.load_documents(str(tmp_path / "missing")) == rag_pipeline.DEMO_CORPUS


def test_benchmark_numbers(tiny):
    pytest.importorskip("matplotlib")
    import benchmark

    result = benchmark.benchmark_single(*tiny, prompt_length=16, gen_tokens=4, num_runs=2)
    assert result["prompt_tokens"] == 16 and 1 <= result["generated_tokens"] <= 4
    assert result["tokens_per_second"] > 0 and result["ms_per_token"] > 0


def test_lora_training_changes_only_the_adapters(tiny, tmp_path):
    """Examples of different lengths, gradient checkpointing and a frozen base: the setup that used to fail."""
    pytest.importorskip("peft")
    pytest.importorskip("datasets")
    import copy

    import finetune_lora

    model, tokenizer = tiny
    data = finetune_lora.load_dataset(None)
    tokenized = data.map(lambda ex: finetune_lora.format_example(ex, tokenizer, 64), remove_columns=data.column_names)
    lengths = [len(ids) for ids in tokenized["input_ids"]]
    assert len(set(lengths)) > 1 and max(lengths) <= 64

    lora = finetune_lora.add_lora(copy.deepcopy(model), r=2, alpha=4)
    before = {n: p.detach().clone() for n, p in lora.named_parameters()}
    trainer = finetune_lora.build_trainer(lora, tokenizer, tokenized, tmp_path, epochs=2, batch_size=2, lr=1e-2)
    trainer.train()
    changed = {n for n, p in lora.named_parameters() if not torch.equal(p.detach().cpu(), before[n].cpu())}
    assert changed and all("lora_" in n for n in changed)
    assert [h["loss"] for h in trainer.state.log_history if "loss" in h]
