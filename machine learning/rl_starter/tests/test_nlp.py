import tarfile

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import data_utils
import sentiment_lstm
import text_classifier
import word_embeddings


@pytest.mark.parametrize("script, files", [
    ("sentiment_lstm.py", {"sentiment_curves.png", "sentiment_lstm.pt"}),
    ("text_classifier.py", {"textcnn_curves.png", "textcnn_agnews.pt"}),
    ("word_embeddings.py", {"word2vec_tsne.png", "word2vec_embeddings.npy"}),
])
def test_smoke(run_script, smoke_outputs, script, files):
    run_script(f"nlp/{script}", "--smoke")
    assert smoke_outputs() == files


def test_tokenizers():
    assert sentiment_lstm.tokenize("Great!<br /><br />Isn't it? 10/10") == ["great", "isnt", "it", "1010"]
    assert text_classifier.tokenize("Oil hits $50") == ["oil", "hits", "50"]


def test_vocabulary_drops_rare_words_and_maps_unknown():
    vocab = sentiment_lstm.Vocabulary(min_freq=2, max_size=10)
    vocab.build(["good good film", "good film odd"])
    assert vocab.itos == ["<pad>", "<unk>", "good", "film"]
    assert vocab.encode("good odd film") == [2, 1, 3]


def test_empty_review_does_not_break_a_batch():
    vocab = sentiment_lstm.Vocabulary(min_freq=1)
    vocab.build(["good film"])
    data = sentiment_lstm.IMDBDataset(["good film", "!!!"], [1, 0], vocab)
    padded, _, lengths = sentiment_lstm.collate_fn([data[0], data[1]])
    assert lengths.tolist() == [2, 1]
    assert sentiment_lstm.SentimentLSTM(len(vocab))(padded, lengths).shape == (2,)


def test_very_short_headlines_reach_the_widest_filter():
    padded, _ = text_classifier.collate([(torch.tensor([2]), 0), (torch.tensor([3, 4]), 1)])
    assert padded.shape == (2, 5)
    assert text_classifier.TextCNN(vocab_size=10)(padded).shape == (2, 4)


def test_analogy_direction():
    """man is to king as woman is to queen."""
    vocab = word_embeddings.Vocabulary(min_freq=1)
    vocab.build("man king woman queen tree".split())
    vectors = {"man": [1, 0, 0], "woman": [0, 1, 0], "king": [1, 0, 1], "queen": [0, 1, 1], "tree": [-1, -1, -1]}
    embeddings = np.array([vectors[w] for w in vocab.itos], dtype=float)
    assert word_embeddings.solve_analogy(vocab, embeddings, "man", "king", "woman", top_k=1)[0][0] == "queen"


def test_own_corpus(run_script, tmp_path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("the cat sat on the mat with the dog " * 30, encoding="utf-8")
    run_script("nlp/word_embeddings.py", "--corpus", corpus, "--epochs", 1)
    assert (tmp_path / "outputs" / "word2vec_embeddings.npy").exists()
    corpus.write_text("too short", encoding="utf-8")
    assert "Corpus too small" in run_script("nlp/word_embeddings.py", "--corpus", corpus, ok=False).stderr


def test_download_leaves_no_half_file(tmp_path):
    source = tmp_path / "source.txt"
    source.write_text("hello")
    data_utils.download(source.as_uri(), tmp_path / "new" / "copy.txt")
    assert (tmp_path / "new" / "copy.txt").read_text() == "hello"
    with pytest.raises(OSError):
        data_utils.download((tmp_path / "missing").as_uri(), tmp_path / "bad.txt")
    assert not (tmp_path / "bad.txt").exists()


def test_imdb_archive_layout(tmp_path, monkeypatch):
    tree = tmp_path / "make" / "aclImdb"
    for split in ("train", "test"):
        for label in ("pos", "neg"):
            (tree / split / label).mkdir(parents=True)
            (tree / split / label / "0_1.txt").write_text(f"{split} {label}", encoding="utf-8")

    def fake_download(url, dest):
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(dest, "w:gz") as tar:
            tar.add(tree, arcname="aclImdb")

    monkeypatch.setattr(sentiment_lstm, "download", fake_download)
    root = sentiment_lstm.download_imdb(tmp_path / "data")
    assert sentiment_lstm.load_imdb_split(root, "test") == (["test pos", "test neg"], [1, 0])
    assert [p.name for p in (tmp_path / "data").iterdir()] == ["aclImdb"]


def test_ag_news_csv(tmp_path, monkeypatch):
    def fake_download(url, dest):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text('"3","Oil, up","Prices rose"\n"4","Robot","New"\n', encoding="utf-8")

    monkeypatch.setattr(text_classifier, "download", fake_download)
    texts, labels, _, _ = text_classifier.download_ag_news(tmp_path)
    assert texts == ["Oil, up Prices rose", "Robot New"]
    assert [text_classifier.AG_CLASSES[i] for i in labels] == ["Business", "Sci/Tech"]
