import pytest

torch = pytest.importorskip("torch")


@pytest.mark.parametrize("script, files", [
    ("mnist_cnn.py", {"mnist_curves.png", "mnist_predictions.png", "mnist_cnn.pt"}),
    ("cifar10_resnet.py", {"cifar10_curves.png", "cifar10_predictions.png"}),
    ("fashion_autoencoder.py", {"fashion_reconstructions.png", "fashion_latent_tsne.png", "fashion_autoencoder.pt"}),
])
def test_smoke(run_script, smoke_outputs, script, files):
    run_script(f"deep_learning/{script}", "--smoke")
    assert files <= smoke_outputs()


def test_prediction_plots_accept_small_batches(tmp_path, monkeypatch):
    import cifar10_resnet
    import mnist_cnn

    labels = torch.tensor([1, 2, 3])
    monkeypatch.setattr(mnist_cnn, "OUTPUT_DIR", tmp_path)
    mnist_cnn.save_predictions(mnist_cnn.MNISTNet(), [(torch.rand(3, 1, 28, 28), labels)], torch.device("cpu"), "small")
    monkeypatch.setattr(cifar10_resnet, "OUTPUT_DIR", tmp_path)
    cifar10_resnet.save_predictions(
        cifar10_resnet.CIFARResNet(), [(torch.rand(3, 3, 32, 32), labels)], torch.device("cpu"))
    assert {p.name for p in tmp_path.iterdir()} == {"small_predictions.png", "cifar10_predictions.png"}
