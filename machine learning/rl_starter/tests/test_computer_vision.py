import numpy as np
import pytest

torch = pytest.importorskip("torch")


@pytest.mark.parametrize("model", ["resnet18", "efficientnet_b0", "mobilenet_v3_small"])
def test_transfer_learning_smoke(run_script, smoke_outputs, model):
    out = run_script("computer_vision/transfer_learning.py", "--smoke", "--model", model).stdout
    assert "Phase 1" in out and "Phase 2" in out
    assert {f"{model}_cifar100_curves.png", f"{model}_cifar100_gradcam.png"} <= smoke_outputs()


def test_flowers_transforms_smoke(run_script, smoke_outputs):
    run_script("computer_vision/transfer_learning.py", "--smoke", "--dataset", "flowers102")
    assert "resnet18_flowers102_gradcam.png" in smoke_outputs()


def test_feature_extractor_smoke(run_script, smoke_outputs):
    out = run_script("computer_vision/feature_extractor.py", "--smoke").stdout
    assert "Query 0" in out and "Query 100" not in out  # only 48 images, so no image 100
    assert smoke_outputs() == {"features_resnet18_cifar100.npz", "features_resnet18_cifar100_umap.png"}


def test_gradcam_is_a_normalised_map():
    from transfer_learning import GradCAM, build_model

    model, _ = build_model("resnet18", 5, pretrained=False)
    cam = GradCAM(model).generate(torch.rand(1, 3, 224, 224))
    assert cam.shape == (224, 224) and cam.min() >= 0 and cam.max() <= 1


def test_only_the_head_is_trainable_at_first():
    from transfer_learning import MODEL_REGISTRY, build_model

    for name in MODEL_REGISTRY:
        model, head = build_model(name, 7, pretrained=False)
        assert {n for n, p in model.named_parameters() if p.requires_grad} == {f"{head}.weight", f"{head}.bias"}


def test_nearest_never_returns_the_query():
    from feature_extractor import find_nearest

    features = np.array([[0.0], [0.0], [1.0], [5.0]])  # image 1 is a copy of image 0
    assert find_nearest(features, 1, top_k=2) == [0, 2]
