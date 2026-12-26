import pytest

pytest.importorskip("torch")


def test_dcgan_smoke(run_script, smoke_outputs):
    run_script("generative/dcgan.py", "--smoke")
    assert smoke_outputs() == {
        "dcgan_grid_epoch_001.png", "dcgan_interpolation.png", "dcgan_generator.pt", "dcgan_discriminator.pt"}


@pytest.mark.parametrize("latent_dim", [16, 1])
def test_vae_smoke(run_script, smoke_outputs, latent_dim):
    run_script("generative/vae.py", "--smoke", "--latent-dim", latent_dim)
    assert smoke_outputs() == {
        "vae_samples.png", "vae_reconstructions.png", "vae_latent_grid.png", "vae_latent_tsne.png", "vae_mnist.pt"}
