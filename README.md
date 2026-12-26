# Machine Learning Projects

[![CI](https://github.com/Dakotahernandez/Machine-learning-projects/actions/workflows/ci.yml/badge.svg)](https://github.com/Dakotahernandez/Machine-learning-projects/actions/workflows/ci.yml)

Eight small machine learning projects in Python, from scikit-learn pipelines to PyTorch networks, game-playing agents and Google's Gemma language model. Each one has its own folder, README and requirements, and runs on its own.

Everything lives in [`machine learning/rl_starter`](machine%20learning/rl_starter).

| Project | What it does | First real run downloads (approx.) | GPU |
|---|---|---|---|
| [Supervised learning](machine%20learning/rl_starter/supervised_learning) | Compares seven classic models on built-in data or your own CSV, tunes the best one, plus stacking and voting | nothing | not used |
| [Deep learning](machine%20learning/rl_starter/deep_learning) | MNIST CNN, CIFAR-10 ResNet, Fashion-MNIST autoencoder | MNIST, CIFAR-10 (170 MB), Fashion-MNIST | useful for CIFAR-10 |
| [NLP](machine%20learning/rl_starter/nlp) | IMDB sentiment LSTM, AG News TextCNN, Word2Vec from scratch | IMDB (80 MB), AG News (30 MB), one Gutenberg book | recommended for the LSTM, an epoch took over 13 minutes on a 4-core CPU |
| [Computer vision](machine%20learning/rl_starter/computer_vision) | Fine-tunes pretrained CNNs with Grad-CAM, clusters images by deep features | CIFAR-100 (170 MB) or Flowers102 (350 MB), ImageNet weights | recommended |
| [Generative models](machine%20learning/rl_starter/generative) | DCGAN and a variational autoencoder | MNIST, or CelebA by hand | recommended for DCGAN |
| [Time series](machine%20learning/rl_starter/time_series) | LSTM, Transformer, ARIMA and Holt-Winters forecasts | nothing, it makes its own data | not needed |
| [Reinforcement learning](machine%20learning/rl_starter/reinforcement_learning) | PPO for LunarLander, DQN for Atari Pong, a local web control panel | nothing | useful for Pong |
| [Gemma LLM](machine%20learning/rl_starter/gemma) | Chat, LoRA fine-tuning, RAG, summaries, JSON extraction, embeddings, benchmarks | about 5 GB, after accepting Google's licence | needed in practice |

## Try one

You need Python 3.10 or newer. The first project is the quickest because it needs no PyTorch and no download.

Linux and macOS:

```bash
git clone https://github.com/Dakotahernandez/Machine-learning-projects.git
cd "Machine-learning-projects/machine learning/rl_starter"
python3 -m venv .venv
source .venv/bin/activate
pip install -r supervised_learning/requirements.txt
python supervised_learning/ml_pipeline.py --dataset iris
```

Windows (PowerShell):

```powershell
git clone https://github.com/Dakotahernandez/Machine-learning-projects.git
cd "Machine-learning-projects\machine learning\rl_starter"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r supervised_learning\requirements.txt
python supervised_learning\ml_pipeline.py --dataset iris
```

Plots go to an `outputs` folder inside the folder you run from.

For the other projects, swap the folder name. On Windows, `pip` installs PyTorch without GPU support by default. To use an NVIDIA card, install PyTorch first with the command that [pytorch.org](https://pytorch.org/get-started/locally/) gives for your system, then the project's requirements.

## Check that it works before a long run

Every training script outside `gemma` takes `--smoke`. It uses a little made-up data, trains for one or two passes on the CPU, downloads nothing, and writes to `outputs/smoke` (or `models/smoke` for the game agents) so real results stay as they are. The scores it prints mean nothing. It only shows that your setup works.

```bash
python deep_learning/mnist_cnn.py --smoke
python nlp/sentiment_lstm.py --smoke
python reinforcement_learning/scripts/train_lunarlander_ppo.py --smoke
```

## Results from real runs

One run each of these commands on a GitHub Actions Linux runner (4 CPU cores, no GPU) on 26 December 2026. Your numbers will differ a little.

| Command | Result |
|---|---|
| `deep_learning/mnist_cnn.py --epochs 5` | 99.4% test accuracy |
| `nlp/text_classifier.py --epochs 2` | 90.2% test accuracy on AG News |
| `supervised_learning/ml_pipeline.py --dataset iris` | SVM picked, 29 of 30 test flowers right |
| `reinforcement_learning/scripts/train_lunarlander_ppo.py` (500,000 steps, 16 environments) | mean reward 230 over 20 episodes, where 200 counts as solved |

## Tests

```bash
pip install pytest
pytest tests/test_supervised_learning.py   # one file per project, run it with that project's requirements
```

[CI](.github/workflows/ci.yml) installs each project from its requirements file and runs its tests on Linux, and some of them on Windows and macOS too. The tests use the smoke runs, so they check that the code works, not how accurate a full training run gets. The real Gemma weights are never downloaded: its scripts are tested on a tiny random model with the same architecture.
