# Machine Learning Projects

A comprehensive collection of machine learning projects spanning classical ML, deep learning, NLP, computer vision, generative models, time series forecasting, reinforcement learning, and **LLM experimentation with Google Gemma** — all built from scratch with **PyTorch** and **scikit-learn**.

---

## Projects

| # | Project | Domain | Highlights |
|:-:|---------|--------|------------|
| 1 | [**Supervised Learning**](supervised_learning/) | Classical ML | 7-algorithm pipeline, auto-preprocessing, grid search tuning, ensemble stacking |
| 2 | [**Deep Learning**](deep_learning/) | Neural Networks | MNIST CNN (99%+), CIFAR-10 ResNet with AMP, Fashion-MNIST autoencoder + t-SNE |
| 3 | [**NLP**](nlp/) | Natural Language | IMDB sentiment LSTM, AG News TextCNN, Word2Vec with analogy solving |
| 4 | [**Computer Vision**](computer_vision/) | Vision | Transfer learning (5 architectures), Grad-CAM attention maps, feature clustering + UMAP |
| 5 | [**Generative Models**](generative/) | Generative AI | DCGAN image generation, VAE with latent interpolation, t-SNE visualisation |
| 6 | [**Time Series**](time_series/) | Forecasting | LSTM forecaster, Transformer forecaster, ARIMA, Holt-Winters, decomposition |
| 7 | [**Reinforcement Learning**](reinforcement_learning/) | RL | PPO LunarLander, DQN Atari Pong, web UI dashboard, TensorBoard logging |
| 8 | [**Gemma LLM**](gemma/) | Large Language Models | Text generation, chat, LoRA fine-tuning, RAG pipeline, embeddings, benchmarking |

---

## Tech Stack

| Category | Technologies |
|----------|-------------|
| **Deep Learning** | PyTorch, torchvision, CUDA/AMP |
| **Classical ML** | scikit-learn, XGBoost, statsmodels |
| **LLMs** | HuggingFace Transformers, PEFT/LoRA, bitsandbytes, FAISS |
| **Visualisation** | Matplotlib, TensorBoard, UMAP, t-SNE |
| **RL** | Stable-Baselines3, Gymnasium |
| **Data** | pandas, NumPy |

---

## Repository Structure

```
├── supervised_learning/          # Classical ML pipeline + ensemble methods
│   ├── ml_pipeline.py            #   Auto-preprocessing, 7 algorithms, grid search
│   ├── ensemble_stacking.py      #   Stacking & voting ensembles
│   └── requirements.txt
│
├── deep_learning/                # PyTorch from scratch
│   ├── mnist_cnn.py              #   Custom CNN, OneCycleLR, 99%+ accuracy
│   ├── cifar10_resnet.py         #   ResNet with residual blocks, AMP
│   ├── fashion_autoencoder.py    #   Conv autoencoder + latent t-SNE
│   └── requirements.txt
│
├── nlp/                          # Natural language processing
│   ├── sentiment_lstm.py         #   Bidirectional LSTM on IMDB
│   ├── text_classifier.py        #   TextCNN (Kim 2014) on AG News
│   ├── word_embeddings.py        #   Word2Vec skip-gram from scratch
│   └── requirements.txt
│
├── computer_vision/              # Transfer learning & feature extraction
│   ├── transfer_learning.py      #   Fine-tune ResNet/EfficientNet + Grad-CAM
│   ├── feature_extractor.py      #   Deep feature clustering + UMAP
│   └── requirements.txt
│
├── generative/                   # Generative models
│   ├── dcgan.py                  #   Deep Convolutional GAN
│   ├── vae.py                    #   Variational Autoencoder
│   └── requirements.txt
│
├── time_series/                  # Forecasting
│   ├── lstm_forecaster.py        #   LSTM sliding-window prediction
│   ├── transformer_forecaster.py #   Transformer encoder for time series
│   ├── classical_forecast.py     #   ARIMA + Holt-Winters + decomposition
│   └── requirements.txt
│
├── reinforcement_learning/       # Game-playing agents
│   ├── scripts/                  #   Train/eval scripts + web UI server
│   ├── rl_utils/                 #   Callbacks, seeding, path helpers
│   ├── ui/                       #   Browser-based control panel
│   └── requirements.txt
│
├── tests/                        # One test file per project, used by CI
│
├── gemma/                        # Google Gemma LLM experiments
│   ├── text_generation.py        #   6 decoding strategies, quantisation
│   ├── chat.py                   #   Multi-turn interactive chat
│   ├── finetune_lora.py          #   LoRA fine-tuning with PEFT
│   ├── rag_pipeline.py           #   Retrieval-augmented generation + FAISS
│   ├── summarizer.py             #   Chunked + hierarchical summarisation
│   ├── structured_output.py      #   Schema-constrained JSON extraction
│   ├── embeddings.py             #   Sentence embeddings, search, clustering
│   ├── benchmark.py              #   FP16 vs INT8 vs INT4 speed/memory
│   └── requirements.txt
│
└── .gitignore
```

---

## Quick Start

Each project is self-contained with its own `requirements.txt`. Pick any project and go:

```bash
# Create a shared virtual environment
python -m venv .venv
source .venv/bin/activate        # Linux and macOS
.\.venv\Scripts\Activate.ps1     # Windows PowerShell

# Install the project you want
pip install -r supervised_learning/requirements.txt
```

On Windows, install PyTorch first if you have an NVIDIA GPU, because the default Windows build is CPU only. [pytorch.org](https://pytorch.org/get-started/locally/) gives the right command for your card.

Add `--smoke` to any training script outside `gemma/` to check your setup in seconds, with made-up data and no download:

```bash
python deep_learning/cifar10_resnet.py --smoke
```

If you redirect a script's output to a file on Windows, set `$env:PYTHONUTF8 = "1"` first, because the scripts print symbols that the default Windows encoding lacks.

---

## Highlights

### Supervised Learning — Compete 7 algorithms in one command
```powershell
python supervised_learning/ml_pipeline.py --dataset iris
```
Automatically preprocesses data, cross-validates Logistic Regression, Random Forest, Gradient Boosting, SVM, KNN, Decision Tree, and XGBoost, then tunes the winner.

### Deep Learning — Custom ResNet on CIFAR-10
```powershell
python deep_learning/cifar10_resnet.py --epochs 50 --device auto
```
Residual blocks from scratch, cosine LR schedule, mixed precision training, saves prediction samples.

### NLP — Sentiment Analysis from Scratch
```powershell
python nlp/sentiment_lstm.py --epochs 5 --device auto
```
Downloads IMDB, builds vocabulary, trains bidirectional LSTM with packed sequences.

### Generative — DCGAN Digits
```powershell
python generative/dcgan.py --epochs 50 --device auto
```
Generates handwritten digits from noise, saves image grids and latent space interpolations.

### Time Series — LSTM vs Transformer
```powershell
python time_series/lstm_forecaster.py --epochs 50
python time_series/transformer_forecaster.py --epochs 30
```
Compare LSTM and Transformer architectures on the same forecasting task.

### Reinforcement Learning — Train a LunarLander Agent
```powershell
cd reinforcement_learning
pip install -r requirements.txt   # or .\scripts\install_windows.ps1 for a new .venv with CUDA PyTorch
python scripts/train_lunarlander_ppo.py --timesteps 500000 --n-envs 16
python scripts/ui_server.py       # web UI at http://127.0.0.1:8000
```

### Gemma — Chat, Fine-tune, and RAG with Google's Open LLM
```powershell
pip install -r gemma/requirements.txt
python gemma/chat.py --quantize int4                     # interactive chat
python gemma/finetune_lora.py --epochs 3                # LoRA fine-tune
python gemma/rag_pipeline.py --query "How do transformers work?"
python gemma/benchmark.py --quants fp16 int8 int4       # speed comparison
```
Text generation with 6 strategies, RAG with FAISS, structured JSON extraction, sentence embeddings with clustering, and full FP16/INT8/INT4 benchmarking.

---

## Requirements

- **Python** 3.10+
- **GPU** recommended (NVIDIA + CUDA). Everything but the Gemma LoRA fine-tuning also runs on CPU, slowly for the image models and very slowly for Gemma
- **Windows**, **Linux** and **macOS**. CI runs every project on Linux, three on Windows and two on macOS
