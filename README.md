# GPT-2 Reproduced

An educational implementation of the **GPT-2 124M architecture**, with FineWeb-Edu preprocessing, sharded data loading, distributed-training infrastructure, and HellaSwag evaluation.

> **Project status:** Training infrastructure and model implementation are complete and testable. This repository does **not** currently publish a fully trained GPT-2 checkpoint.

## Overview

This project explores the engineering behind GPT-2-style autoregressive language models rather than wrapping a pretrained model.

It includes:

- GPT-2 124M-style Transformer architecture
- causal self-attention using PyTorch SDPA
- tied token-embedding / language-model-head weights
- GPT-2 BPE tokenization
- FineWeb-Edu preprocessing
- memory-mapped NumPy token shards
- distributed data-parallel training support
- gradient accumulation
- mixed-precision training
- cosine learning-rate decay
- checkpoint/resume support
- validation-loss monitoring
- HellaSwag evaluation
- lightweight CPU model tests

## Architecture

The default full configuration follows GPT-2 124M:

| Component           |                    Value |
| ------------------- | -----------------------: |
| Layers              |                       12 |
| Attention heads     |                       12 |
| Embedding dimension |                      768 |
| Context length      |                     1024 |
| Vocabulary size     |                   50,257 |
| Architecture        | Decoder-only Transformer |
| Objective           |    Next-token prediction |

The reusable model implementation lives in:

```text
gpt2_reproduced/model.py
```

## FineWeb-Edu dataset

The accompanying Kaggle dataset contains approximately **9.95 billion GPT-2 BPE tokens** derived from FineWeb-Edu.

### Audited dataset statistics

| Property          |             Value |
| ----------------- | ----------------: |
| Total tokens      |     9,953,989,344 |
| Storage           |         19.908 GB |
| Files             | 100 `.npy` shards |
| Training shards   |                99 |
| Validation shards |                 1 |
| Storage dtype     |          `uint16` |
| Token ID range    |           0–50256 |
| EOS token         |             50256 |
| Typical shard     |       100M tokens |

Dataset:

https://www.kaggle.com/datasets/namanchanana/fineweb

The shards are designed for memory-mapped loading, so experiments do not need to load the entire ~20 GB corpus into RAM.

## Repository structure

```text
GPT_2_Reproduced/
├── gpt2_reproduced/
│   ├── __init__.py
│   └── model.py
│
├── data/
│   ├── __init__.py
│   └── prepare_fineweb.py
│
├── training/
│   ├── __init__.py
│   └── train_gpt2.py
│
├── evaluation/
│   ├── __init__.py
│   └── hellaswag.py
│
├── tests/
│   └── test_model.py
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── CONTRIBUTING.md
├── SECURITY.md
├── NOTICE.md
├── CITATION.cff
├── LICENSE
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/Rishy-09/GPT_2_Reproduced.git
cd GPT_2_Reproduced
```

For the reusable model and tests:

```bash
pip install -e ".[dev]"
```

For the complete training/data/evaluation environment:

```bash
pip install -r requirements.txt
```

## Quick model check

A tiny configuration can be used to verify the architecture without training GPT-2:

```python
import torch

from gpt2_reproduced import GPT, GPTConfig

config = GPTConfig(
    block_size=16,
    vocab_size=100,
    n_layer=2,
    n_head=2,
    n_embd=32,
)

model = GPT(config)

x = torch.randint(0, 100, (2, 8))
logits, loss = model(x, x)

print(logits.shape)
print(loss)
```

This is the type of configuration used by the automated test suite.

## Data preprocessing

`data/prepare_fineweb.py` prepares FineWeb-Edu for GPT-style training by:

1. reading FineWeb-Edu documents;
2. tokenizing text with GPT-2 BPE;
3. inserting the GPT-2 end-of-text token;
4. storing token IDs as `uint16`;
5. splitting the stream into large NumPy shards.

The resulting files follow names such as:

```text
edufineweb_train_000001.npy
edufineweb_train_000002.npy
...
edufineweb_val_000000.npy
```

The published Kaggle corpus contains 99 training shards and one validation shard.

## Training

The training entry point is:

```bash
python -m training.train_gpt2
```

The default configuration represents a **full-scale training schedule** and is computationally expensive.

Do not run it accidentally expecting a quick demo.

The script supports:

- multi-GPU DDP
- gradient accumulation
- mixed precision
- AdamW
- gradient clipping
- warmup + cosine LR decay
- validation
- checkpoint saving/resuming
- early stopping
- optional Weights & Biases logging

The default configuration starts **from scratch**. To resume a run, explicitly configure `init_from="resume"` and provide a valid checkpoint path.

## Evaluation

HellaSwag utilities are located in:

```text
evaluation/hellaswag.py
```

The training pipeline also contains integrated HellaSwag evaluation suitable for the custom GPT implementation.

No HellaSwag score is claimed here because this repository does not currently publish a fully trained checkpoint.

## Tests

The automated tests use tiny model configurations and therefore do **not** train GPT-2 or require the FineWeb-Edu corpus.

Run:

```bash
pytest -v
```

GitHub Actions performs these checks automatically.

## What this repository does not claim

This repository currently does **not** provide:

- a fully trained GPT-2 reproduction checkpoint;
- benchmark parity with OpenAI GPT-2;
- a completed 600,000-step FineWeb-Edu training run;
- benchmark scores from a nonexistent trained checkpoint.

The purpose is to provide a transparent and reproducible implementation of the architecture, data pipeline, and training infrastructure.

## Related Kaggle resources

### FineWeb-Edu token dataset

**FineWeb-Edu | 9.95B GPT-2 Token Shards**

https://www.kaggle.com/datasets/namanchanana/fineweb

**Dataset DOI:** https://doi.org/10.34740/kaggle/dsv/23169923

### Dataset exploration notebook

**FineWeb-Edu 9.95B | GPT-2 Token Shard Explorer**

The companion Kaggle notebook demonstrates shard auditing, GPT-2 decoding, EOS boundaries, memory mapping, causal sequence construction, and PyTorch batching without performing model training.

## Attribution

### GPT-2

Radford et al., _Language Models are Unsupervised Multitask Learners_.

https://openai.com/research/better-language-models

### FineWeb / FineWeb-Edu

The training corpus is derived from **FineWeb-Edu**, released by the Hugging Face FineWeb team and ultimately sourced from Common Crawl.

https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu

FineWeb paper:

https://arxiv.org/abs/2406.17557

### Educational inspiration

The implementation and training workflow were influenced by Andrej Karpathy's educational GPT and nanoGPT work.

https://github.com/karpathy/nanoGPT

## License

Repository source code is released under the **MIT License**.

FineWeb-Edu and other third-party datasets, libraries, and resources remain subject to their respective licenses and terms.

See [NOTICE.md](NOTICE.md) for additional attribution information.

## Citation

Citation metadata is available in [`CITATION.cff`](CITATION.cff).
