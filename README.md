# Continuous Depth Batching (CDB) for Looped Language Models

[![arXiv](https://img.shields.io/badge/arXiv-2608.09444-b31b1b.svg)](https://arxiv.org/abs/2608.09444)
[![Project Page](https://img.shields.io/badge/Project-Page-blue.svg)](https://kschwethelm.github.io/continuous-depth-batching/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

This repository contains our [paper's](https://arxiv.org/abs/2608.09444) implementation of Continuous Depth Batching (CDB), a method for efficient inference with depth-adaptive looped language models.
Loop-SGLang is a lightweight inference framework for looped language models built on [Mini-SGLang](https://github.com/sgl-project/mini-sglang) and [SGLang](https://github.com/sgl-project/sglang).
It includes several features missing in standard inference frameworks, like efficient per-token early-exits via [Continuous Depth Batching](https://arxiv.org/abs/2608.09444) and looped KV cache sharing policies.

> [!NOTE]
> Our new Loop-SGLang implementation reproduces the results of the paper with substantially higher throughput.
> We will release the updated results soon (the main findings barely change).
> The original implementation used for the current preprint is available at the [`preprint-v2-code`](https://github.com/kschwethelm/continuous-depth-batching/tree/preprint-v2-code) tag.
> We are continuing the development of Loop-SGLang in a [separate codebase](https://github.com/kschwethelm/loop-sglang).

## Features for Looped Models

- **Efficient scheduling**: Full-depth CB and depth-adaptive CDB schedulers.
- **Supported looped models**: All four [Ouro](https://huggingface.co/collections/KristianS7/looped-lm-serving-inference) versions and [Huginn](https://huggingface.co/KristianS7/huginn-0125).
  Use our model forks for compatibility with Loop-SGLang: [forks on HF](https://huggingface.co/collections/KristianS7/looped-lm-serving-inference).
- **Looped KV caches**: Depth-indexed, last-exited, and fully shared looped KV policies.
- **Downstream task evaluation**: [lm-eval](https://github.com/eleutherai/lm-evaluation-harness) integration, including continuation likelihood with forced decoding needed for evaluating early exits and shared KV caches.
- **Runtime benchmarking**:  via `loopsgl.benchmark`.
- **CDB paper reproduction**: Scripts in `shells` folder reproduce the results of [Continuous Depth Batching paper](https://arxiv.org/abs/2608.09444).

## General Inference Features

- **Closeness to SGLang**: We keep implementations and parameter names as close as possible to SGLang for easy code entry.
- **High Performance**: Achieves state-of-the-art throughput and latency with advanced optimizations.
- **Lightweight & Readable**: A clean, modular, and fully type-annotated codebase that is easy to understand and modify.
- **Advanced Optimizations**:
  - **Radix Cache**: Reuses KV cache for shared prefixes across requests.
  - **Chunked Prefill**: Reduces peak memory usage for long-context serving.
  - **Overlap Scheduling**: Hides CPU scheduling overhead with GPU computation.
  - **Tensor Parallelism**: Scales inference across multiple GPUs.
  - **Optimized Kernels**: Integrates **FlashAttention** and **FlashInfer** for maximum efficiency.
  - **Retraction**: When KV cache is full, retract running sequences via CPU offloading or recomputation.
  - **CUDA Graphs**: Reduces kernel launch overhead during prefill and decode.
  - ...

## Quick Start

> **⚠️ Platform Support**: Loop-SGLang currently supports **Linux only** (x86_64 and aarch64) because it depends on Linux-specific CUDA kernels (`sgl-kernel`, `flashinfer`).

### 1. Environment Setup

We recommend using `uv` for a fast and reliable installation (note that `uv` does not conflict with `conda`).

```bash
# Create a virtual environment (Python 3.10+ recommended)
uv venv --python=3.12
source .venv/bin/activate
```

**Prerequisites**: Loop-SGLang relies on CUDA kernels that are JIT-compiled. Ensure you have the **NVIDIA CUDA Toolkit** installed and that its version matches your driver's version. You can check your driver's CUDA capability with `nvidia-smi`.

### 2. Installation

Install Loop-SGLang directly from source.
The Python package is `loopsgl`, and the CLI runs with `loopsgl serve`.

```bash
git clone https://github.com/kschwethelm/continuous-depth-batching.git
cd continuous-depth-batching && uv venv --python=3.12 && source .venv/bin/activate
uv pip install -e .
```

### 3. Online Serving

Launch an OpenAI-compatible API server with a single command.

```bash
# Deploy Ouro or Huginn with the default depth-indexed loop cache
loopsgl serve --model "KristianS7/Ouro-1.4B"
loopsgl serve --model "KristianS7/huginn-0125"
# Deploy Ouro with early-exit and CDB
loopsgl serve --model "KristianS7/Ouro-1.4B-Thinking" --exit-threshold 0.2

# Deploy Ouro 2.6B on 2 GPUs with Tensor Parallelism, on port 30000
loopsgl serve --model "KristianS7/Ouro-2.6B-Thinking" --exit-threshold 0.2 --tp 2 --port 30000
```

Once the server is running, you can send requests using standard tools like `curl` or any OpenAI-compatible client.

### 4. Interactive Shell

Chat with your model directly in the terminal by adding the `--shell` flag.

```bash
loopsgl serve --model "KristianS7/Ouro-1.4B-Thinking" --exit-threshold 0.2 --shell
```

![shell-example](assets/shell.png)

Use `/clear` to clear the chat history.
Reasoning traces are displayed in italic text and loop steps are colored.
Use `/colors` to toggle shell styling.

### 5. Accuracy Evaluation

Install the optional `eval` dependencies to run generation and continuation likelihood benchmarks.
For example, run GSM8K generation on Ouro with early exits:

```bash
uv run --extra eval python -m loopsgl.evaluation run --model loopsgl \
    --model_args pretrained=KristianS7/Ouro-1.4B,loop_cache_policy=last_exited,exit_threshold=0.2,max_gen_toks=256 \
    --tasks gsm8k_cot --num_fewshot 3 --batch_size auto
```

Likelihood scoring uses prefill for non-looped models and full-depth CB with depth-indexed KV.
Early exits and shared KV require forced decoding as otherwise the tokens attend to the wrong KV states.
The model decodes the continuation token by token using KV cache, as in normal generation, but receives the continuation token as the next input instead of its own prediction.
We collect the log probabilities of the continuation tokens.
Set `score_first_token_in_decode=True` to score the first continuation token through decode as well.
For example, run HellaSwag with early exits:

```bash
uv run --extra eval python -m loopsgl.evaluation run --model loopsgl \
    --model_args pretrained=KristianS7/Ouro-1.4B,loop_cache_policy=last_exited,exit_threshold=0.2,score_first_token_in_decode=True \
    --tasks hellaswag --num_fewshot 10 --batch_size auto
```

## Reproducing the Paper

The scripts in [`shells/paper/`](shells/paper/) reproduce the experiments of the paper, and [`shells/paper/README.md`](shells/paper/README.md) maps each script to its figures and tables.
All GPU jobs are submitted to SLURM through `shells/_submit.sh`, which reads a machine configuration:

```bash
cp shells/_machine_config.sh.template shells/_machine_config.sh
```

Edit `shells/_machine_config.sh` to set the dataset and cache directories, the SLURM partition and account, and the GPU resources.
For example, run the offline throughput sweep for Ouro on ShareGPT with:

```bash
MODEL=ouro DATASET=sharegpt ./shells/_submit.sh \
  shells/paper/throughput_exit-sweep.sh -- --time=24:00:00
```

Arguments before `--` are passed to the experiment script, while arguments after `--` are passed to `sbatch`.
Job logs are written to `logs/<script-name>/`.
The throughput and serving experiments replay recorded workloads, so run `shells/paper/workloads/record_workload.sh` first.
It reads the ShareGPT, Alpaca, and ArXiv source files from `DATA_ROOT`, with the expected file names listed in the script.

## 📚 Learn More

- **[Detailed Features](./docs/features.md)**: Explore all available features and command-line arguments.
- **[System Architecture](./docs/structures.md)**: Dive deep into the design and data flow.

## Citation

If you find our code helpful, please cite our paper:

```bibtex
@misc{schwethelm2026cdb,
      title={Depth-adaptive Inference of Looped Language Models via Continuous Depth Batching},
      author={Kristian Schwethelm and Daniel Rueckert and Georgios Kaissis},
      year={2026},
      eprint={2608.09444},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2608.09444},
}
```
