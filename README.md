<div align="center">

# VADoP

### Visual-Aware Damaged Content Prediction for Ancient Documents

**English** | [Tiếng Việt](README.vi.md)

[![PRICAI 2026](https://img.shields.io/badge/PRICAI-2026-8A2BE2)](https://2026.pricai.org/program/paper-sessions)
[![Best Paper Runner-Up](https://img.shields.io/badge/Award-Best_Paper_Runner--Up-DAA520)](https://acsfid.github.io/VADoP/)
[![Paper](https://img.shields.io/badge/Paper-PDF-B31B1B)](https://acsfid.github.io/pdf/Nhut_PRICAI2026.pdf)
[![Project Page](https://img.shields.io/badge/Project-Page-624AFF)](https://acsfid.github.io/VADoP/)
[![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

**Minh-Nhut Dang · Thanh-Trieu Duong · Dien Dinh<sup>†</sup> · Long Nguyen**

University of Science, VNU-HCM, Ho Chi Minh City, Vietnam

<sup>†</sup> Corresponding author

</div>

> **VADoP adapts vision–language models to restore missing characters in damaged ancient Chinese rubbings**, using both the damaged image and the incomplete text.

## 🔥 News

- **2026-12-29**: Training, inference and evaluation code is released.
- **2026-11**: The paper is presented at **PRICAI 2026** and receives the **Best Paper Runner-Up Award**.

## ✨ Overview

<p align="center">
  <img src="fig/darus-pipeline.png" alt="DaRuS pipeline" width="100%">
</p>

**DaRuS** builds damaged rubbing pages from text alone: train/validation split, character variant augmentation, rubbing image synthesis and damage simulation.

<p align="center">
  <img src="fig/vadop-architecture.png" alt="Qwen3-VL architecture for VADoP" width="100%">
</p>

**VADoP** fine-tunes Qwen3-VL with QLoRA to predict the characters behind numbered mask tokens.

### Key contributions

- DaRuS, a text-driven full-page synthesis pipeline that needs no manually annotated rubbing images.
- VADoP-Syn, a synthetic dataset with 27,481 samples and 27,392 unique characters, used to fine-tune Qwen3-VL.
- Ablation and attention analyses showing that visual input is crucial for this task.

## 📦 Resources

| Resource | Link | Status |
|---|---|---|
| Paper | [PDF](https://acsfid.github.io/pdf/Nhut_PRICAI2026.pdf) | Available |
| Project page | [acsfid.github.io/VADoP](https://acsfid.github.io/VADoP/) | Available |
| Training, inference and evaluation code | [`src/`](src) | Available |
| Dataset (VADoP-Syn) | | Not publicly released |
| DaRuS synthesis code | | Not in this repository |

## 🚀 Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/acsfid/VADoP.git
cd VADoP
```

### 2. Set up the environment

```bash
just setup
```

### 3. Prepare the data

Our data is not publicly released. Prepare your own data in the [HDR format](docs/guide.md#2-data-preparation) and set `data.root` in the shared config to it.

### 4. Train

```bash
just sft 3c configs/shared_v313.yaml --smoke
just sft 3c configs/shared_v313.yaml
```

### 5. Run inference and evaluation

```bash
just infer 3c .outputs/sft/3C <WANDB_TRAINING_RUN_ID> \
  configs/shared_v313.yaml test 3

just eval-jsonl .outputs/sft/3C/inference/test_predictions.jsonl \
  <WANDB_TRAINING_RUN_ID> 3c
```

> [!NOTE]
> Requires Linux, an NVIDIA GPU, `uv` and `just`. The paper's experiments ran on one RTX A6000 (48 GB). See the [full guide](docs/guide.md) for data format, configs, baselines, evaluation and troubleshooting.

## 📊 Results

FPHDR test set (1,664 real rubbing images). Values in %. I = image, T = text.

| Method | Input | Top-1 ↑ | Top-5 ↑ | Mask F1 ↑ | CER ↓ |
|---|---|---:|---:|---:|---:|
| AutoHDR-Qwen2-1.5B | T | 40.27 | 50.62 | 97.32 | 32.47 |
| AutoHDR-Qwen2-7B | T | 67.02 | 72.12 | 96.92 | 19.49 |
| Qwen3-1.7B | T | 23.22 | 34.33 | 93.22 | 54.57 |
| Qwen3-8B | T | 25.80 | 36.64 | 93.25 | 53.39 |
| Qwen3-VL-2B | T | 23.23 | 34.35 | 97.81 | 40.50 |
| Qwen3-VL-8B | T | 27.55 | 39.11 | 94.96 | 40.10 |
| **VADoP-2B** | I+T | 63.25 | 71.36 | **97.89** | 20.44 |
| **VADoP-4B** | I+T | 64.99 | 72.79 | 97.74 | 19.71 |
| **VADoP-8B** | I+T | **71.05** | **77.53** | 97.17 | **17.31** |

Removing the image from the multimodal fine-tuned 2B model lowers Top-1 accuracy by 43.84 points.

## 💙 Acknowledgements

- [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL)
- [Unsloth](https://github.com/unslothai/unsloth)
- [AutoHDR](https://github.com/SCUT-DLVCLab/AutoHDR)

This research is funded by University of Science, VNU-HCM under grant number CNTT 2025-36.

## 📜 License

The code is released under the [MIT License](LICENSE).

## ✒️ Citation

If VADoP is useful in your research, please cite:

```bibtex
@inproceedings{dang2026vadop,
  title     = {{VADoP}: Visual-Aware Damaged Content Prediction for Ancient Documents},
  author    = {Dang, Minh-Nhut and Duong, Thanh-Trieu and Dinh, Dien and Nguyen, Long},
  booktitle = {Pacific Rim International Conference on Artificial Intelligence (PRICAI)},
  year      = {2026}
}
```
