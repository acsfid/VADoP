# VADoP usage guide

[← README](../README.md)

## Use cases

| Use case | Preset/entrypoint | Output |
| --- | --- | --- |
| SFT on images and damaged text | `configs/{1a..6b}.yaml`, `src.finetune.sft_unsloth` | LoRA adapter and resume checkpoint |
| Text-only ablation on VLMs | `configs/*-text.yaml`, `configs/*-txt.yaml` | Adapter that does not use images |
| LLM-only ablation | `configs/*-llm.yaml` | Adapter for Qwen/Qwen2.5 LLMs |
| Single-sample / full-split inference | `single_predict`, `batch_predict` | Prediction JSONL |
| AutoHDR baseline | `baseline-1.5.yaml`, `baseline-7.yaml` | Predictions and metrics |
| Validation/evaluation | `val_loss`, `jsonl_eval` | Loss, Top-1/5, CER, mask-token P/R/F1 |
| Semantic evaluation | `sikubert_semantic` | MaxSem@5, MeanSem@5 |
| Grad-CAM | `visualize_compare` | Heatmaps and overlay images |
| Architecture report | `qwen3_vl_architecture` | JSON and Markdown |

See [`docs/evaluation_metrics.md`](evaluation_metrics.md) for the metric
formulas and [`docs/qwen3_vl_architecture.md`](qwen3_vl_architecture.md)
for the architecture analysis.

## 1. Setup

### Requirements

- Linux, an NVIDIA GPU and a driver compatible with PyTorch CUDA 12.8.
- Python `>=3.10,<3.14` (the repo currently pins `.python-version` to `3.10`).
- `uv`, `just`, Git and `unzip` available on `PATH`.
- A GPU with BF16 support if you keep `bf16: true`. The VRAM needed depends on
  the model, context length, image size and batch size.
- A Hugging Face account for gated resources; a Weights & Biases account if
  logging is enabled.

```bash
nvidia-smi
python --version
uv --version
just --version
unzip -v

just setup
```

`just setup` runs `uv sync`, then builds/installs
`flash-attn==2.8.3` separately with `--no-build-isolation --no-deps`. Flash
Attention is not listed in `pyproject.toml`, so a later exact `uv sync` may
remove the package. If that happens, run `just setup` again.

Check the environment after installation:

```bash
uv run python - <<'PY'
import torch
import transformers
import trl
import unsloth
import flash_attn

print("torch:", torch.__version__, "CUDA runtime:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("BF16 supported:", torch.cuda.is_bf16_supported())
print("transformers:", transformers.__version__)
print("trl:", trl.__version__)
print("unsloth:", getattr(unsloth, "__version__", "unknown"))
print("flash_attn:", flash_attn.__version__)
PY
```

Log in when needed:

```bash
uvx hf auth login
uv run wandb login
```

To disable W&B, set `logging.wandb.enabled: false` and remove `wandb` from
`training.report_to` in your own shared config.

## 2. Data preparation

### HDR contract

The SFT loader reads JSONL using the layout below. The examples throughout this
README use `data/SynthRubV2-Processed` from `configs/shared_v313.yaml`.

```text
data/SynthRubV2-Processed/
├── train/
│   ├── origin.jsonl
│   ├── synthetic.jsonl
│   ├── synthetic_aug2.jsonl
│   └── synthetic_aug4.jsonl
├── val.jsonl
├── test.jsonl
└── images/
    ├── train/...
    ├── val/...
    └── test/...
```

Only the train file selected by `data.train_source` has to exist. Valid values:
`origin`, `synthetic`, `synthetic_aug2`, `synthetic_aug4`.

One JSONL line (shown expanded for readability):

```json
{
  "sample_name": "sample-001",
  "image": "images/train/sample-001.jpg",
  "input_text": "古籍中的<|extra_0|>字需要恢复",
  "target_text": "<|extra_0|>文",
  "mask_damage_grades": [
    {"token": "<|extra_0|>", "char_index": 4, "grade": "medium"}
  ]
}
```

- `sample_name`, `input_text` and `target_text` are required.
- `image` is required when `data.text_only: false`; the path must be relative
  to `data.root`. The dataset loader does not accept absolute paths.
- `mask_damage_grades` is optional and is used to break down metrics by damage
  level.
- Training reads `train/<train_source>.jsonl`, validation reads `val.jsonl`,
  and inference with `--split test` reads `test.jsonl`.
- `sample_order: shuffle` only shuffles the train set, using `runtime.seed`.
- The repo adds 300 tokens, `<|extra_0|>` … `<|extra_299|>`. Samples with more
  than 300 mask positions trigger a warning and are not recommended.
- The `*-text`, `*-txt` and `*-llm` presets set `text_only: true` and do not
  read images. LLM checkpoints must run text-only.

### Getting the data

Our data is not publicly released. Prepare your own data with the layout and
contract above, and point `data.root` in your shared config to it.

Create a traditional Chinese OCR snapshot for alignment/overfitting:

```bash
uv run python scripts/data/download_traditional_chinese_ocr_synthetic.py \
  --output-root data/traditional-chinese-ocr-synthetic \
  --overfit-output-root data/traditional-chinese-ocr-synthetic-overfit \
  --overfit-samples 100
```

This script materializes `ZihCiLin/traditional-chinese-ocr-synthetic` with an
OCR schema (`prompt`, `target`, `manifest.yaml`), which is **not** the HDR
contract of `src.utils.datasets`. To use it with the current SFT pipeline, you
must convert its fields and layout.

## 3. Checkpoint preparation

| Preset group | Base checkpoint |
| --- | --- |
| `1*.yaml` | `Qwen/Qwen3-VL-2B-Instruct` |
| `2*.yaml` | `Qwen/Qwen3-VL-4B-Instruct` |
| `3*.yaml` | `Qwen/Qwen3-VL-8B-Instruct` |
| `1*-llm.yaml`, `3*-llm.yaml` | `Qwen/Qwen3-1.7B`, `Qwen/Qwen3-8B` |
| `4*.yaml` | `PaddlePaddle/PaddleOCR-VL-1.5` |
| `5*.yaml`, `6*.yaml` | Qwen2.5-VL 1.5B/7B or Qwen2.5 LLM |
| Baseline | Local AutoHDR-Qwen2 |

Download the two checkpoints that have a local recipe:

```bash
just download-checkpoints
```

This produces `checkpoints/Qwen3-VL-2B-Instruct/` and
`checkpoints/PaddleOCR-VL-1.5/`. Presets that point to other model IDs are
downloaded into the Hugging Face cache on first run. The recipe does not
download Qwen3-VL 4B/8B, Qwen/Qwen2.5 LLMs, Qwen2.5-VL, AutoHDR or SikuBERT.

The baselines must be prepared manually:

```text
checkpoints/AutoHDR-Qwen2-1.5B/
checkpoints/AutoHDR-Qwen2-7B/
```

Three kinds of checkpoint:

1. **Base checkpoint**: the original model from Hugging Face or `checkpoints/`.
2. **Best adapter**: saved at the run root, e.g. `.outputs/sft/3C/`; pass this
   root to `--adapter`.
3. **Resume checkpoint**: `.outputs/sft/3C/checkpoint-*`. The pipeline only
   keeps the checkpoint with the highest step.

The entrypoint currently calls `trainer.train()` without passing
`resume_from_checkpoint`, so **resuming is not yet supported**. Do not use
`checkpoint-*` as an inference adapter; code must be added before you can
resume.

Semantic evaluation downloads `SIKU-BERT/sikubert` by default and needs the
vocabulary file `outputs/fphdr_unique_characters.jsonl`.

## 4. Choosing a config

The loader deep-merges the shared YAML first, then the experiment YAML
overrides it. Standard example:

```text
configs/shared_v313.yaml + configs/3c.yaml
```

`3c.yaml` selects Qwen3-VL-8B, `synthetic_aug4`, shuffling and image+text SFT;
`shared_v313.yaml` provides the data root, LoRA, hyperparameters and inference
settings.

> The repo **does not contain** `configs/shared.yaml`, although some
> recipes/CLIs use that name as the default. Always pass a shared config that
> exists.

View the effective config:

```bash
uv run python - <<'PY'
from dataclasses import asdict
from pprint import pprint
from src.config import load_experiment_config

pprint(asdict(load_experiment_config(
    "configs/3c.yaml",
    "configs/shared_v313.yaml",
)))
PY
```

## 5. Training

Smoke mode uses at most 16 train/validation samples and adds a `-smoke` suffix:

```bash
just sft 3c configs/shared_v313.yaml --smoke
```

Full SFT:

```bash
just sft 3c configs/shared_v313.yaml
```

The default output is `.outputs/sft/3C/`: the best adapter is at the root, logs
and validation predictions (if enabled) are inside the run, and the latest
resume checkpoint is in `checkpoint-*`.

Print the parameter/architecture report and exit without training:

```bash
uv run python -m src.finetune.sft_unsloth \
  --config configs/3c.yaml \
  --shared-config configs/shared_v313.yaml \
  --param-report
```

Validation loss of the checkpoint at the effective `model.path`:

```bash
just val-loss configs/3c.yaml configs/shared_v313.yaml
```

`val-loss` does not accept a separate adapter. To evaluate a different path,
create a dedicated config with the appropriate `model.path` and confirm that
the backend can load it.

## 6. Inference

### A single sample from the dataset

```bash
just single-infer \
  3c \
  .outputs/sft/3C \
  sample-001 \
  configs/shared_v313.yaml \
  test \
  .outputs/inference/3C/sample-001.jsonl \
  .outputs/inference/3C/sample-001-debug.json
```

`sample-001` must appear exactly once in the split. If you omit the output, the
default file is `<adapter>/inference/<sample_name>_prediction.jsonl`. The debug
JSON is only written when the prediction is empty.

A single sample outside the dataset:

```bash
uv run python -m src.inference.single_predict \
  --config configs/3c.yaml \
  --shared-config configs/shared_v313.yaml \
  --adapter .outputs/sft/3C \
  --input sample.json \
  --image sample.jpg \
  --output .outputs/inference/3C/manual_prediction.jsonl
```

`sample.json` needs `sample_name`, `input_text` and `target_text`; `--image`
replaces the image field and can be an absolute or relative path.

### A full split

```bash
just infer \
  3c \
  .outputs/sft/3C \
  <WANDB_TRAINING_RUN_ID> \
  configs/shared_v313.yaml \
  test \
  3
```

The arguments are, in order: experiment ID, adapter root, W&B training run ID,
shared config, split and batch size. The output is
`.outputs/sft/3C/inference/test_predictions.jsonl`.

If the split has `target_text`, batch inference runs the evaluator
automatically; for that reason `training_run_id` is required to attach W&B
metadata. It is not a checkpoint path. The direct CLI also supports `--limit`
and `--fail-fast`.

## 7. AutoHDR baselines

```bash
just infer-baseline-15 configs/shared_v313.yaml test 4
just infer-baseline-7 configs/shared_v313.yaml test 4
```

Output:

```text
.outputs/inference/baseline-1.5/test_predictions.jsonl
.outputs/inference/baseline-7/test_predictions.jsonl
```

The recipes use the strings `AutoHDR-Qwen2-1.5B`/`AutoHDR-Qwen2-7B` as
evaluation metadata; these are not guaranteed to be real W&B run IDs.

## 8. Evaluation

### Prediction JSONL

The evaluator needs `input_text`, `target_text` and `prediction_text`:

```bash
just eval-jsonl \
  .outputs/sft/3C/inference/test_predictions.jsonl \
  <WANDB_TRAINING_RUN_ID> \
  3c
```

It writes `<prediction_stem>_eval.log` and
`<prediction_stem>_eval_samples.jsonl`, and also logs the summary and a
per-sample table to the W&B project `hdr-eval`.

### Vocabulary and SikuBERT

```bash
just validate-sikubert-vocab \
  outputs/fphdr_unique_characters.jsonl \
  outputs/fphdr_sikubert_compatibility.json \
  outputs/fphdr_sikubert_compatible_characters.jsonl
```

Semantic evaluation across several models (calling the CLI directly avoids the
input paths hardcoded in the `just` recipe):

```bash
uv run python -m src.evaluation.sikubert_semantic \
  --input \
    outputs/3C-v313_predictions.jsonl \
    outputs/Qwen2-1.5B_predictions.jsonl \
    outputs/Qwen2-7B_predictions.jsonl \
  --vocab outputs/fphdr_unique_characters.jsonl \
  --batch-size 16 \
  --device auto \
  --output outputs/sikubert_semantic_metrics.json \
  --positions-output outputs/sikubert_semantic_positions.jsonl
```

Each input needs `input_text`, `target_text` and `top5_predictions`. The files
must have the same number of lines, the same samples in the same order, and
names that produce distinct labels. The evaluator only compares the cohort of
positions that is valid for every model.

## 9. Grad-CAM

```bash
uv run python -m src.inference.visualize_compare \
  --config configs/3c.yaml \
  --shared-config configs/shared_v313.yaml \
  --adapter .outputs/sft/3C \
  --sample-name sample-001 \
  --split test \
  --output-dir .outputs/visualize/3C/sample-001 \
  --run-scope both
```

Manual mode takes either `--image` with `--label-jsonl`, or `--image` with
`--prompt` and `--groundtruth-text`. You can choose masks/layers with
`--placeholder-indices`, `--middle-placeholder-index`, `--merger-module` and
`--layer-modules`. Do not use visualization with LLM-only checkpoints.

## 10. Architecture report

```bash
just report-qwen3-vl-arch
```

Default output:

```text
.outputs/reports/qwen3_vl_architecture.json
.outputs/reports/qwen3_vl_architecture.md
```

The report reads the config/tokenizer/processor metadata of Qwen3-VL 2B/4B/8B
and does not download model weights. Call the CLI with `--source-mode local` to
use only the local cache.

## 11. Troubleshooting

- **`Shared config not found: configs/shared.yaml`**: pass a file that exists,
  e.g. `configs/shared_v313.yaml`.
- **`SFT split file not found`**: check `data.root`, `train_source` and the
  `train/*.jsonl`, `val.jsonl`, `test.jsonl` layout.
- **Missing images**: for VLMs, `image` must be relative to `data.root` and the
  images must be extracted; for image-free ablations, use `text_only: true`.
- **Cannot download model/dataset**: check your network, permissions and cache,
  and run `uvx hf auth login` if a token is needed.
- **W&B asks you to log in**: run `uv run wandb login`, or disable W&B properly
  in both config locations.
- **CUDA/BF16 errors**: check the driver and the PyTorch CUDA wheel; change the
  precision if your GPU does not support BF16.
- **Out of memory**: reduce batch size, context, image size or model size; keep
  4-bit and gradient checkpointing on during training.
- **Flash Attention errors**: run `just setup` again; you can limit the build
  with `MAX_JOBS=4 just setup`.
- **Adapter fails to load**: use the run root that holds the best adapter, not
  `checkpoint-*`, and make sure the adapter matches the base model/vocabulary.
- **Empty prediction**: single inference with debug output saves the prompt and
  generation diagnostics.

## 12. Legacy PaddleOCR pretraining

`scripts/pretrain-paddleocr-vl-navit.sh` references
`sinovisionencoder.cli.pretrain` and
`configs/pretrain/paddleocr-vl-navit-baseline.yaml`, but neither exists in the
current source tree. The script is therefore **not a supported workflow**.
PaddleOCR-VL currently only has a checkpoint/presets for the shared SFT
pipeline.

## Minimal 3C pipeline

```bash
just setup

just sft 3c configs/shared_v313.yaml --smoke
just sft 3c configs/shared_v313.yaml

just infer 3c .outputs/sft/3C <WANDB_TRAINING_RUN_ID> \
  configs/shared_v313.yaml test 3

just eval-jsonl .outputs/sft/3C/inference/test_predictions.jsonl \
  <WANDB_TRAINING_RUN_ID> 3c
```

Before running, make sure `data/SynthRubV2-Processed` follows the contract,
Qwen3-VL-8B can be downloaded from Hugging Face, and your GPU has enough
resources for the effective config `3c.yaml + shared_v313.yaml`.
