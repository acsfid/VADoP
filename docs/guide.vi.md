# Hướng dẫn sử dụng VADoP

[← README](../README.vi.md)

## Các use case

| Use case | Preset/entrypoint | Kết quả |
| --- | --- | --- |
| SFT từ ảnh và văn bản hỏng | `configs/{1a..6b}.yaml`, `src.finetune.sft_unsloth` | LoRA adapter và resume checkpoint |
| Ablation text-only trên VLM | `configs/*-text.yaml`, `configs/*-txt.yaml` | Adapter không dùng ảnh |
| Ablation LLM-only | `configs/*-llm.yaml` | Adapter cho Qwen/Qwen2.5 LLM |
| Inference một mẫu/cả split | `single_predict`, `batch_predict` | Prediction JSONL |
| Baseline AutoHDR | `baseline-1.5.yaml`, `baseline-7.yaml` | Prediction và metric |
| Validation/evaluation | `val_loss`, `jsonl_eval` | Loss, Top-1/5, CER, mask-token P/R/F1 |
| Semantic evaluation | `sikubert_semantic` | MaxSem@5, MeanSem@5 |
| Grad-CAM | `visualize_compare` | Heatmap và ảnh overlay |
| Báo cáo kiến trúc | `qwen3_vl_architecture` | JSON và Markdown |

Xem công thức metric tại
[`docs/evaluation_metrics.md`](evaluation_metrics.md) và phân tích kiến
trúc tại [`docs/qwen3_vl_architecture.md`](qwen3_vl_architecture.md).

## 1. Setup

### Yêu cầu

- Linux, NVIDIA GPU và driver tương thích với PyTorch CUDA 12.8.
- Python `>=3.10,<3.14` (repo đang ghim `.python-version` là `3.10`).
- `uv`, `just`, Git và `unzip` có trong `PATH`.
- GPU hỗ trợ BF16 nếu giữ `bf16: true`. VRAM cần thiết phụ thuộc model,
  context length, image size và batch size.
- Tài khoản Hugging Face cho tài nguyên giới hạn quyền truy cập; tài khoản
  Weights & Biases nếu bật logging.

```bash
nvidia-smi
python --version
uv --version
just --version
unzip -v

just setup
```

`just setup` chạy `uv sync`, sau đó build/cài riêng
`flash-attn==2.8.3` với `--no-build-isolation --no-deps`. Flash Attention
không nằm trong `pyproject.toml`; một lần `uv sync` exact-sync sau này có
thể gỡ package này. Khi đó hãy chạy lại `just setup`.

Kiểm tra môi trường sau khi cài:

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

Đăng nhập khi cần:

```bash
uvx hf auth login
uv run wandb login
```

Muốn tắt W&B, đặt `logging.wandb.enabled: false` và loại `wandb` khỏi
`training.report_to` trong shared config riêng.

## 2. Chuẩn bị dữ liệu

### Contract HDR

Loader SFT đọc JSONL theo layout sau. Ví dụ xuyên suốt README dùng
`data/SynthRubV2-Processed` từ `configs/shared_v313.yaml`.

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

Chỉ file train được chọn bởi `data.train_source` phải tồn tại. Giá trị hợp
lệ: `origin`, `synthetic`, `synthetic_aug2`, `synthetic_aug4`.

Một dòng JSONL:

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

- `sample_name`, `input_text`, `target_text` là bắt buộc.
- `image` bắt buộc khi `data.text_only: false`; đường dẫn phải tương đối
  tính từ `data.root`. Dataset loader không chấp nhận đường dẫn tuyệt đối.
- `mask_damage_grades` là tùy chọn, dùng cho phân tích metric theo mức hư hại.
- Train đọc `train/<train_source>.jsonl`, validation đọc `val.jsonl`,
  inference `--split test` đọc `test.jsonl`.
- `sample_order: shuffle` chỉ shuffle train set bằng `runtime.seed`.
- Repo thêm 300 token `<|extra_0|>` … `<|extra_299|>`. Sample vượt 300 vị
  trí mask sẽ bị cảnh báo và không được khuyến nghị.
- Preset `*-text`, `*-txt`, `*-llm` đặt `text_only: true`, không đọc
  ảnh. Checkpoint LLM bắt buộc chạy text-only.

### Lấy dữ liệu

Dữ liệu của chúng tôi không được công bố. Hãy chuẩn bị dữ liệu theo layout và
contract ở trên, rồi trỏ `data.root` trong shared config của bạn tới đó.

Tạo snapshot OCR truyền thống cho alignment/overfit:

```bash
uv run python scripts/data/download_traditional_chinese_ocr_synthetic.py \
  --output-root data/traditional-chinese-ocr-synthetic \
  --overfit-output-root data/traditional-chinese-ocr-synthetic-overfit \
  --overfit-samples 100
```

Script này materialize `ZihCiLin/traditional-chinese-ocr-synthetic` với
schema OCR (`prompt`, `target`, `manifest.yaml`), **không phải** contract
HDR của `src.utils.datasets`. Muốn dùng cho SFT hiện tại phải chuyển field và
layout.

## 3. Chuẩn bị checkpoint

| Nhóm preset | Base checkpoint |
| --- | --- |
| `1*.yaml` | `Qwen/Qwen3-VL-2B-Instruct` |
| `2*.yaml` | `Qwen/Qwen3-VL-4B-Instruct` |
| `3*.yaml` | `Qwen/Qwen3-VL-8B-Instruct` |
| `1*-llm.yaml`, `3*-llm.yaml` | `Qwen/Qwen3-1.7B`, `Qwen/Qwen3-8B` |
| `4*.yaml` | `PaddlePaddle/PaddleOCR-VL-1.5` |
| `5*.yaml`, `6*.yaml` | Qwen2.5-VL 1.5B/7B hoặc Qwen2.5 LLM |
| Baseline | AutoHDR-Qwen2 local |

Tải hai checkpoint có recipe local:

```bash
just download-checkpoints
```

Kết quả là `checkpoints/Qwen3-VL-2B-Instruct/` và
`checkpoints/PaddleOCR-VL-1.5/`. Preset trỏ tới model ID khác được Hugging
Face tải vào cache ở lần chạy đầu. Recipe không tải Qwen3-VL 4B/8B,
Qwen/Qwen2.5 LLM, Qwen2.5-VL, AutoHDR hay SikuBERT.

Baseline cần chuẩn bị thủ công:

```text
checkpoints/AutoHDR-Qwen2-1.5B/
checkpoints/AutoHDR-Qwen2-7B/
```

Ba loại checkpoint:

1. **Base checkpoint**: model gốc từ Hugging Face hoặc `checkpoints/`.
2. **Best adapter**: được lưu ở root run, ví dụ `.outputs/sft/3C/`; truyền
   root này vào `--adapter`.
3. **Resume checkpoint**: `.outputs/sft/3C/checkpoint-*`. Pipeline chỉ giữ
   checkpoint có step lớn nhất.

Entrypoint hiện gọi `trainer.train()` mà không truyền
`resume_from_checkpoint`, nên **chưa hỗ trợ resume**. Không dùng
`checkpoint-*` làm adapter inference; cần bổ sung mã trước khi resume.

Semantic evaluation mặc định tải `SIKU-BERT/sikubert` và cần vocabulary
`outputs/fphdr_unique_characters.jsonl`.

## 4. Chọn config

Loader deep-merge shared YAML trước, rồi experiment YAML override. Ví dụ chuẩn:

```text
configs/shared_v313.yaml + configs/3c.yaml
```

`3c.yaml` chọn Qwen3-VL-8B, `synthetic_aug4`, shuffle và image+text SFT;
`shared_v313.yaml` cung cấp root dữ liệu, LoRA, hyperparameter và inference.

> Repo **không có** `configs/shared.yaml`, dù một số recipe/CLI dùng tên này
> làm mặc định. Luôn truyền một shared config có thật.

Xem effective config:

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

## 5. Huấn luyện

Smoke mode dùng tối đa 16 mẫu train/validation và hậu tố `-smoke`:

```bash
just sft 3c configs/shared_v313.yaml --smoke
```

Full SFT:

```bash
just sft 3c configs/shared_v313.yaml
```

Output mặc định là `.outputs/sft/3C/`: best adapter nằm ở root, log và
validation prediction (nếu bật) nằm trong run, resume checkpoint mới nhất nằm
ở `checkpoint-*`.

In parameter/architecture report rồi thoát, không train:

```bash
uv run python -m src.finetune.sft_unsloth \
  --config configs/3c.yaml \
  --shared-config configs/shared_v313.yaml \
  --param-report
```

Validation loss của checkpoint tại effective `model.path`:

```bash
just val-loss configs/3c.yaml configs/shared_v313.yaml
```

`val-loss` không nhận adapter riêng. Nếu cần đánh giá một đường dẫn khác,
hãy tạo config riêng với `model.path` phù hợp và xác nhận backend load được.

## 6. Inference

### Một sample trong dataset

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

`sample-001` phải xuất hiện đúng một lần trong split. Nếu bỏ output, file
mặc định là `<adapter>/inference/<sample_name>_prediction.jsonl`. Debug JSON
chỉ được ghi khi prediction rỗng.

Một sample ngoài dataset:

```bash
uv run python -m src.inference.single_predict \
  --config configs/3c.yaml \
  --shared-config configs/shared_v313.yaml \
  --adapter .outputs/sft/3C \
  --input sample.json \
  --image sample.jpg \
  --output .outputs/inference/3C/manual_prediction.jsonl
```

`sample.json` cần `sample_name`, `input_text`, `target_text`;
`--image` thay field ảnh và có thể là đường dẫn tuyệt đối hoặc tương đối.

### Cả split

```bash
just infer \
  3c \
  .outputs/sft/3C \
  <WANDB_TRAINING_RUN_ID> \
  configs/shared_v313.yaml \
  test \
  3
```

Tham số lần lượt là experiment ID, adapter root, W&B training run ID, shared
config, split và batch size. Output là
`.outputs/sft/3C/inference/test_predictions.jsonl`.

Nếu split có `target_text`, batch inference tự chạy evaluator; vì vậy
`training_run_id` bắt buộc để gắn metadata W&B, không phải đường dẫn
checkpoint. CLI trực tiếp còn hỗ trợ `--limit` và `--fail-fast`.

## 7. Baseline AutoHDR

```bash
just infer-baseline-15 configs/shared_v313.yaml test 4
just infer-baseline-7 configs/shared_v313.yaml test 4
```

Output:

```text
.outputs/inference/baseline-1.5/test_predictions.jsonl
.outputs/inference/baseline-7/test_predictions.jsonl
```

Recipe dùng chuỗi `AutoHDR-Qwen2-1.5B`/`AutoHDR-Qwen2-7B` làm evaluation
metadata, không bảo đảm đó là W&B run ID thực.

## 8. Evaluation

### Prediction JSONL

Evaluator cần `input_text`, `target_text`, `prediction_text`:

```bash
just eval-jsonl \
  .outputs/sft/3C/inference/test_predictions.jsonl \
  <WANDB_TRAINING_RUN_ID> \
  3c
```

Nó ghi `<prediction_stem>_eval.log`,
`<prediction_stem>_eval_samples.jsonl`, đồng thời log summary và bảng
per-sample lên W&B project `hdr-eval`.

### Vocabulary và SikuBERT

```bash
just validate-sikubert-vocab \
  outputs/fphdr_unique_characters.jsonl \
  outputs/fphdr_sikubert_compatibility.json \
  outputs/fphdr_sikubert_compatible_characters.jsonl
```

Semantic evaluation nhiều model (CLI trực tiếp tránh các input path được ghim
trong recipe `just`):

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

Mỗi input cần `input_text`, `target_text`, `top5_predictions`. Các file
phải cùng số dòng, cùng sample/thứ tự và có tên tạo label khác nhau. Evaluator
chỉ so sánh cohort vị trí hợp lệ chung cho mọi model.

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

Manual mode nhận `--image` cùng `--label-jsonl`, hoặc `--image` cùng
`--prompt` và `--groundtruth-text`. Có thể chọn mask/layer qua
`--placeholder-indices`, `--middle-placeholder-index`, `--merger-module`
và `--layer-modules`. Không dùng visualization cho LLM-only checkpoint.

## 10. Báo cáo kiến trúc

```bash
just report-qwen3-vl-arch
```

Output mặc định:

```text
.outputs/reports/qwen3_vl_architecture.json
.outputs/reports/qwen3_vl_architecture.md
```

Report đọc metadata config/tokenizer/processor của Qwen3-VL 2B/4B/8B, không
tải model weights. Gọi CLI với `--source-mode local` để chỉ dùng cache local.

## 11. Troubleshooting

- **`Shared config not found: configs/shared.yaml`**: truyền file có thật,
  ví dụ `configs/shared_v313.yaml`.
- **`SFT split file not found`**: kiểm tra `data.root`, `train_source` và
  layout `train/*.jsonl`, `val.jsonl`, `test.jsonl`.
- **Thiếu ảnh**: với VLM, `image` phải tương đối so với `data.root` và ảnh
  phải được giải nén; với ablation không ảnh, dùng `text_only: true`.
- **Không tải được model/dataset**: kiểm tra mạng, quyền, cache và chạy
  `uvx hf auth login` nếu cần token.
- **W&B yêu cầu đăng nhập**: chạy `uv run wandb login` hoặc tắt W&B đúng cả
  hai vị trí config.
- **CUDA/BF16 lỗi**: kiểm tra driver, wheel PyTorch CUDA; đổi precision nếu GPU
  không hỗ trợ BF16.
- **Out of memory**: giảm batch size, context, image size hoặc model; giữ
  4-bit và gradient checkpointing khi train.
- **Flash Attention lỗi**: chạy lại `just setup`; có thể giới hạn build bằng
  `MAX_JOBS=4 just setup`.
- **Adapter không load**: dùng run root chứa best adapter, không dùng
  `checkpoint-*`, và bảo đảm adapter khớp base model/vocabulary.
- **Prediction rỗng**: single inference với debug output sẽ lưu prompt và
  generation diagnostics.

## 12. PaddleOCR pretrain legacy

`scripts/pretrain-paddleocr-vl-navit.sh` tham chiếu
`sinovisionencoder.cli.pretrain` và
`configs/pretrain/paddleocr-vl-navit-baseline.yaml`, nhưng cả hai không tồn
tại trong cây mã hiện tại. Vì vậy script **không phải workflow được hỗ trợ**.
PaddleOCR-VL hiện chỉ có checkpoint/preset cho pipeline SFT chung.

## Pipeline 3C tối thiểu

```bash
just setup

just sft 3c configs/shared_v313.yaml --smoke
just sft 3c configs/shared_v313.yaml

just infer 3c .outputs/sft/3C <WANDB_TRAINING_RUN_ID> \
  configs/shared_v313.yaml test 3

just eval-jsonl .outputs/sft/3C/inference/test_predictions.jsonl \
  <WANDB_TRAINING_RUN_ID> 3c
```

Trước khi chạy, bảo đảm `data/SynthRubV2-Processed` đúng contract,
Qwen3-VL-8B tải được từ Hugging Face và GPU đủ tài nguyên cho effective config
`3c.yaml + shared_v313.yaml`.
