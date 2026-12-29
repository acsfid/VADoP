# Training VLM với config 3C

> Tài liệu slide-ready cho summer camp — đối tượng chính: sinh viên năm 1–3  
> Pipeline: **setup → data → QLoRA/SFT → checkpoint → inference → evaluation**

---

## 0. Sau buổi này, sinh viên cần hiểu gì?

- Một VLM nhận đồng thời **ảnh** và **text**, sau đó sinh ra text.
- Supervised Fine-Tuning (SFT) dạy mô hình bắt chước câu trả lời chuẩn.
- QLoRA giữ mô hình nền ở 4-bit và chỉ học một lượng nhỏ tham số adapter.
- Data collator biến từng sample thành tensor và quyết định token nào được tính loss.
- Training loss thấp chưa đủ: cần chạy inference trên test set và đo metric.

> **Thông điệp chính:** training không chỉ là gọi `trainer.train()`. Phần khó
> thường nằm ở môi trường, định dạng dữ liệu, masking loss và đánh giá đúng.

---

## 1. Bức tranh tổng thể

```text
synthetic_aug4.jsonl + images/
              │
              ▼
      SftRecord / kiểm tra ảnh
              │
              ▼
system + user(image, text) + assistant(target)
              │
              ▼
 processor + UnslothVisionDataCollator
              │
              ▼
 Qwen3-VL-8B + 4-bit QLoRA
              │
              ▼
       SFTTrainer / eval_loss
              │
              ▼
     best LoRA adapter (.outputs/sft/3C)
              │
              ▼
 deterministic inference → test_predictions.jsonl
              │
              ▼
     Top-1 / Top-5 / CER / Mask-token F1
```

### Bốn khối cần nhớ

| Khối | Vai trò |
|---|---|
| Vision encoder | Chuyển ảnh tài liệu thành đặc trưng thị giác |
| Language model | Kết hợp đặc trưng ảnh, prompt và sinh câu trả lời |
| LoRA adapter | Ma trận nhỏ được học thay vì cập nhật toàn bộ mô hình |
| SFT | So sánh câu trả lời mô hình với `target_text` và tối ưu loss |

Trong config 3C, LoRA được gắn vào cả phần vision lẫn language. Đây vẫn là
parameter-efficient fine-tuning: ta không cập nhật toàn bộ trọng số 8B.

---

## 2. Config 3C thực sự là gì?

Repo không đọc riêng `3c.yaml`. Loader **deep-merge** shared config trước, sau đó
để `3c.yaml` override các giá trị trùng nhau.

```python
# Pseudo-code
effective_config = deep_merge(
    read_yaml("configs/shared_v313.yaml"),
    read_yaml("configs/3c.yaml"),
)

# Code thật trong repo
from dataclasses import asdict
from src.config import load_experiment_config

config = load_experiment_config(
    "configs/3c.yaml",
    "configs/shared_v313.yaml",
)
print(asdict(config))

# configs/3c.yaml thắng shared_v313.yaml ở các giá trị:
# model.path          = "Qwen/Qwen3-VL-8B-Instruct"  # shared là 2B local
# num_train_epochs    = 1                            # shared là 4
# train_source        = "synthetic_aug4"
# sample_order        = "shuffle"
# text_only           = False
```

### Effective config quan trọng

| Nhóm | Giá trị effective | Ý nghĩa |
|---|---:|---|
| Base model | `Qwen/Qwen3-VL-8B-Instruct` | Tải từ Hugging Face hoặc cache |
| Context | `32768` token | Trần sequence; càng dài càng tốn VRAM |
| Image size | `1024` | Ảnh lớn tạo nhiều visual token hơn |
| Quantization | 4-bit khi train | QLoRA giảm bộ nhớ model nền |
| LoRA | `r=64`, `alpha=64` | Dung lượng và scale của adapter |
| LoRA targets | `all-linear` | Gắn LoRA vào các linear layer được hỗ trợ |
| Trainable areas | vision + language + attention + MLP | Fine-tune cả hai modality |
| Epoch | `1` | `3c.yaml` override shared config |
| Batch / GPU | `1` | Mỗi GPU xử lý một sample mỗi optimizer step |
| Gradient accumulation | `1` | Effective batch trên một GPU vẫn là 1 |
| Learning rate | `1e-4` | Đi cùng cosine schedule |
| Precision | BF16 | Cần GPU hỗ trợ BF16 |
| Optimizer | `adamw_8bit` | Giảm bộ nhớ optimizer |
| Checkpointing | `unsloth` | Đổi compute lấy VRAM |
| Evaluation | mỗi `0.0625` tổng số step | Xấp xỉ 16 lần/epoch |
| Best model | nhỏ nhất `eval_loss` | `greater_is_better: false` |

### Vì sao save cả `embed_tokens` và `lm_head`?

Pipeline thêm 300 token mới: `<|extra_0|>` đến `<|extra_299|>`.

- `embed_tokens` phải học cách biểu diễn các token mới ở đầu vào.
- `lm_head` phải học cách sinh các token mới ở đầu ra.
- Nếu chỉ lưu LoRA nhưng bỏ hai endpoint này, adapter có thể mất phần trọng số
  liên quan đến vocabulary mới.
- Repo cũng tắt `tie_word_embeddings` khi cần để tránh lỗi khi lưu hai endpoint.

**Code liên quan:** `src/config/loader.py`, `src/config/schema.py`,
`src/utils/masking.py`, `src/finetune/sft_unsloth.py`.

---

## Bước 1 — Kiểm tra máy trước khi cài

**Mục tiêu:** xác nhận Linux, NVIDIA driver, Python, PyTorch, CUDA runtime và
BF16 trước khi mất thời gian compile.

```bash
# 1) GPU/driver và VRAM
nvidia-smi

# 2) Repo hỗ trợ Python >=3.10,<3.14; môi trường lock hiện dùng Torch CUDA 12.8
python --version
uv --version

# 3) Sau uv sync, kiểm tra PyTorch nhìn thấy GPU
uv run python - <<'PY'
import torch

print("torch:", torch.__version__)
print("torch CUDA runtime:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("compute capability:", torch.cuda.get_device_capability(0))
    print("BF16 supported:", torch.cuda.is_bf16_supported())
PY
```

**Điểm nói trên slide**

- `nvidia-smi` báo CUDA của **driver**; `torch.version.cuda` là CUDA runtime mà
  wheel PyTorch được build cùng. Hai con số không bắt buộc giống hệt nhau.
- Config 3C nhắm tới một NVIDIA GPU khoảng 24 GB, nhưng đây không phải cam kết
  8B + context 32K + ảnh 1024 luôn vừa mọi GPU.
- Nếu `torch.cuda.is_available()` là `False`, không nên chạy training tiếp.

---

## Bước 2 — Setup nhanh bằng `uv` và Flash Attention

**Mục tiêu:** tạo môi trường tái lập từ `uv.lock`, rồi cài extension cần build
cùng đúng phiên bản PyTorch trong môi trường đó.

```bash
# Pseudo-code: sync môi trường trước, compile extension sau
uv sync
uv pip install flash-attn==2.8.3 \
  --no-build-isolation --no-deps --force-reinstall

# Repo đã đóng gói hai lệnh trên:
just setup

# Sanity check
uv run python - <<'PY'
import torch
import unsloth
import transformers
import trl
import flash_attn

print("torch:", torch.__version__, "CUDA:", torch.version.cuda)
print("transformers:", transformers.__version__)
print("trl:", trl.__version__)
print("unsloth:", getattr(unsloth, "__version__", "unknown"))
print("flash_attn:", flash_attn.__version__)
PY
```

**Vì sao dùng `uv`?**

- `pyproject.toml` mô tả dependency; `uv.lock` khóa phiên bản đã resolve.
- `uv sync` tạo/cập nhật `.venv` nhanh và đồng bộ với lockfile.
- `uv run ...` chạy lệnh trong đúng project environment.

**Cạm bẫy quan trọng**

- `flash-attn` không nằm trong `pyproject.toml`; nó được `just setup` cài riêng.
- `uv sync` mặc định exact-sync và có thể gỡ package ngoài lockfile. Nếu chạy
  lại `uv sync`, hãy chạy lại bước cài Flash Attention sau đó.
- `--no-build-isolation` cho phép Flash Attention build với chính PyTorch đang
  có trong `.venv`; bỏ flag này dễ dẫn tới build/runtime mismatch.
- Nếu compile làm đầy RAM: thử
  `MAX_JOBS=4 uv pip install flash-attn==2.8.3 --no-build-isolation --no-deps`.

---

## Bước 3 — Chuẩn bị dataset đúng contract

**Mục tiêu:** mỗi dòng JSONL phải đủ thông tin cho một bài toán
`ảnh + văn bản hỏng → văn bản phục hồi`.

```python
# Layout mà config 3C mong đợi
# data/SynthRubV2-Processed/
# ├── train/
# │   └── synthetic_aug4.jsonl
# ├── val.jsonl
# ├── test.jsonl
# └── images/
#     ├── train/sample-001.jpg
#     ├── val/sample-101.jpg
#     └── test/sample-201.jpg

# Một dòng JSONL minh họa
row = {
    "sample_name": "sample-001",
    "image": "images/train/sample-001.jpg",  # relative to data.root
    "input_text": "古籍中的<|extra_0|>字需要恢复",
    "target_text": "<|extra_0|>文",
    "mask_damage_grades": [                 # optional
        {"token": "<|extra_0|>", "char_index": 4, "grade": "medium"}
    ],
}

# Code thật: parse required fields, shuffle train và kiểm tra ảnh
records = load_sft_records(config, config.data.train_split)
preflight_sft_images(config, records)
```

**Contract bắt buộc**

- Required: `sample_name`, `input_text`, `target_text`.
- Với VLM (`text_only: false`), `image` phải trỏ tới file tồn tại.
- Đường dẫn ảnh phải **relative** so với `data.root`; absolute path bị từ chối.
- Train đọc `train/synthetic_aug4.jsonl`; val/test nằm trực tiếp ở root.
- Train được shuffle reproducibly bằng seed `3407`.
- Có tối đa 300 masking token đã đăng ký. Repo warning nếu một sample có hơn
  300 masked positions; dữ liệu đó cần được sửa hoặc chia nhỏ.

**Code liên quan:** `src/utils/datasets.py`.

---

## Bước 4 — Biến một record thành hội thoại đa phương thức

**Mục tiêu:** đưa dữ liệu về chat format mà Qwen3-VL hiểu được.

```python
# Pseudo-code gần với record_to_messages() trong repo
sample = {
    "sample_name": record.sample_name,
    "messages": [
        {
            "role": "system",
            "content": [{
                "type": "text",
                "text": "请帮助恢复古籍中缺失的字。",
            }],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": "data/SynthRubV2-Processed/"
                             "images/train/sample-001.jpg",
                },
                {"type": "text", "text": record.input_text},
            ],
        },
        {
            "role": "assistant",
            "content": [{"type": "text", "text": record.target_text}],
        },
    ],
}

# Code thật
train_dataset = build_sft_dataset(config, config.data.train_split)
val_dataset = build_sft_dataset(config, config.data.val_split)
```

**Cách đọc sample**

- `system`: mô tả nhiệm vụ phục hồi văn bản cổ.
- `user`: ảnh đứng trước text hỏng.
- `assistant`: ground truth mà mô hình phải học sinh ra.
- Khi inference, message `assistant` bị bỏ đi và chat template thêm generation
  prompt để mô hình tự sinh câu trả lời.

**Code liên quan:** `record_to_messages()` trong `src/utils/datasets.py` và
`build_inference_messages()` trong `src/inference/core.py`.

---

## Bước 5 — Load VLM 4-bit và gắn LoRA

**Mục tiêu:** giữ base model 8B ở 4-bit, thêm vocabulary cho mask token và chỉ
học adapter cùng các vocabulary endpoint cần thiết.

```python
from unsloth import FastVisionModel

# 1) Load base VLM cho QLoRA
model, processor = FastVisionModel.from_pretrained(
    model_name="Qwen/Qwen3-VL-8B-Instruct",
    max_seq_length=32768,
    load_in_4bit=True,
    load_in_8bit=False,
    full_finetuning=False,
)

# 2) Thêm <|extra_0|> ... <|extra_299|>
tokenizer = getattr(processor, "tokenizer", processor)
added = tokenizer.add_special_tokens({
    "additional_special_tokens": [
        f"<|extra_{i}|>" for i in range(300)
    ]
})
if added:
    model.resize_token_embeddings(len(tokenizer))

# 3) Gắn LoRA
model = FastVisionModel.get_peft_model(
    model,
    r=64,
    lora_alpha=64,
    lora_dropout=0.0,
    target_modules="all-linear",
    modules_to_save=["embed_tokens", "lm_head"],
    finetune_vision_layers=True,
    finetune_language_layers=True,
    finetune_attention_modules=True,
    finetune_mlp_modules=True,
    random_state=3407,
)
FastVisionModel.for_training(model)
```

### QLoRA khác full fine-tuning thế nào?

| Full fine-tuning | QLoRA trong 3C |
|---|---|
| Cập nhật gần như toàn bộ model | Base model quantize 4-bit và phần lớn bị freeze |
| Tốn nhiều VRAM optimizer/gradient | Chủ yếu giữ gradient cho adapter |
| Checkpoint rất lớn | Adapter nhỏ hơn đáng kể |
| Có thể linh hoạt hơn | Phù hợp demo và GPU giới hạn hơn |

**Lưu ý:** 4-bit chủ yếu giảm bộ nhớ trọng số base model. Activation từ ảnh
1024 và sequence dài vẫn có thể gây OOM.

**Code thật:** `_load_unsloth_model()` trong
`src/finetune/sft_unsloth.py`.

---

## Bước 6 — Collator và response-only loss

**Mục tiêu:** tokenize theo batch, xử lý ảnh và đặt label `-100` cho token không
nên tham gia loss.

```python
from unsloth.trainer import UnslothVisionDataCollator

collator = UnslothVisionDataCollator(
    model,
    processor,
    max_seq_length=32768,
    resize=1024,
    train_on_responses_only=True,
    # Fallback cho một số version:
    instruction_part="<|im_start|>user\n",
    response_part="<|im_start|>assistant\n",
)

# Ý tưởng masking label
input_ids = [SYSTEM, IMAGE, USER, ASSISTANT, ANSWER]
labels    = [  -100,  -100, -100,      -100,  ANSWER]
# Cross-entropy bỏ qua label=-100:
loss = CE(logits_at_answer_positions, answer_token_ids)
```

**Tại sao không train trên toàn prompt?**

- Ta muốn mô hình học **trả lời**, không học dự đoán lại system prompt hay câu
  hỏi của user.
- Token ảnh và padding cũng không phải target text.
- Nếu masking sai, loss vẫn có thể giảm nhưng mô hình đang học nhầm nhiệm vụ.

Repo kiểm tra signature của collator ở runtime để tương thích nhiều phiên bản
Unsloth. Không nên copy cứng mọi keyword sang một version khác mà chưa kiểm tra.

**Code thật:** `build_unsloth_vision_collator()` trong
`src/utils/collators.py`.

---

## Bước 7 — Trainer, validation và best checkpoint

**Mục tiêu:** cấu hình vòng lặp SFT, theo dõi W&B và giữ adapter có
`eval_loss` tốt nhất.

```python
from trl import SFTConfig, SFTTrainer

args = SFTConfig(
    output_dir=".outputs/sft/3C",
    num_train_epochs=1,
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=1,
    learning_rate=1e-4,
    weight_decay=0.01,
    lr_scheduler_type="cosine",
    warmup_ratio=0.01,
    bf16=True,
    gradient_checkpointing="unsloth",
    optim="adamw_8bit",
    eval_strategy="steps",
    eval_steps=0.0625,
    save_strategy="best",
    save_total_limit=1,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    remove_unused_columns=False,
    dataset_kwargs={"skip_prepare_dataset": True},
    dataloader_num_workers=16,
    report_to=["wandb"],
    run_name="3C",
)

trainer = SFTTrainer(
    model=model,
    processing_class=processor,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    data_collator=collator,
    args=args,
)
trainer.train()
trainer.save_model(".outputs/sft/3C")
```

### Training paradigm

1. Forward: ảnh + prompt + target đi qua model.
2. Loss: chỉ assistant response được tính cross-entropy.
3. Backward: gradient đi vào LoRA và các module được save/train.
4. Optimizer step: AdamW 8-bit cập nhật tham số trainable.
5. Evaluation: đo `eval_loss` định kỳ trên validation set.
6. Selection: load checkpoint có `eval_loss` nhỏ nhất.
7. Save: best adapter nằm ở root `.outputs/sft/3C`; repo chỉ giữ checkpoint
   resume mới nhất trong các thư mục `checkpoint-*`.

`run_validation_metrics` và `run_final_validation` đều đang `false` trong
v313, nên training mặc định chỉ evaluation bằng loss; inference metric đầy đủ
được thực hiện ở các bước sau.

**Code thật:** `_build_sft_config()`, `_build_trainer()` và `run()` trong
`src/finetune/sft_unsloth.py`.

---

## Bước 8 — Smoke test trước, full run sau

**Mục tiêu:** bắt lỗi data/model/memory trong 16 sample trước khi tốn hàng giờ.

```bash
# W&B cần API key nếu logging đang bật
uv run wandb login

# 1) Smoke: lấy tối đa 16 train + 16 val sample,
#    run name/output tự thêm hậu tố "-smoke"
just sft 3c configs/shared_v313.yaml --smoke

# 2) Chỉ chạy full khi smoke pass và loss hữu hạn
just sft 3c configs/shared_v313.yaml

# Tương đương entrypoint Python
WANDB_CONSOLE=wrap uv run python -m src.finetune.sft_unsloth \
  --config configs/3c.yaml \
  --shared-config configs/shared_v313.yaml
```

### Checklist trước full run

- Log render đúng một chat-template sample.
- Số train/val record hợp lý; không báo thiếu ảnh.
- Có trainable LoRA parameters.
- Loss là số hữu hạn, không phải `nan`/`inf`.
- VRAM chưa sát trần; GPU utilization có hoạt động.
- W&B nhận đúng project `hdr-vlm-v3`, run `3C`.
- Output chính là `.outputs/sft/3C`.

> Không dùng `just sft 3c` trần: repo hiện không có
> `configs/shared.yaml`, mặc dù recipe vẫn để đường dẫn đó làm default.

---

## Bước 9 — Load adapter và chạy deterministic inference

**Mục tiêu:** ghép base model với best adapter, bỏ ground truth khỏi prompt,
sinh prediction và ghi kết quả theo từng dòng để không mất toàn bộ tiến độ.

```bash
# training_run_id là W&B run ID của bước training, không phải display name.
# batch_predict sẽ tự evaluate nếu test JSONL có target_text.
just infer \
  3c \
  .outputs/sft/3C \
  <WANDB_TRAINING_RUN_ID> \
  configs/shared_v313.yaml \
  test \
  3

# Pseudo-code bên trong
# backend = QwenUnslothInferenceBackend.from_pretrained(
#     effective_config,
#     adapter_path=".outputs/sft/3C",
# )
# generation = {
#     "max_new_tokens": 768,
#     "num_beams": 1,
#     "do_sample": False,
#     "use_cache": True,
# }
# for batch in test_records:
#     prediction = backend.predict_batch(batch, generation)
#     append_jsonl(prediction)  # flush sau mỗi record
```

Output mặc định là
`.outputs/sft/3C/inference/test_predictions.jsonl`.

Mỗi row chứa input, target, prediction, model/adapter path, generation config
và running metrics.

### Hai lưu ý về VRAM

- Training dùng base model 4-bit, nhưng inference trong `shared_v313.yaml` đặt
  `load_in_4bit: false`, `dtype: bf16`. Inference vì vậy có thể tốn VRAM hơn.
- Nếu batch inference gặp CUDA OOM với batch lớn hơn 1, code tự xóa cache, chia
  đôi batch size và retry từ sample hiện tại. Nếu batch 1 vẫn OOM, record lỗi
  được ghi và pipeline tiếp tục, trừ khi bật `--fail-fast`.

**Code thật:** `src/inference/batch_predict.py`,
`src/inference/qwen_unsloth.py`, `run_records_inference()` trong
`src/inference/core.py`.

---

## Bước 10 — Evaluation: model tốt nghĩa là gì?

**Mục tiêu:** tách “sinh được text” khỏi “phục hồi đúng ký tự”.

```python
# Pseudo-code cho evaluation
rows = load_jsonl("test_predictions.jsonl")

for row in rows:
    top1 = correct_first_candidate(row["target_text"],
                                   row["prediction_text"])
    top5 = target_char_in_five_candidates(row["target_text"],
                                          row["top5_predictions"])
    cer = levenshtein_distance(
        tokenize(row["prediction_text"]),
        tokenize(row["target_text"]),
    ) / number_of_target_units
    mask_f1 = f1_of_predicted_vs_target_mask_tokens(row)

summary = micro_and_macro_average(all_sample_metrics)

# Có thể evaluate lại file đã sinh:
# just eval-jsonl <predictions> <training_run_id> <exp_id>
# Ví dụ:
# just eval-jsonl \
#   .outputs/sft/3C/inference/test_predictions.jsonl \
#   <WANDB_TRAINING_RUN_ID> \
#   3c
```

| Metric | Câu hỏi metric trả lời | Tốt hơn khi |
|---|---|---|
| Top-1 accuracy | Ký tự đứng đầu có đúng không? | Cao hơn |
| Top-5 accuracy | Ký tự đúng có nằm trong 5 candidate không? | Cao hơn |
| CER | Cần bao nhiêu phép sửa ký tự để thành ground truth? | Thấp hơn |
| Mask precision | Mask model sinh ra có đúng vị trí không? | Cao hơn |
| Mask recall | Model có tìm đủ mask cần phục hồi không? | Cao hơn |
| Mask-token F1 | Cân bằng precision và recall | Cao hơn |

Repo báo cả macro và micro accuracy, metric theo mức hư hại
`light/medium/severe`, cùng biến thể `full`. Công thức chi tiết nằm trong
`docs/evaluation_metrics.md`.

**Code thật:** `src/evaluation/metrics.py` và
`src/evaluation/jsonl_eval.py`.

---

# Troubleshooting cho summer camp

## Checklist chẩn đoán theo thứ tự

1. **Command/config:** có truyền `configs/shared_v313.yaml` không?
2. **Python environment:** command có chạy qua `uv run` không?
3. **GPU:** `torch.cuda.is_available()` và BF16 có đúng không?
4. **Version:** Torch/CUDA/Flash Attention/Unsloth có cùng environment không?
5. **Data:** JSONL path, required key và image path có đúng không?
6. **Một sample:** chat template render có đúng role/image/target không?
7. **Smoke:** 16 sample có chạy qua forward, eval và save không?
8. **Memory:** OOM xảy ra khi load model, forward, eval hay inference?
9. **Full run:** chỉ chạy sau khi các bước trên pass.

---

## Bảng lỗi thường gặp

| Triệu chứng | Mức độ | Nguyên nhân thường gặp | Cách xử lý đầu tiên |
|---|---|---|---|
| `Shared config not found: configs/shared.yaml` | Phải dừng | Bỏ quên positional shared config | Truyền `configs/shared_v313.yaml` |
| `torch.cuda.is_available() == False` | Phải dừng | Torch CPU, driver hoặc GPU binding | Kiểm tra `nvidia-smi`, `uv.lock`, `CUDA_VISIBLE_DEVICES` |
| `CUDA_HOME is not set` khi cài Flash Attention | Phải dừng | Không có CUDA toolkit/`nvcc` để build | Kiểm tra `nvcc -V`, module CUDA và `CUDA_HOME` |
| `undefined symbol` khi import `flash_attn` | Phải dừng | Wheel/extension build lệch Torch/CUDA/ABI | Reinstall sau `uv sync` với `--no-build-isolation` |
| Compile Flash Attention bị kill | Phải dừng | Ninja dùng quá nhiều RAM | Đặt `MAX_JOBS=4` hoặc thấp hơn |
| Unsloth báo model/keyword không hỗ trợ | Phải dừng | Unsloth–TRL–Transformers lệch version | Quay về `uv.lock`; in toàn bộ version trước khi update |
| `Image not found for sample ...` | Phải dừng | Sai layout hoặc path trong JSONL | Dùng path relative như `images/train/x.jpg` |
| `Missing required key ...` | Phải dừng | JSONL thiếu `sample_name/input_text/target_text` | Validate JSONL trước training |
| Warning vượt 300 masked positions | Cần sửa data | Vocabulary chỉ thêm 300 mask token | Chia sample/giảm mask; không bỏ qua khi token index vượt budget |
| CUDA OOM khi train | Phải điều chỉnh | 8B, 32K, ảnh 1024 hoặc eval activation | Giảm context/ảnh; smoke lại; cân nhắc checkpoint/model nhỏ hơn |
| CUDA OOM khi inference | Có auto-retry một phần | v313 inference BF16, batch 3 | Hạ batch xuống 1 hoặc bật inference 4-bit có chủ đích |
| Host RAM cao / worker crash | Phải điều chỉnh | `dataloader_num_workers=16` | Thử 8, 4, rồi 0; worker 0 sẽ tắt persistent/prefetch |
| `bf16` lỗi hoặc loss bất thường | Phải điều chỉnh | GPU không hỗ trợ BF16 tốt | Xác nhận BF16; dùng FP16 chỉ sau khi sửa config nhất quán |
| W&B yêu cầu login | Có thể xử lý | Chưa có API key | `uv run wandb login` hoặc tắt W&B có chủ đích |
| Loss giảm nhưng output rác/lặp | Phải điều tra | Sai chat template hoặc loss tính cả prompt | In rendered template; xác nhận response-only labels |
| Inference chạy nhưng adapter không có tác dụng | Phải dừng | Sai adapter root hoặc vocabulary mismatch | Dùng `.outputs/sft/3C`, kiểm tra adapter và modules-to-save |

---

## Khi OOM: chỉnh tham số nào trước?

| Thứ tự | Thay đổi | Đánh đổi |
|---:|---|---|
| 1 | Smoke test và inference batch `3 → 1` | Chậm hơn, ít ảnh hưởng chất lượng |
| 2 | `image_size: 1024 → 768/512` | Mất chi tiết thị giác |
| 3 | `max_seq_length: 32768 → 16384/8192` | Không chứa được sample quá dài |
| 4 | Giảm `dataloader_num_workers` | Giảm RAM/CPU pressure, có thể chậm data loading |
| 5 | Dùng inference 4-bit | Giảm VRAM, có thể thay đổi nhẹ kết quả |
| 6 | Chuyển từ model 8B sang model nhỏ hơn | Giảm năng lực mô hình; không còn đúng config 3C |

Batch train đã là 1 nên không thể giảm tiếp. Tăng
`gradient_accumulation_steps` chỉ dùng để mô phỏng effective batch lớn hơn; nó
không giải quyết activation OOM của một sample quá lớn.

---

# Appendix A — Cheat sheet

```bash
# Setup
just setup

# Verify effective config
uv run python - <<'PY'
from dataclasses import asdict
from pprint import pprint
from src.config import load_experiment_config

pprint(asdict(load_experiment_config(
    "configs/3c.yaml",
    "configs/shared_v313.yaml",
)))
PY

# Smoke → train
just sft 3c configs/shared_v313.yaml --smoke
just sft 3c configs/shared_v313.yaml

# Infer + automatic eval
just infer 3c .outputs/sft/3C <WANDB_RUN_ID> \
  configs/shared_v313.yaml test 3

# Re-evaluate an existing prediction file
just eval-jsonl \
  .outputs/sft/3C/inference/test_predictions.jsonl \
  <WANDB_RUN_ID> \
  3c
```

---

# Appendix B — Map từ slide tới code

| Nội dung | File/symbol chính |
|---|---|
| Merge YAML config | `src/config/loader.py` |
| Typed defaults | `src/config/schema.py` |
| Load JSONL, resolve image, build messages | `src/utils/datasets.py` |
| 300 masking tokens | `src/utils/masking.py` |
| Vision collator | `src/utils/collators.py` |
| Model + LoRA + trainer | `src/finetune/sft_unsloth.py` |
| Load adapter và generate | `src/inference/qwen_unsloth.py` |
| Batch/OOM fallback/JSONL | `src/inference/core.py` |
| Evaluation CLI | `src/evaluation/jsonl_eval.py` |
| Metric implementation | `src/evaluation/metrics.py` |

---

# Appendix C — Nguồn tham khảo chính thức

- [uv: Locking and syncing](https://docs.astral.sh/uv/concepts/projects/sync/)
- [uv: Project configuration và build isolation](https://docs.astral.sh/uv/concepts/projects/config/)
- [Flash Attention repository và installation requirements](https://github.com/Dao-AILab/flash-attention)
- [Unsloth installation](https://docs.unsloth.ai/get-started/installing-%2B-updating/pip-install)
- [Unsloth troubleshooting](https://docs.unsloth.ai/basics/saving-and-using-models/troubleshooting)

---

## Kết luận một câu

> Một VLM pipeline đáng tin cậy cần đúng **môi trường**, đúng **data contract**,
> đúng **loss masking**, và đúng **evaluation** — không chỉ cần một lệnh train
> chạy thành công.
