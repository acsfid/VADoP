<div align="center">

# VADoP

### Visual-Aware Damaged Content Prediction for Ancient Documents

[English](README.md) | **Tiếng Việt**

[![PRICAI 2026](https://img.shields.io/badge/PRICAI-2026-8A2BE2)](https://2026.pricai.org/program/paper-sessions)
[![Best Paper Runner-Up](https://img.shields.io/badge/Award-Best_Paper_Runner--Up-DAA520)](https://acsfid.github.io/VADoP/)
[![Paper](https://img.shields.io/badge/Paper-PDF-B31B1B)](https://acsfid.github.io/pdf/Nhut_PRICAI2026.pdf)
[![Project Page](https://img.shields.io/badge/Project-Page-624AFF)](https://acsfid.github.io/VADoP/)
[![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

**Minh-Nhut Dang · Thanh-Trieu Duong · Dien Dinh<sup>†</sup> · Long Nguyen**

Trường Đại học Khoa học Tự nhiên, ĐHQG-HCM

<sup>†</sup> Tác giả liên hệ

</div>

> **VADoP điều chỉnh mô hình ngôn ngữ–thị giác để phục hồi chữ bị khuyết trong thác bản chữ Hán cổ bị hư hại**, dựa trên cả ảnh bị hư hại lẫn phần văn bản còn lại.

## 🔥 Tin mới

- **2026-12-29**: Công bố code huấn luyện, inference và đánh giá.
- **2026-11**: Bài báo được trình bày tại **PRICAI 2026** và nhận giải **Best Paper Runner-Up**.

## ✨ Tổng quan

<p align="center">
  <img src="fig/darus-pipeline.png" alt="DaRuS pipeline" width="100%">
</p>

**DaRuS** tạo trang thác bản hư hại chỉ từ văn bản: chia train/validation, tăng cường dị thể chữ, tổng hợp ảnh thác bản và mô phỏng hư hại.

<p align="center">
  <img src="fig/vadop-architecture.png" alt="Qwen3-VL architecture for VADoP" width="100%">
</p>

**VADoP** fine-tune Qwen3-VL bằng QLoRA để dự đoán chữ tại các mask token được đánh số.

### Đóng góp chính

- DaRuS, pipeline tổng hợp nguyên trang từ văn bản, không cần ảnh thác bản được gán nhãn thủ công.
- VADoP-Syn, bộ dữ liệu tổng hợp gồm 27.481 mẫu và 27.392 chữ khác nhau, dùng để fine-tune Qwen3-VL.
- Phân tích ablation và attention cho thấy đầu vào hình ảnh có vai trò then chốt.

## 📦 Tài nguyên

| Tài nguyên | Liên kết | Trạng thái |
|---|---|---|
| Bài báo | [PDF](https://acsfid.github.io/pdf/Nhut_PRICAI2026.pdf) | Đã có |
| Trang giới thiệu | [acsfid.github.io/VADoP](https://acsfid.github.io/VADoP/) | Đã có |
| Code huấn luyện, inference và đánh giá | [`src/`](src) | Đã có |
| Bộ dữ liệu (VADoP-Syn) | | Không công bố |
| Code tổng hợp dữ liệu DaRuS | | Không có trong repository này |

## 🚀 Bắt đầu nhanh

### 1. Clone repository

```bash
git clone https://github.com/acsfid/VADoP.git
cd VADoP
```

### 2. Cài đặt môi trường

```bash
just setup
```

### 3. Chuẩn bị dữ liệu

Dữ liệu của chúng tôi không được công bố. Hãy chuẩn bị dữ liệu của bạn theo [định dạng HDR](docs/guide.vi.md#2-chuẩn-bị-dữ-liệu) và trỏ `data.root` trong shared config tới đó.

### 4. Huấn luyện

```bash
just sft 3c configs/shared_v313.yaml --smoke
just sft 3c configs/shared_v313.yaml
```

### 5. Inference và đánh giá

```bash
just infer 3c .outputs/sft/3C <WANDB_TRAINING_RUN_ID> \
  configs/shared_v313.yaml test 3

just eval-jsonl .outputs/sft/3C/inference/test_predictions.jsonl \
  <WANDB_TRAINING_RUN_ID> 3c
```

> [!NOTE]
> Cần Linux, GPU NVIDIA, `uv` và `just`. Thí nghiệm trong bài báo chạy trên một RTX A6000 (48 GB). Xem [hướng dẫn đầy đủ](docs/guide.vi.md) về định dạng dữ liệu, config, baseline, evaluation và troubleshooting.

## 📊 Kết quả

Tập test FPHDR (1.664 ảnh thác bản thật). Đơn vị %. I = ảnh, T = văn bản.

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

Bỏ ảnh đầu vào của mô hình 2B đã fine-tune đa phương thức làm Top-1 accuracy giảm 43,84 điểm.

## 💙 Lời cảm ơn

- [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL)
- [Unsloth](https://github.com/unslothai/unsloth)
- [AutoHDR](https://github.com/SCUT-DLVCLab/AutoHDR)

Nghiên cứu được Trường Đại học Khoa học Tự nhiên, ĐHQG-HCM tài trợ theo đề tài mã số CNTT 2025-36.

## 📜 Giấy phép

Code được phát hành theo [giấy phép MIT](LICENSE).

## ✒️ Trích dẫn

Nếu VADoP hữu ích cho nghiên cứu của bạn, vui lòng trích dẫn:

```bibtex
@inproceedings{dang2026vadop,
  title     = {{VADoP}: Visual-Aware Damaged Content Prediction for Ancient Documents},
  author    = {Dang, Minh-Nhut and Duong, Thanh-Trieu and Dinh, Dien and Nguyen, Long},
  booktitle = {Pacific Rim International Conference on Artificial Intelligence (PRICAI)},
  year      = {2026}
}
```
