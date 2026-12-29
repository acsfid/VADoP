# Kiến trúc Qwen3-VL Dense Instruct 2B, 4B và 8B

Tài liệu này mô tả luồng forward và cấu trúc layer của các checkpoint
`Qwen3-VL-2B-Instruct`, `Qwen3-VL-4B-Instruct` và
`Qwen3-VL-8B-Instruct`. Các kích thước được lấy từ config Hugging Face;
thứ tự module và các kết nối được đối chiếu với implementation Qwen3-VL
trong Transformers 4.57.6.

Phạm vi chỉ bao gồm các model **dense Instruct**, không bao gồm biến thể
Thinking hoặc MoE.

## Tổng quan luồng multimodal

```mermaid
flowchart TB
    IMG["Ảnh<br/>pixel_values + image_grid_thw"]
    VID["Video<br/>pixel_values_videos + video_grid_thw"]
    TXT["Prompt / lịch sử hội thoại"]

    PROC["Qwen3VLProcessor<br/>resize, normalize, dynamic grid<br/>tokenize và chèn image/video placeholder"]
    IDS["input_ids<br/>text + visual placeholder tokens"]
    PIX["Các patch pixel đã làm phẳng<br/>grid_thw = temporal, height, width"]

    IMG --> PROC
    VID --> PROC
    TXT --> PROC
    PROC --> IDS
    PROC --> PIX

    subgraph VT["Vision tower dùng chung cho ảnh và video"]
        direction TB
        PATCH["Conv3D patch embedding<br/>kernel = stride = 2 x 16 x 16"]
        POS["Interpolated absolute position embedding<br/>+ 2D vision RoPE cho Q/K"]
        VBLOCKS["Vision Transformer blocks<br/>Pre-LN, non-causal MHA, GELU MLP"]
        TAPS["DeepStack taps<br/>lấy đặc trưng trung gian"]
        MERGE["Patch merger / projector<br/>gộp mỗi nhóm 2 x 2 patch<br/>chiều rộng vision → hidden của text"]
        DSMERGE["Các DeepStack patch merger<br/>một projector cho mỗi tap"]

        PATCH --> POS --> VBLOCKS --> MERGE
        VBLOCKS -. "hidden state tại các layer được chọn" .-> TAPS
        TAPS --> DSMERGE
    end

    PIX --> PATCH

    EMB["Token embedding<br/>vocab 151936"]
    SCATTER["masked_scatter<br/>thay embedding tại image/video token<br/>bằng visual embeddings cuối"]
    IDS --> EMB --> SCATTER
    MERGE --> SCATTER

    subgraph LM["Qwen3 text decoder"]
        direction TB
        MROPE["Interleaved MRoPE<br/>section = 24, 20, 20<br/>head_dim = 128"]
        DEC["Causal decoder layers<br/>Pre-RMSNorm, GQA, gated SiLU MLP"]
        DSADD["DeepStack injection<br/>cộng visual feature vào visual-token hidden states<br/>sau decoder layer 0, 1 và 2"]
        FN["Final RMSNorm"]
        HEAD["LM head<br/>hidden → vocab 151936"]
        LOGITS["Token logits / autoregressive generation"]

        MROPE --> DEC
        DEC --> DSADD --> FN --> HEAD --> LOGITS
    end

    SCATTER --> DEC
    IDS --> MROPE
    DSMERGE -. "3 multi-level visual features" .-> DSADD
```

Hai đường truyền thị giác hoạt động song song:

1. Visual embedding cuối vision tower được `masked_scatter` vào các vị trí
   image/video placeholder trước khi text decoder chạy.
2. Ba visual feature trung gian từ DeepStack được cộng lần lượt vào hidden
   state của các visual token sau decoder layer 0, 1 và 2.

## So sánh cấu hình

| Thành phần | Qwen3-VL-2B | Qwen3-VL-4B | Qwen3-VL-8B |
| --- | ---: | ---: | ---: |
| Vision hidden | 1024 | 1024 | 1152 |
| Vision MLP intermediate | 4096 | 4096 | 4304 |
| Vision blocks | 24 | 24 | 27 |
| Vision attention heads | 16 | 16 | 16 |
| Vision head dimension | 64 | 64 | 72 |
| DeepStack vision indexes | `[5, 11, 17]` | `[5, 11, 17]` | `[8, 16, 24]` |
| Vision output / text hidden | 2048 | 2560 | 4096 |
| Text MLP intermediate | 6144 | 9728 | 12288 |
| Text decoder layers | 28 | 36 | 36 |
| Query heads / KV heads | 16 / 8 | 32 / 8 | 32 / 8 |
| Text attention head dimension | 128 | 128 | 128 |
| GQA query heads trên mỗi KV head | 2 | 4 | 4 |
| Vocabulary | 151936 | 151936 | 151936 |
| Native context | 262144 | 262144 | 262144 |

Thông số chung của vision input là `in_channels = 3`, temporal patch bằng
`2`, spatial patch bằng `16 x 16` và spatial merge bằng `2 x 2`. Text
decoder dùng `rope_theta = 5,000,000`, interleaved MRoPE với
`mrope_section = [24, 20, 20]`, và RMSNorm epsilon bằng `1e-6`.

> **Quy ước index:** các DeepStack index trong config và sơ đồ là
> **zero-based**. Ví dụ, index `5` là block thứ sáu trong vision tower.
> Feature tại ba tap được đưa lần lượt vào text decoder sau layer `0`, `1`
> và `2`.

## Qwen3-VL-2B-Instruct

```mermaid
flowchart TB
    I2["Ảnh / video patches<br/>3 x 2 x 16 x 16 = 1536 giá trị mỗi patch"]
    P2["Conv3D PatchEmbed<br/>1536 → 1024"]
    PE2["Absolute position embedding<br/>+ vision 2D RoPE<br/>width 1024"]

    subgraph VB2["Một Qwen3VLVisionBlock — lặp 24 lần"]
        direction TB
        VX2["x: Npatch x 1024"]
        VLN12["LayerNorm 1024"]
        VA2["Non-causal MHA<br/>16 heads x 64<br/>QKV 1024 → 3072<br/>output 1024 → 1024"]
        VR12["Residual add"]
        VLN22["LayerNorm 1024"]
        VM2["Vision MLP<br/>1024 → 4096 → 1024<br/>GELU tanh"]
        VR22["Residual add"]
        VX2 --> VLN12 --> VA2 --> VR12
        VX2 --> VR12
        VR12 --> VLN22 --> VM2 --> VR22
        VR12 --> VR22
    end

    I2 --> P2 --> PE2 --> VX2

    TAP52["Tap sau vision block index 5"]
    TAP112["Tap sau vision block index 11"]
    TAP172["Tap sau vision block index 17"]
    VR22 -.-> TAP52
    VR22 -.-> TAP112
    VR22 -.-> TAP172

    MG2["Final PatchMerger<br/>nhóm 2 x 2: 4 x 1024 = 4096<br/>LN 1024; Linear 4096 → 4096 → 2048"]
    VR22 --> MG2

    DM52["DeepStack merger #1<br/>post-shuffle LN 4096<br/>4096 → 4096 → 2048"]
    DM112["DeepStack merger #2<br/>post-shuffle LN 4096<br/>4096 → 4096 → 2048"]
    DM172["DeepStack merger #3<br/>post-shuffle LN 4096<br/>4096 → 4096 → 2048"]
    TAP52 --> DM52
    TAP112 --> DM112
    TAP172 --> DM172

    TOK2["input_ids<br/>vocab 151936"]
    TE2["Token embedding<br/>151936 x 2048"]
    MS2["masked_scatter visual embeddings<br/>tại image/video token positions"]
    TOK2 --> TE2 --> MS2
    MG2 --> MS2

    MR2["Interleaved MRoPE<br/>section 24,20,20; theta 5e6"]

    subgraph DB2["Một Qwen3VLTextDecoderLayer — lặp 28 lần"]
        direction TB
        TX2["h: sequence x 2048"]
        RN12["RMSNorm 2048"]
        GQA2["Causal GQA + Q/K RMSNorm<br/>16 query heads, 8 KV heads<br/>head_dim 128<br/>Q: 2048→2048; K,V: 2048→1024<br/>O: 2048→2048"]
        TR12["Residual add"]
        RN22["RMSNorm 2048"]
        TM2["Gated SiLU MLP<br/>gate/up: 2048 → 6144<br/>down: 6144 → 2048"]
        TR22["Residual add"]
        TX2 --> RN12 --> GQA2 --> TR12
        TX2 --> TR12
        TR12 --> RN22 --> TM2 --> TR22
        TR12 --> TR22
    end

    MS2 --> TX2
    TOK2 --> MR2 --> GQA2

    D02["Sau decoder layer 0<br/>cộng feature tại visual positions"]
    D12["Sau decoder layer 1<br/>cộng feature tại visual positions"]
    D22["Sau decoder layer 2<br/>cộng feature tại visual positions"]
    DM52 -. "DeepStack add" .-> D02
    DM112 -. "DeepStack add" .-> D12
    DM172 -. "DeepStack add" .-> D22
    TR22 -. "layer 0" .-> D02
    D02 -. "layer 1" .-> D12
    D12 -. "layer 2" .-> D22
    D22 -. "tiếp tục đến layer 27" .-> OUT2
    TR22 --> OUT2

    OUT2["Decoder output<br/>sequence x 2048"]
    FN2["Final RMSNorm 2048"]
    LH2["LM head<br/>2048 → 151936"]
    LG2["Token logits"]
    OUT2 --> FN2 --> LH2 --> LG2
```

Trong sơ đồ, hộp decoder block biểu diễn cấu trúc được lặp lại; chuỗi
DeepStack nét đứt làm rõ ba lần cộng đặc trưng diễn ra sau ba layer đầu,
không phải một nhánh decoder độc lập.

## Qwen3-VL-4B-Instruct

```mermaid
flowchart TB
    I4["Ảnh / video patches<br/>3 x 2 x 16 x 16 = 1536 giá trị mỗi patch"]
    P4["Conv3D PatchEmbed<br/>1536 → 1024"]
    PE4["Absolute position embedding<br/>+ vision 2D RoPE<br/>width 1024"]

    subgraph VB4["Một Qwen3VLVisionBlock — lặp 24 lần"]
        direction TB
        VX4["x: Npatch x 1024"]
        VLN14["LayerNorm 1024"]
        VA4["Non-causal MHA<br/>16 heads x 64<br/>QKV 1024 → 3072<br/>output 1024 → 1024"]
        VR14["Residual add"]
        VLN24["LayerNorm 1024"]
        VM4["Vision MLP<br/>1024 → 4096 → 1024<br/>GELU tanh"]
        VR24["Residual add"]
        VX4 --> VLN14 --> VA4 --> VR14
        VX4 --> VR14
        VR14 --> VLN24 --> VM4 --> VR24
        VR14 --> VR24
    end

    I4 --> P4 --> PE4 --> VX4

    TAP54["Tap sau vision block index 5"]
    TAP114["Tap sau vision block index 11"]
    TAP174["Tap sau vision block index 17"]
    VR24 -.-> TAP54
    VR24 -.-> TAP114
    VR24 -.-> TAP174

    MG4["Final PatchMerger<br/>nhóm 2 x 2: 4 x 1024 = 4096<br/>LN 1024; Linear 4096 → 4096 → 2560"]
    VR24 --> MG4

    DM54["DeepStack merger #1<br/>post-shuffle LN 4096<br/>4096 → 4096 → 2560"]
    DM114["DeepStack merger #2<br/>post-shuffle LN 4096<br/>4096 → 4096 → 2560"]
    DM174["DeepStack merger #3<br/>post-shuffle LN 4096<br/>4096 → 4096 → 2560"]
    TAP54 --> DM54
    TAP114 --> DM114
    TAP174 --> DM174

    TOK4["input_ids<br/>vocab 151936"]
    TE4["Token embedding<br/>151936 x 2560"]
    MS4["masked_scatter visual embeddings<br/>tại image/video token positions"]
    TOK4 --> TE4 --> MS4
    MG4 --> MS4

    MR4["Interleaved MRoPE<br/>section 24,20,20; theta 5e6"]

    subgraph DB4["Một Qwen3VLTextDecoderLayer — lặp 36 lần"]
        direction TB
        TX4["h: sequence x 2560"]
        RN14["RMSNorm 2560"]
        GQA4["Causal GQA + Q/K RMSNorm<br/>32 query heads, 8 KV heads<br/>head_dim 128<br/>Q: 2560→4096; K,V: 2560→1024<br/>O: 4096→2560"]
        TR14["Residual add"]
        RN24["RMSNorm 2560"]
        TM4["Gated SiLU MLP<br/>gate/up: 2560 → 9728<br/>down: 9728 → 2560"]
        TR24["Residual add"]
        TX4 --> RN14 --> GQA4 --> TR14
        TX4 --> TR14
        TR14 --> RN24 --> TM4 --> TR24
        TR14 --> TR24
    end

    MS4 --> TX4
    TOK4 --> MR4 --> GQA4

    D04["Sau decoder layer 0<br/>cộng feature tại visual positions"]
    D14["Sau decoder layer 1<br/>cộng feature tại visual positions"]
    D24["Sau decoder layer 2<br/>cộng feature tại visual positions"]
    DM54 -. "DeepStack add" .-> D04
    DM114 -. "DeepStack add" .-> D14
    DM174 -. "DeepStack add" .-> D24
    TR24 -. "layer 0" .-> D04
    D04 -. "layer 1" .-> D14
    D14 -. "layer 2" .-> D24
    D24 -. "tiếp tục đến layer 35" .-> OUT4
    TR24 --> OUT4

    OUT4["Decoder output<br/>sequence x 2560"]
    FN4["Final RMSNorm 2560"]
    LH4["LM head<br/>2560 → 151936"]
    LG4["Token logits"]
    OUT4 --> FN4 --> LH4 --> LG4
```

Vision backbone của 4B có cùng depth và hidden width với bản 2B. Khác
biệt chính nằm ở projector đầu ra và text decoder: hidden tăng lên 2560,
decoder tăng lên 36 layer và GQA dùng 32 query head.

## Qwen3-VL-8B-Instruct

```mermaid
flowchart TB
    I8["Ảnh / video patches<br/>3 x 2 x 16 x 16 = 1536 giá trị mỗi patch"]
    P8["Conv3D PatchEmbed<br/>1536 → 1152"]
    PE8["Absolute position embedding<br/>+ vision 2D RoPE<br/>width 1152"]

    subgraph VB8["Một Qwen3VLVisionBlock — lặp 27 lần"]
        direction TB
        VX8["x: Npatch x 1152"]
        VLN18["LayerNorm 1152"]
        VA8["Non-causal MHA<br/>16 heads x 72<br/>QKV 1152 → 3456<br/>output 1152 → 1152"]
        VR18["Residual add"]
        VLN28["LayerNorm 1152"]
        VM8["Vision MLP<br/>1152 → 4304 → 1152<br/>GELU tanh"]
        VR28["Residual add"]
        VX8 --> VLN18 --> VA8 --> VR18
        VX8 --> VR18
        VR18 --> VLN28 --> VM8 --> VR28
        VR18 --> VR28
    end

    I8 --> P8 --> PE8 --> VX8

    TAP88["Tap sau vision block index 8"]
    TAP168["Tap sau vision block index 16"]
    TAP248["Tap sau vision block index 24"]
    VR28 -.-> TAP88
    VR28 -.-> TAP168
    VR28 -.-> TAP248

    MG8["Final PatchMerger<br/>nhóm 2 x 2: 4 x 1152 = 4608<br/>LN 1152; Linear 4608 → 4608 → 4096"]
    VR28 --> MG8

    DM88["DeepStack merger #1<br/>post-shuffle LN 4608<br/>4608 → 4608 → 4096"]
    DM168["DeepStack merger #2<br/>post-shuffle LN 4608<br/>4608 → 4608 → 4096"]
    DM248["DeepStack merger #3<br/>post-shuffle LN 4608<br/>4608 → 4608 → 4096"]
    TAP88 --> DM88
    TAP168 --> DM168
    TAP248 --> DM248

    TOK8["input_ids<br/>vocab 151936"]
    TE8["Token embedding<br/>151936 x 4096"]
    MS8["masked_scatter visual embeddings<br/>tại image/video token positions"]
    TOK8 --> TE8 --> MS8
    MG8 --> MS8

    MR8["Interleaved MRoPE<br/>section 24,20,20; theta 5e6"]

    subgraph DB8["Một Qwen3VLTextDecoderLayer — lặp 36 lần"]
        direction TB
        TX8["h: sequence x 4096"]
        RN18["RMSNorm 4096"]
        GQA8["Causal GQA + Q/K RMSNorm<br/>32 query heads, 8 KV heads<br/>head_dim 128<br/>Q: 4096→4096; K,V: 4096→1024<br/>O: 4096→4096"]
        TR18["Residual add"]
        RN28["RMSNorm 4096"]
        TM8["Gated SiLU MLP<br/>gate/up: 4096 → 12288<br/>down: 12288 → 4096"]
        TR28["Residual add"]
        TX8 --> RN18 --> GQA8 --> TR18
        TX8 --> TR18
        TR18 --> RN28 --> TM8 --> TR28
        TR18 --> TR28
    end

    MS8 --> TX8
    TOK8 --> MR8 --> GQA8

    D08["Sau decoder layer 0<br/>cộng feature tại visual positions"]
    D18["Sau decoder layer 1<br/>cộng feature tại visual positions"]
    D28["Sau decoder layer 2<br/>cộng feature tại visual positions"]
    DM88 -. "DeepStack add" .-> D08
    DM168 -. "DeepStack add" .-> D18
    DM248 -. "DeepStack add" .-> D28
    TR28 -. "layer 0" .-> D08
    D08 -. "layer 1" .-> D18
    D18 -. "layer 2" .-> D28
    D28 -. "tiếp tục đến layer 35" .-> OUT8
    TR28 --> OUT8

    OUT8["Decoder output<br/>sequence x 4096"]
    FN8["Final RMSNorm 4096"]
    LH8["LM head<br/>4096 → 151936"]
    LG8["Token logits"]
    OUT8 --> FN8 --> LH8 --> LG8
```

Bản 8B tăng cả vision tower lẫn text decoder. Vision tower có hidden 1152,
27 block và lấy DeepStack feature muộn hơn tại index 8, 16 và 24. Patch
merger ánh xạ nhóm patch rộng 4608 sang text hidden 4096.

## Diễn giải các layer chính

### Vision tower

- `Qwen3VLVisionPatchEmbed` là Conv3D có kernel và stride
  `(temporal_patch_size, patch_size, patch_size) = (2, 16, 16)`.
- Mỗi patch nhận absolute position embedding nội suy theo kích thước grid.
  Vision RoPE mã hóa hai trục không gian height/width và được áp dụng lên
  query/key của attention.
- `Qwen3VLVisionAttention` là multi-head self-attention không causal. Mỗi
  ảnh hoặc frame chunk chỉ attention trong phạm vi được mô tả bởi
  `cu_seqlens`.
- Mỗi vision block dùng kiến trúc pre-norm với hai residual branch:
  self-attention và MLP GELU.
- Final merger gộp bốn patch lân cận do `spatial_merge_size = 2`, rồi
  chiếu sang đúng hidden width của text decoder.
- Ba DeepStack merger có cùng dạng projector nhưng dùng LayerNorm sau khi
  reshape nhóm `2 x 2`.

### Multimodal bridge

- Text token được ánh xạ bằng embedding table như decoder-only LM thông
  thường.
- Final image/video embeddings thay thế embedding của visual placeholder
  bằng `masked_scatter`; chúng không được nối thêm ở cuối sequence.
- Khi cả ảnh và video cùng xuất hiện, implementation hợp nhất image/video
  mask và sắp các DeepStack feature theo đúng visual-token positions.

### Text decoder

- MRoPE tạo rotary position embeddings dùng chung cho các decoder layer,
  với bố cục interleaved cho temporal, height và width.
- Text self-attention là causal grouped-query attention. Query và key còn
  được RMSNorm riêng trên chiều head trước khi áp dụng MRoPE.
- MLP là gated SiLU:
  `down_proj(SiLU(gate_proj(x)) * up_proj(x))`.
- Sau mỗi trong ba decoder layer đầu tiên, DeepStack feature tương ứng
  được cộng vào hidden state tại các vị trí visual token.
- Final RMSNorm và `lm_head` biến hidden state cuối thành logits trên
  vocabulary 151936 token. 2B và 4B tie input/output embeddings; config 8B
  không tie hai ma trận này.

## Nguồn đối chiếu

- [Qwen3-VL repository chính thức](https://github.com/QwenLM/Qwen3-VL)
- [Tài liệu Qwen3-VL trong Hugging Face Transformers](https://huggingface.co/docs/transformers/model_doc/qwen3_vl)
- [Transformers `modeling_qwen3_vl.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py)
- [Config Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/blob/main/config.json)
- [Config Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/blob/main/config.json)
- [Config Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/blob/main/config.json)

