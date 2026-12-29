download-qwen3-vl:
    uvx hf download Qwen/Qwen3-VL-2B-Instruct --repo-type=model --local-dir=checkpoints/Qwen3-VL-2B-Instruct

report-qwen3-vl-arch output='.outputs/reports/qwen3_vl_architecture.json' markdown='.outputs/reports/qwen3_vl_architecture.md':
    uv run python -m src.reports.qwen3_vl_architecture --output {{output}} --markdown-output {{markdown}}

download-paddleocr-vl:
    uvx hf download PaddlePaddle/PaddleOCR-VL-1.5 --repo-type=model --local-dir=checkpoints/PaddleOCR-VL-1.5

download-checkpoints:
    just download-qwen3-vl
    just download-paddleocr-vl

fmt:
    uvx ruff check --fix .
    uvx ruff format .

setup:
    uv sync
    uv pip install flash-attn==2.8.3 --no-build-isolation --no-deps --force-reinstall

sft exp_id shared_config='configs/shared.yaml' smoke='':
    WANDB_CONSOLE=wrap uv run python -m src.finetune.sft_unsloth --config configs/{{exp_id}}.yaml --shared-config {{shared_config}} {{smoke}}

infer exp_id adapter training_run_id shared_config='configs/shared.yaml' split='test' batch_size='4':
    #!/usr/bin/env bash
    set -euo pipefail
    shared_config='{{shared_config}}'
    split='{{split}}'
    batch_size='{{batch_size}}'
    if [[ "$shared_config" == split=* ]]; then
        split="${shared_config#split=}"
        shared_config='configs/shared.yaml'
    elif [[ "$shared_config" == "val" || "$shared_config" == "test" ]]; then
        split="$shared_config"
        shared_config='configs/shared.yaml'
    fi
    uv run python -m src.inference.batch_predict --config configs/{{exp_id}}.yaml --shared-config "$shared_config" --adapter '{{adapter}}' --split "$split" --training-run-id '{{training_run_id}}' --batch-size "$batch_size"

single-infer exp_id adapter sample_name shared_config='configs/shared.yaml' split='test' output='' debug_output='':
    #!/usr/bin/env bash
    set -euo pipefail
    output_arg=()
    debug_output_arg=()
    if [[ -n '{{output}}' ]]; then
        output_arg=(--output '{{output}}')
    fi
    if [[ -n '{{debug_output}}' ]]; then
        debug_output_arg=(--debug-output '{{debug_output}}')
    fi
    uv run python -m src.inference.single_predict --config configs/{{exp_id}}.yaml --shared-config '{{shared_config}}' --adapter '{{adapter}}' --sample-name '{{sample_name}}' --split '{{split}}' "${output_arg[@]}" "${debug_output_arg[@]}"

infer-baseline-15 shared_config='configs/shared.yaml' split="test" batch_size='4':
    uv run python -m src.inference.batch_predict --config configs/baseline-1.5.yaml --shared-config {{shared_config}} --split {{split}} --output .outputs/inference/baseline-1.5/{{split}}_predictions.jsonl --training-run-id "AutoHDR-Qwen2-1.5B" --batch-size {{batch_size}}

infer-baseline-7 shared_config='configs/shared.yaml' split="test" batch_size='4':
    uv run python -m src.inference.batch_predict --config configs/baseline-7.yaml --shared-config {{shared_config}} --split {{split}} --output .outputs/inference/baseline-7/{{split}}_predictions.jsonl --training-run-id "AutoHDR-Qwen2-7B" --batch-size {{batch_size}}

eval-jsonl predictions training_run_id exp_id:
    uv run python -m src.evaluation.jsonl_eval --input {{predictions}} --training-run-id {{training_run_id}} --exp-id {{exp_id}}

validate-sikubert-vocab vocab='outputs/fphdr_unique_characters.jsonl' report='outputs/fphdr_sikubert_compatibility.json' compatible_vocab='outputs/fphdr_sikubert_compatible_characters.jsonl':
    uv run python scripts/evaluation/validate_sikubert_vocab.py --vocab '{{vocab}}' --report '{{report}}' --compatible-vocab '{{compatible_vocab}}'

eval-sikubert-semantic batch_size='16' device='auto':
    uv run python -m src.evaluation.sikubert_semantic --input outputs/1C-v32_predictions.jsonl outputs/3C-v313_predictions.jsonl outputs/Qwen2-1.5B_predictions.jsonl outputs/Qwen2-7B_predictions.jsonl --vocab outputs/fphdr_unique_characters.jsonl --batch-size '{{batch_size}}' --device '{{device}}'

val-loss config_yaml shared_yaml='configs/shared.yaml':
    uv run python -m src.finetune.val_loss --config '{{config_yaml}}' --shared-config '{{shared_yaml}}'
