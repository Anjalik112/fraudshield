# training/: distilling the investigator into a small open model

Results and the reasoning behind them are in the main README, [Phase 6](../README.md#phase-6-distilling-the-investigator-into-a-small-open-model-training),
and the full tables in [`reports/finetune/summary.md`](../reports/finetune/summary.md).

| Step | File | Runs on |
|---|---|---|
| 1. Training and held-out cases (the 72 eval cases never go into training) | `build_dataset.py` | laptop |
| 2. Teacher reports from gpt-oss-120b, kept only if valid, correct and citing nothing unseen | `make_reports.py` | laptop + AWS Bedrock (~$0.50) |
| 3. QLoRA fine-tune of Qwen2.5-3B-Instruct, answers from the base and fine-tuned model | `finetune_qlora.ipynb` | Kaggle T4 (~3 h) |
| 4. 1,500-token limit, citation check and one rewrite | `verify_loop.ipynb` | Kaggle T4 (~1.5 h) |
| 5. Merge into the dequantized 4-bit base, serve with vLLM, fp16 vs fp8 | `serve_vllm.ipynb` | Kaggle T4 (~45 min) |
| 6. Score everything against the rule, the teacher and the agent | `score_preds.py` | laptop |
| 7. Regression gate run in CI on the deployed model's saved answers | `regression_gate.py` | laptop / CI |

Data (`data/`, not on GitHub, rebuilt by steps 1-2): `train_cases.jsonl`, `eval_cases.jsonl`, `train_sft.jsonl`, and
the answers `preds_*.jsonl` with timings `bench_*.json`. `data/naive_merge/` keeps the answers from the first vLLM
merge, which silently broke the model (see the main README).

To use the served model in the agent: `LLM_PROVIDER=local python agent/agent.py C003 --distilled` (main README, Phase 6).

The trained LoRA adapter (`adapter_model.safetensors`, 120 MB) is not on GitHub; step 3 recreates it.

Settings used: Qwen2.5-3B-Instruct, 4-bit NF4 with double quantization, fp16 compute, LoRA r = 16, alpha = 32,
dropout 0.05 on q, k, v, o, gate, up and down projections (29.9M trainable parameters, 0.96%), 2 epochs, learning
rate 2e-4 with cosine decay, effective batch 8, max length 4,096, loss on the report only.
