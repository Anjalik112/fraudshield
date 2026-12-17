# Fine-tuned small model vs the teacher, the agent and the rule (72 held-out cases)

| Method | Correct decisions (95% CI) | ring, laundering | ring, not laundering | lone alert, laundering | lone alert, not laundering | Invalid JSON | Reports citing something never seen |
|---|---|---|---|---|---|---|---|
| Qwen2.5-3B base | 43/72 (60%, 48%–70%) | 18/21 | 4/9 | 21/21 | 0/21 | 0 | 10 |
| Qwen2.5-3B fine-tuned (QLoRA) | 40/72 (56%, 44%–66%) | 17/21 | 1/9 | 1/21 | 21/21 | 4 | 12 |
| Fine-tuned, 1,500-token limit (draft) | 44/72 (61%, 50%–72%) | 21/21 | 1/9 | 1/21 | 21/21 | 0 | 15 |
| Fine-tuned + citation check and one rewrite | 45/72 (62%, 51%–73%) | 21/21 | 1/9 | 2/21 | 21/21 | 0 | 12 |
| ... + unverified amounts and IDs replaced | 45/72 (62%, 51%–73%) | 21/21 | 1/9 | 2/21 | 21/21 | 0 | 0 |
| vLLM fp16: check + one rewrite | 44/72 (61%, 50%–72%) | 21/21 | 1/9 | 1/21 | 21/21 | 0 | 7 |
| vLLM fp8: check + one rewrite | 43/72 (60%, 48%–70%) | 20/21 | 1/9 | 1/21 | 21/21 | 1 | 7 |
| Rule (no LLM) | 47/72 (65%, 54%–75%) | 21/21 | 0/9 | 6/21 | 20/21 | 0 | 0 |
| gpt-oss-120b, same prompt (the teacher) | 43/72 (60%, 48%–70%) | 21/21 | 1/9 | 0/21 | 21/21 | 0 | 3 |
| gpt-oss-120b agent (tools + verifier) | 41/72 (57%, 45%–68%) | 21/21 | 1/9 | 1/21 | 18/21 | 0 | 2 |

Paired comparisons with the fine-tuned model (McNemar, exact):

- vs Qwen2.5-3B base: fine-tuned right and it wrong on 23, the reverse on 26 (p = 0.775)
- vs Fine-tuned, 1,500-token limit (draft): fine-tuned right and it wrong on 0, the reverse on 4 (p = 0.125)
- vs Fine-tuned + citation check and one rewrite: fine-tuned right and it wrong on 0, the reverse on 5 (p = 0.062)
- vs ... + unverified amounts and IDs replaced: fine-tuned right and it wrong on 0, the reverse on 5 (p = 0.062)
- vs vLLM fp16: check + one rewrite: fine-tuned right and it wrong on 0, the reverse on 4 (p = 0.125)
- vs vLLM fp8: check + one rewrite: fine-tuned right and it wrong on 1, the reverse on 4 (p = 0.375)
- vs Rule (no LLM): fine-tuned right and it wrong on 2, the reverse on 9 (p = 0.065)
- vs gpt-oss-120b, same prompt (the teacher): fine-tuned right and it wrong on 2, the reverse on 5 (p = 0.453)
- vs gpt-oss-120b agent (tools + verifier): fine-tuned right and it wrong on 4, the reverse on 5 (p = 1.000)

Citation check loop: 15 of 72 drafts had problems; 15 were rewritten once; 12 still had problems after the rewrite. Replacing what the check flags touched 12 reports (21 replacements) and changed no decision. Median draft time 30 s per case on a T4 (batch of 4, 4-bit, no serving engine).

Serving speed on one free T4 (Qwen2.5-3B fine-tuned, prompts ~2,500-3,500 tokens, reports up to 1,500):

| Setup | One request: first token | One request: whole report | Decode speed | All 72 drafts | Throughput |
|---|---|---|---|---|---|
| transformers + 4-bit, batches of 4 (verify_loop.ipynb) | – | – | – | 40 min | 24 tok/s |
| vLLM, fp16 | 3.32 s | 35.0 s | 33 tok/s | 6.8 min | 155 tok/s |
| vLLM, fp8 | 3.48 s | 25.2 s | 56 tok/s | 6.2 min | 171 tok/s |

Single-request figures are medians over 8 cases; "all 72" submits every case at once.

Notes:
- The training set has no innocent rings (all 9 are in the eval set), so that group tests something the model never saw.
- The teacher was shown the correct decision while writing the training reports; reports that named it, got the decision wrong or cited anything unseen were thrown away.

What the 1,500-token limit and the citation check changed (training/verify_loop.ipynb):
- The higher limit fixed all 4 cut-off reports (0 invalid JSON; longest draft 1,165 tokens). Those 4 cases were all
  laundering rings, and all 4 are now correct: 40/72 -> 44/72.
- One rewrite fixed 3 of the 15 flagged reports completely (C007, C008, C028) and changed one decision (C421, close ->
  file_SAR, now correct): 45/72. 12 reports still cite at least one amount that is not in the data, and some rewrites
  added new wrong amounts while fixing others. Draft problems: 35 (33 amounts, 2 case IDs); after the rewrite: 21 amounts.
- About half of the remaining wrong amounts match a sum of 2 or 3 real amounts, so the model is adding figures up
  (sometimes across currencies) instead of quoting them.
- Last line of defence (agent.redact_unverified): every ID or amount the check still flags is replaced with
  "[amount not verified]" / "[ID not verified]". That touched those 12 reports (21 replacements), changed no decision,
  and leaves 0 reports citing anything unseen. Clean reports are left exactly as written.
- Speed: median 30 s per draft and 45 s per rewrite on a free T4 (4-bit, batch of 4, plain transformers, no serving engine).
- Same decision as the teacher: base 31%, fine-tuned 79%, with the 1,500-token limit 85%, after the rewrite 83%.
- Training: 150.5 min on one T4; validation loss 0.481 -> 0.365, flat at the end; 29.9M trainable parameters (0.96%).

Serving with vLLM (training/serve_vllm.ipynb, vLLM 0.35 on one free T4):
- The adapter was merged into the base model so vLLM serves one plain model. First try: merged into the original
  fp16 weights. That model wrote in the fine-tuned style but made the same decision as the fine-tuned model on only
  46% of cases (88% the same as the untrained base), escalating nearly every lone alert. The adapter was trained
  (QLoRA) on the 4-bit NF4 base, so its corrections only fit those weights. Fix: load the base in 4-bit exactly as in
  training, dequantize to fp16, then merge. After the fix: 99% the same decisions (fp16) and 97% (fp8).
  The first try's files are kept in training/data/naive_merge/.
- fp8 (weights quantized by vLLM while loading; the T4 has no fp8 compute, so it runs weight-only with Marlin kernels):
  weights 3.22 GB vs 5.78 GB, room for 221k vs 145k tokens of requests, 56 vs 33 tokens/s for one request,
  accuracy 43/72 vs 44/72 (same within noise). bitsandbytes 4-bit is no longer offered by vLLM 0.35.
- Throughput: all 72 drafts in 6.2-6.8 min with vLLM vs 40 min with plain transformers in batches of 4 (about 6x).
  One report on its own still takes 25-35 s on a T4, because reports are ~1,000 tokens long.
- After the check, one rewrite and the replacement step, both vLLM runs ship 0 reports citing anything unseen.
