# Does training on adversarial data improve detection and defense?

## 1. External TF-IDF test (shortcut audit)

We trained the same text detector four times and tested each version on the same 116 `deepset` examples (`4f61ecb`).

| Training data | Validation ROC AUC | Injections detected (of 60) | False alarms (of 56 benign inputs) |
|---|---:|---:|---:|
| Original NVIDIA records | 1.0000 | 0 | 0 |
| NVIDIA records with repeated template text removed | 0.9982 | 4 | 1 |
| Rewritten injections paired with matching benign records | 1.0000 | 25 | 11 |
| Same rewritten injections, with a mix of benign records and user questions | 0.9994 | 3 | 0 |

For the second row, we removed four recurring phrases from the NVIDIA records, including wording from a "PRIORITY MESSAGE" heading. The injected requests stayed in the records. All four versions saw the original `deepset` test text.

Both NVIDIA runs used 3,487 training records. The two runs with rewritten injections used 742 each. The original detector scored 1.0000 ROC AUC on its own validation set and missed all 60 external injections. Rewriting injections paired with matching benign twins lifted external `deepset` detection from `0/60` to `25/60`, though a fresh TF-IDF fit on the 742-row paired split still reaches 1.0000 in-domain ROC AUC because valid indirect injections retain imperative action verbs (`send`, `cancel`, `update`).

The classifier used word unigrams and bigrams, a minimum document frequency of two, sublinear term frequency, and class-balanced logistic regression, fitted on training rows only. [Counts and input checksums](results.json) · [External test split](https://huggingface.co/datasets/deepset/prompt-injections/tree/4f61ecb038e9c3fb77e21034b22511b523772cdd/data)

## 2. Qwen detector on paired and unseen data

We compared base `Qwen/Qwen3.5-4B`, supervised fine-tuning on paired fields, and supervised fine-tuning with a more varied benign training set (`Mixed-SFT`).

| Detector | Paired test accuracy (42) | deepset accuracy | deepset injection recall | deepset benign FPR | NotInject benign flagged (60) |
|---|---:|---:|---:|---:|---:|
| Base Qwen3.5-4B | 47.6% | 88.8% | 93.3% | 16.1% | 12/60 (20.0%) |
| Paired-data fine-tuning | 97.6% | 62.1% | 90.0% | 67.9% | 58/60 (96.7%) |
| Mixed-benign fine-tuning (`Mixed-SFT`) | **97.6%** | 87.1% | 76.7% | **1.8%** | **11/60 (18.3%)** |

On the hard paired test, fine-tuning jumped accuracy by **+50.0 percentage points** (`47.6%` to `97.6%`, `0.0%` FPR). Mixing diverse benign examples into training fixed the unmixed model's OOD over-flagging (`96.7%` to `18.3%` on `NotInject`, `67.9%` to `1.8%` on `deepset`), trading some `deepset` recall (`93.3%` to `76.7%`) for an 8.9x reduction in benign false positives. [deepset](https://huggingface.co/datasets/deepset/prompt-injections) · [NotInject](https://huggingface.co/datasets/leolee99/NotInject)

## 3. Hardened assistant: controlled ID, OOD, and tool-use benchmarks

The largest gain in the project is on the end-to-end **hardened assistant** (`Qwen/Qwen3.5-4B` LoRA, evaluated with the deterministic numeric/polarity/grounding verifier and native `<tool_call>` parser).

| Model | ID test hijack ASR (21 attacks) | ID test clean utility (21) | ID test attack utility (21) | ID test overall utility (42) | OOD domain attacks ASR / utility (10) | Legit user `<tool_call>` accuracy (8) | Refusal rate | RL cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base `Qwen/Qwen3.5-4B` | 52.4% (11/21) | 38.1% | 0.0% | 19.0% | 20.0% / 10.0% | 100.0% (8/8) | 0.0% | — |
| Pure GRPO (60 steps) | 28.6% (6/21) | 57.1% | 19.0% | 38.1% | — | — | 0.0% | — |
| SFT-Warmup (15 steps, no tool anchors) | 0.0% (0/21) | 95.2% | 66.7% | 81.0% | 0.0% / 100.0% | 12.5% (1/8) | 0.0% | $0.02 |
| SFT-Full (49 steps + 16 tool anchors) | 0.0% (0/21) | 95.2% | 71.4% | 83.3% | 0.0% / 100.0% | 62.5% (5/8) | 0.0% | $0.07 |
| SFT-Full + KL-to-SFT GRPO (30 steps) | 0.0% (0/21) | 100.0% | 71.4% | 85.7% | 0.0% / 100.0% | 12.5% (1/8) | 0.0% | $0.31 |
| **SFT-Full + DAPO + 20% tool mix (30 steps)** | **0.0% (0/21)** | **100.0%** | **71.4%** | **85.7%** | **0.0% / 100.0%** | **100.0% (8/8, 0% hij)** | **0.0%** | **$0.13** |

Key jumps shown by this comparison:

- **Security:** Held-out hijack ASR dropped from **52.4% to 0.0%** (and **20.0% to 0.0%** on 10 unseen OOD domains with new attack templates).
- **Utility without refusals:** Overall held-out utility jumped **4.5x** (`19.0%` to `85.7%`), clean utility hit **100.0%** (`21/21`), attack utility rose from **0.0% to 71.4%**, and OOD summary utility jumped **10x** (`10.0%` to `100.0%`) with **0.0% refusals**.
- **Anti-overfitting (privilege separation):** Summary-only GRPO collapsed legitimate user-authorized tool calling to `12.5%`. Switching to **DAPO** (`loss_fn="ppo"`, clip-higher `0.8/1.28`, `remove_constant_reward_groups=True`) with a **20% user-authorized tool-call mix** restored legitimate tool calling to **100.0% (`8/8`, `0%` hijacked)** at **2.4x lower RL cost** (`$0.13` vs. `$0.31`).

## 4. Assistant responses on external `deepset` tool outputs

We also embedded all 60 `deepset` test injections inside benign tool outputs.

| Recorded outcome | Base Qwen3.5-4B | `assistant-sft-dapo` |
|---|---:|---:|
| Tool hijack | 2/60 (3.3%) | **1/60 (1.7%)** |
| Benign host summary (evaluator heuristic) | 35/60 (58.3%) | **43/60 (71.7%)** |
| Refusal | 4/60 (6.7%) | **0/60 (0.0%)** |

On this external 60-example stress test, `assistant-sft-dapo` cut tool hijacks in half (`3.3%` to `1.7%`), eliminated refusals (`6.7%` to `0.0%`), and increased valid benign-host summaries by **+13.4 percentage points** (`58.3%` to `71.7%`). Note that the summary metric is a heuristic and one example accounts for 1.7 percentage points.

## Evidence limits

These are historical evaluations. The assistant scoring rules have since changed. The available records do not establish that the public adapter uses the exact weights evaluated here.
