# OptiLM

**Efficient LLM inference, adaptation and compression**

A notebook-based experimental project by Preet Patel, developed for CS781 Assignment 4. Original course scaffolding, references and usage declaration are retained in the notebook. This is an academic portfolio snapshot, not a standalone deployment service.

## Architecture

```mermaid
flowchart TD
 A[Pretrained language models] --> B[Decoding and inference]
 A --> C[GPT-2 sentiment classification]
 A --> D[Qwen prompting and instruction tuning]
 C --> E[Soft prompts / adapters / LoRA / LoRMA]
 D --> F[NF4 QLoRA]
 F --> G[DistilGPT-2 student]
 B --> H[Evaluation]
 E --> H
 G --> H
```

## Modules

| File | Focus |
|---|---|
| `q1_decoding.py` | Sampling, beam search, KV caching, speculative decoding |
| `q2_classifier.py` | GPT-2 transfer learning |
| `q3_prompting.py` | Label parsing and self-consistency helpers; prompting workflows in notebook |
| `q4_peft.py` | Soft prompts, adapters, LoRA, LoRMA |
| `q5_qlora.py` | Quantization and instruction tuning |
| `q6_distill.py` | Distillation loss and student reload |
| `notebook.ipynb` | Full experiments, saved outputs and analysis |

## Recorded results

These figures are transcribed from the notebook synthesis, not independently rerun.

| Experiment | Recorded result |
|---|---|
| Speculative decoding benchmark | 0.2900 s → 0.0756 s (3.84×) |
| Matched FP16 / NF4 pilot peak training memory | 4469.86 / 3071.26 MB |
| LoRA trainable parameters | 296,450 / 124,441,346 |
| DistilGPT-2 student | 81.91M parameters |
| Full-test CE / KD student accuracy (224 reviews) | 87.05% / 88.39% |

### Common IMDb prompt-test subset (42 reviews)

| Method | Accuracy | Macro-F1 |
|---|---:|---:|
| Zero-shot | 78.57% | 0.7796 |
| Few-shot | 83.33% | 0.8421 |
| Full GPT-2 | 83.33% | 0.8309 |
| Soft prompt | 71.43% | 0.7117 |
| Adapter | 83.33% | 0.8325 |
| LoRA | 83.33% | 0.8332 |
| LoRMA | 88.10% | 0.8809 |
| Untuned FP16 Qwen | 92.86% | 0.9285 |
| NF4 QLoRA final | 90.48% | 0.9048 |
| CE student | 88.10% | 0.8803 |
| KD student | 85.71% | 0.8568 |

The notebook uses a single seed and a small common subset. Generated labels and restricted scoring differ. KD improves full-test accuracy but not common-subset accuracy. KV caching was slower in the recorded benchmark. CPU deployment was not benchmarked.

## Reproduction

Open `notebook.ipynb` to inspect saved outputs. For execution, obtain the authorized original A4 student package (`common.py`, helpers, data download script and graders), the A3 Q5 checkpoint and tokenizer dependencies, and follow notebook Section 0 on a supported GPU runtime. The included requirements are an indicative, unpinned dependency list; use the original course environment for reproduction. The six extracted modules retain their original filenames and are not standalone without the required helpers.

Datasets, model weights, teacher caches, grading artifacts and course helper files were not supplied and are not included. Python syntax was checked for the six extracted modules; training and autograders were not rerun. This archive is not the official assignment submission ZIP.

## References and attribution

See the notebook for course attribution and full references, including [Speculative Decoding](https://arxiv.org/abs/2211.17192), [LoRA](https://arxiv.org/abs/2106.09685), [QLoRA](https://arxiv.org/abs/2305.14314), and [Knowledge Distillation](https://arxiv.org/abs/1503.02531).

Keep this repository private unless the instructor permits publication of assignment solutions and course materials. No open-source license is asserted over third-party course content.
