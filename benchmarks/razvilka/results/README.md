# razvilka results

Accuracy is correct top-one decisions divided by all items in the subset. Answered counts items with a valid decision. Prediction files contain one row per item, with `null` for unanswered requests. A dash marks a model without a verified complete run on that subset.

Run `python rescore.py` from this directory to reproduce the counts with the public scorer. [Dataset revision](https://huggingface.co/datasets/artemsnegirev/razvilka/tree/a212bcbe9b123c4469bcbb6f8efa1f685458dfb6) · [Model revisions and results](index.json)

## Short text

| Model | Top-1 accuracy | Answered | Reproduce |
| --- | ---: | ---: | --- |
| PelaAI/KnowLine-31B-Gen2 | 92.24% | 735/735 | [Predictions](knowline_31b/default.jsonl) · [Inference](../measurements/knowline_31b/inference.py) |
| google/gemini-decision-1-20261111 | 90.88% | 733/735 | [Predictions](gemini_decision_1/default.jsonl) · [Inference](../measurements/gemini_decision_1/inference.py) |
| typesafe/jev-1.14-20261014 | 90.34% | 735/735 | [Predictions](jev_1_14/default.jsonl) · [Inference](../measurements/jev_1_14/inference.py) |
| openai/gpt-6-luna-decisions-20261006 | 88.16% | 733/735 | [Predictions](gpt_6_luna_decisions/default.jsonl) · [Inference](../measurements/gpt_6_luna_decisions/inference.py) |
| 6E6E/ru-decision-4b | 85.99% | 735/735 | [Predictions](ru_decision_4b/default.jsonl) · [Inference](../measurements/ru_decision_4b/inference.py) |
| startlux-models/StartLux-Decision-v1.1-4B-Instant | 85.85% | 735/735 | [Predictions](startlux_4b/default.jsonl) · [Inference](../measurements/startlux_4b/inference.py) |
| Cloudflare/clef | — | — | — |
| Cloudflare/clef-flash | — | — | — |
| ai-forever/FRIDA-Decisions-V2-1.8B | — | — | — |
| ai-forever/FRIDA-Decisions-V2-28B-A2.5B | — | — | — |
| t-tech/T-Decision-1-0.8B | — | — | — |
| t-tech/T-Decision-1-27B | — | — | — |
| t-tech/T-Decision-1-2B | — | — | — |
| t-tech/T-Decision-1-4B | — | — | — |
| t-tech/T-Decision-1-9B | — | — | — |

## Long text

| Model | Top-1 accuracy | Answered | Reproduce |
| --- | ---: | ---: | --- |
| google/gemini-decision-1-20261111 | 75.39% | 4,602/4,603 | [Predictions](gemini_decision_1/long_text.jsonl) · [Inference](../measurements/gemini_decision_1/inference.py) |
| PelaAI/KnowLine-31B-Gen2 | 74.41% | 4,603/4,603 | [Predictions](knowline_31b/long_text.jsonl) · [Inference](../measurements/knowline_31b/inference.py) |
| typesafe/jev-1.14-20261014 | 71.76% | 4,603/4,603 | [Predictions](jev_1_14/long_text.jsonl) · [Inference](../measurements/jev_1_14/inference.py) |
| openai/gpt-6-luna-decisions-20261006 | 70.80% | 4,570/4,603 | [Predictions](gpt_6_luna_decisions/long_text.jsonl) · [Inference](../measurements/gpt_6_luna_decisions/inference.py) |
| ai-forever/FRIDA-Decisions-V2-28B-A2.5B | 70.65% | 4,603/4,603 | [Predictions](frida_28b/long_text.jsonl) · [Inference](../measurements/frida_28b/long.py) |
| startlux-models/StartLux-Decision-v1.1-4B-Instant | 68.39% | 4,603/4,603 | [Predictions](startlux_4b/long_text.jsonl) · [Inference](../measurements/startlux_4b/inference.py) |
| Cloudflare/clef | 65.07% | 4,381/4,603 | [Predictions](clef/long_text.jsonl) · [Inference](../measurements/clef/long.py) |
| t-tech/T-Decision-1-27B | 64.35% | 4,603/4,603 | [Predictions](t_decision_27b/long_text.jsonl) · [Inference](../measurements/t_decision_27b/inference.py) |
| t-tech/T-Decision-1-9B | 62.00% | 4,603/4,603 | [Predictions](t_decision_9b/long_text.jsonl) · [Inference](../measurements/t_decision_9b/inference.py) |
| t-tech/T-Decision-1-4B | 61.31% | 4,603/4,603 | [Predictions](t_decision_4b/long_text.jsonl) · [Inference](../measurements/t_decision_4b/inference.py) |
| Cloudflare/clef-flash | 59.64% | 4,381/4,603 | [Predictions](clef_flash/long_text.jsonl) · [Inference](../measurements/clef_flash/long.py) |
| 6E6E/ru-decision-4b | 57.79% | 4,245/4,603 | [Predictions](ru_decision_4b/long_text.jsonl) · [Inference](../measurements/ru_decision_4b/inference.py) |
| t-tech/T-Decision-1-2B | 56.64% | 4,603/4,603 | [Predictions](t_decision_2b/long_text.jsonl) · [Inference](../measurements/t_decision_2b/inference.py) |
| ai-forever/FRIDA-Decisions-V2-1.8B | 55.90% | 4,603/4,603 | [Predictions](frida_18b/long_text.jsonl) · [Inference](../measurements/frida_18b/long.py) |
| t-tech/T-Decision-1-0.8B | 50.49% | 4,603/4,603 | [Predictions](t_decision_0_8b/long_text.jsonl) · [Inference](../measurements/t_decision_0_8b/inference.py) |

## Image

| Model | Top-1 accuracy | Answered | Reproduce |
| --- | ---: | ---: | --- |
| ai-forever/FRIDA-Decisions-V2-28B-A2.5B | 80.99% | 4,030/4,030 | [Predictions](frida_28b/image.jsonl) · [Inference](../measurements/frida_28b/image.py) |
| google/gemini-decision-1-20261111 | 77.30% | 4,030/4,030 | [Predictions](gemini_decision_1/image.jsonl) · [Inference](../measurements/gemini_decision_1/inference.py) |
| t-tech/T-Decision-1-27B | 76.55% | 4,030/4,030 | [Predictions](t_decision_27b/image.jsonl) · [Inference](../measurements/t_decision_27b/inference.py) |
| typesafe/jev-1.14-20261014 | 75.83% | 4,030/4,030 | [Predictions](jev_1_14/image.jsonl) · [Inference](../measurements/jev_1_14/inference.py) |
| ai-forever/FRIDA-Decisions-V2-1.8B | 75.36% | 4,030/4,030 | [Predictions](frida_18b/image.jsonl) · [Inference](../measurements/frida_18b/image.py) |
| t-tech/T-Decision-1-9B | 74.59% | 4,030/4,030 | [Predictions](t_decision_9b/image.jsonl) · [Inference](../measurements/t_decision_9b/inference.py) |
| startlux-models/StartLux-Decision-v1.1-4B-Instant | 74.27% | 4,030/4,030 | [Predictions](startlux_4b/image.jsonl) · [Inference](../measurements/startlux_4b/inference.py) |
| t-tech/T-Decision-1-4B | 73.92% | 4,030/4,030 | [Predictions](t_decision_4b/image.jsonl) · [Inference](../measurements/t_decision_4b/inference.py) |
| openai/gpt-6-luna-decisions-20261006 | 70.60% | 4,024/4,030 | [Predictions](gpt_6_luna_decisions/image.jsonl) · [Inference](../measurements/gpt_6_luna_decisions/inference.py) |
| t-tech/T-Decision-1-2B | 69.70% | 4,030/4,030 | [Predictions](t_decision_2b/image.jsonl) · [Inference](../measurements/t_decision_2b/inference.py) |
| t-tech/T-Decision-1-0.8B | 63.35% | 4,030/4,030 | [Predictions](t_decision_0_8b/image.jsonl) · [Inference](../measurements/t_decision_0_8b/inference.py) |
| 6E6E/ru-decision-4b | — | — | — |
| Cloudflare/clef | — | — | — |
| Cloudflare/clef-flash | — | — | — |
| PelaAI/KnowLine-31B-Gen2 | — | — | — |
