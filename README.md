# FRIDA · Embeddings and structured decisions for Russian and English

**Replace your LLM classifier with a 30 ms encoder.** FRIDA-Decisions answers choice, scale, yes/no and ranking questions about a text and returns calibrated probabilities instead of generated text: routing, guardrails, zero-shot classification, reranking for RAG, tool choice for agents. FRIDA-Embeddings encodes text and images for semantic search.

[![GitHub stars](https://img.shields.io/github/stars/ai-forever/FRIDA?style=social)](https://github.com/ai-forever/FRIDA/stargazers) [![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE) [![Demo](https://img.shields.io/badge/%F0%9F%A4%97%20Demo-Spaces-FFD21E)](https://huggingface.co/spaces/ai-forever/FRIDA-Decisions) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ai-forever/FRIDA/blob/main/decisions/v1/notebooks/quickstart.ipynb) [![Habr article](https://img.shields.io/badge/Habr-article%20(RU)-65A3BE?logo=habr&logoColor=white)](https://habr.com/ru/companies/sberbank/articles/1092056/)

<p align="center">
  <img src="assets/razvilka-accuracy.png" width="760" alt="Accuracy on razvilka: FRIDA-Decisions with 823M parameters scores 0.893, Qwen3.5-35B-A3B used as a classifier scores 0.897, gpt-oss-20b scores 0.856.">
</p>

* **As accurate as a 35B LLM** on razvilka: 0.893 against 0.897, the difference is not significant (McNemar p = 0.84).
* **28–34 ms per request** on an RTX 5060 Ti; an int8 ONNX build runs on CPU without torch, an MLX build on Apple Silicon, and a vLLM server batches many users.
* **Always one of your options**, with its probability: no output parsing, no hallucinated labels. A new label set is a new JSON, not a new training run.

## Quickstart

```bash
pip install "frida-decisions[torch] @ git+https://github.com/ai-forever/FRIDA@decisions-v0.5.0"
```

```python
from frida_decisions import Judge

judge = Judge.from_pretrained("ai-forever/FRIDA-Decisions")   # GPU if available, else CPU

response = judge({
    "state": "Добрый день. Третий день не могу войти в личный кабинет: пишет, что пароль неверный, "
             "а письмо для сброса не приходит. Из-за этого не могу скачать счёт, срок оплаты завтра.",
    "questions": {
        "team":  {"type": "choice", "instructions": "В какую команду направить обращение?",
                  "criteria": {"auth": "доступ к аккаунту, вход, пароли",
                               "billing": "счета, оплата, возвраты",
                               "shipping": "доставка заказов"}},
        "angry": {"type": "noul", "instructions": "Автор раздражён?"},
    },
})
response["answers"]["team"]["choice"]     # "auth"
response["answers"]["angry"]["noul"]      # probability of "yes"
```

More: [FRIDA-Decisions V1 guide](decisions/v1/) · [Cookbook: 12 scenarios from routing to guardrails](decisions/v1/examples/) · [V2 inference](decisions/v2/inference/)

## Which model to use

| Model | Input | Use it for | Runs on |
| --- | --- | --- | --- |
| [FRIDA-Decisions](https://huggingface.co/ai-forever/FRIDA-Decisions) (823M) | text | classification, scoring, yes/no, reranking | GPU, CPU (int8 ONNX), Apple Silicon (MLX), vLLM |
| [FRIDA-Decisions-V2-1.8B](https://huggingface.co/ai-forever/FRIDA-Decisions-V2-1.8B) | text and images | the same decisions over text and images | vLLM, Transformers |
| [FRIDA-Decisions-V2-28B-A2.5B](https://huggingface.co/ai-forever/FRIDA-Decisions-V2-28B-A2.5B) | text and images | the same, a mixture-of-experts model with 2.5B active parameters | vLLM, Transformers |
| [FRIDA-Embeddings-V2-2B](https://huggingface.co/ai-forever/FRIDA-Embeddings-V2-2B) | text and images | retrieval with dense and token-level embeddings | sentence-transformers, vLLM, SGLang |
| [FRIDA](https://huggingface.co/ai-forever/FRIDA) (2025) | text | the original Russian–English embeddings for semantic search | sentence-transformers |

Guides: [Decisions V2 inference](decisions/v2/inference/) · [Embeddings](embeddings/) · Habr articles (RU): [FRIDA-Decisions](https://habr.com/ru/companies/sberbank/articles/1092056/), [FRIDA](https://habr.com/ru/companies/sberdevices/articles/909924/)

## Benchmarks

- [**razvilka**](benchmarks/razvilka/) was released alongside the original FRIDA-Decisions in October 2026. It evaluates structured decisions on 735 Russian-language examples across 15 tasks. [Dataset](https://huggingface.co/datasets/artemsnegirev/razvilka) · [Evaluation notebook](benchmarks/razvilka/run_razvilka.ipynb)
- [**ruMTEB**](https://huggingface.co/collections/ai-forever/ru-mteb) evaluates Russian-language text embeddings across seven task categories, including retrieval, classification and clustering.
  Snegirev et al. (NAACL 2025), [*The Russian-focused embedders’ exploration: ruMTEB benchmark and Russian embedding model design*](https://aclanthology.org/2025.naacl-long.12/). [BibTeX](https://aclanthology.org/2025.naacl-long.12.bib)

## Community

Unofficial builds and ports by the community — thank you:

- GGUF: [FRIDA-Decisions-V2-1.8B-GGUF](https://huggingface.co/amekhrishvili/FRIDA-Decisions-V2-1.8B-GGUF), [FRIDA-Decisions-V2-28B-A2.5B-GGUF](https://huggingface.co/amekhrishvili/FRIDA-Decisions-V2-28B-A2.5B-GGUF)
- V2 28B on Apple Silicon through llama-server: [yosuke-yuikimatsu/frida-v2-gguf-mac](https://github.com/yosuke-yuikimatsu/frida-v2-gguf-mac)
- The MLX backend was contributed by [@akolotov](https://github.com/akolotov)

Built something with FRIDA? Open a pull request or an issue — see [CONTRIBUTING.md](CONTRIBUTING.md).

## News

- **28 November 2026** · FRIDA V2 adds FRIDA-Embeddings-V2-2B for text and image retrieval and two multimodal FRIDA-Decisions models, 1.8B and 28B-A2.5B.
- **8 October 2026** · The first FRIDA-Decisions model introduced structured decisions over text.
- **20 May 2025** · The original FRIDA model introduced Russian–English text embeddings for semantic search.

---

If FRIDA saves you an LLM call, a ⭐ helps others find it.

[![Star History Chart](https://api.star-history.com/svg?repos=ai-forever/FRIDA&type=Date)](https://star-history.com/#ai-forever/FRIDA&Date)

<p align="center">
  <img src="assets/frida-mascot.jpg" width="240" alt="The FRIDA mascot holds up a bar chart and a check mark.">
</p>

[MIT license](LICENSE) · [Sber AI R&D showcase](https://mlrnd.ru/)
