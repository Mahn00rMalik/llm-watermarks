# LLM Watermarks: Explained, Attacked, and Measured

An independent reimplementation of the three watermarking schemes from Kirchenbauer et al.,
["A Watermark for Large Language Models"](https://arxiv.org/abs/2301.10226) (2023), plus a small attack lab
built on top of it: insert, delete or substitute words in watermarked text and see exactly how much
detection signal survives.

- 🧪 **Live app:** [huggingface.co/spaces/MahnoorMalik/watermark-for-llms](https://huggingface.co/spaces/MahnoorMalik/watermark-for-llms)
- 📖 **Website (paper explainer + attack results):** [mahn00rmalik.github.io/llm-watermarks](https://mahn00rmalik.github.io/llm-watermarks/)
- 📄 **Original paper:** [arXiv:2301.10226](https://arxiv.org/abs/2301.10226)
- 💻 **Original authors' code:** [github.com/jwkirchenbauer/lm-watermarking](https://github.com/jwkirchenbauer/lm-watermarking)

## What's in here

- **`watermark_lab.py`** — the three watermarking algorithms, the three attacks, a z-score detector, and a
  CLI experiment runner that generates a full report (`results.md`, `results.json`, `samples.jsonl`,
  `examples.html`, `plot.png`).
- **`watermark_app.py`** — a Gradio UI over the same code: generate watermarked text, attack it, detect it,
  and sweep an attack budget, all interactively.
- **`results/`** — the output of a full experiment run (24 prompts × 3 algorithms × 3 attacks × 3 attack
  budgets, with oracle-model perplexity scoring), plus the two write-ups built from it.
- **`docs/`** — the same website files as `results/`, published via GitHub Pages (see below).

## How this differs from the original implementation

This is **not** a fork and does not import or call the original authors' code
(`watermark_processor.py` / `extended_watermark_processor.py`) — everything here is written directly from
the paper's algorithm descriptions. A few concrete differences:

1. **All three algorithms, side by side.** The original processor code only ever implements the *soft* red
   list (Algorithm 2's `+δ` logit bias). This repo also implements the *hard* red list (Algorithm 1, a
   true `-inf` mask on red tokens) and the *robust private / self-hash* scheme (Algorithm 3), so all three
   can be compared directly under the same conditions.
2. **Secret key scoped to match the paper.** The paper states Algorithms 1 and 2 are designed to be
   *public* (Section 5) — only Algorithm 3 uses a secret key (a keyed PRF). This implementation enforces
   that: `RedListWatermark` (Alg 1/2) takes no key at all; only `SelfHashWatermark` (Alg 3) does.
3. **Built-in attacks and a sweep.** Three attacks (insertion, deletion, substitution) are implemented
   using a secondary "attacker" language model to propose plausible replacement/inserted words, plus a
   budget sweep (`eps`) that traces out detection rate and mean z-score as the attack gets stronger — none
   of this exists in the original repo's core processor files.
4. **One command, a full report.** `watermark_lab.py` runs generation, every attack, detection scoring
   (z-score, TPR, ROC-AUC) and oracle perplexity in one pass and writes a complete report, rather than the
   original repo's single-algorithm interactive demo (`demo_watermark.py`).

## Running it locally

```bash
git clone https://github.com/Mahn00rMalik/llm-watermarks.git
cd llm-watermarks
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

**Interactive app** (generate / attack / detect / sweep in a browser):

```bash
python watermark_app.py
# then open http://127.0.0.1:7860
```

**CLI experiment** (reproduces what's in `results/`):

```bash
python watermark_lab.py --quick                       # ~5–10 min smoke test, 3 prompts, no perplexity
python watermark_lab.py --num-samples 24 --out-dir results   # the full run shipped in this repo
```

The full run is CPU-only by default and can take well over an hour (longer with perplexity scoring
enabled, since it loads a second, larger oracle model). Useful flags:

| Flag | Meaning |
|---|---|
| `--algorithms 1 2 3` | which watermarking algorithms to test |
| `--attacks insertion deletion substitution` | which attacks to run |
| `--eps 0.1 0.3 0.5` | attack budgets (fraction of words edited) |
| `--no-ppl` | skip oracle perplexity scoring (much faster) |
| `--out-dir results` | where the report gets written |

Run `python watermark_lab.py --help` for the full list.

## Deploying the website (GitHub Pages)

The `docs/` folder is a self-contained copy of the website (same files as `results/`) so GitHub Pages can
serve it directly. In the repo's **Settings → Pages**, set **Source** to *Deploy from a branch*, branch
`main`, folder `/docs`. The site will then be live at
[mahn00rmalik.github.io/llm-watermarks](https://mahn00rmalik.github.io/llm-watermarks/).

## Citation

If you use this, please also cite the original paper this project is built on:

> Kirchenbauer, J., Geiping, J., Wen, Y., Katz, J., Miers, I., & Goldstein, T. (2023).
> *A Watermark for Large Language Models.* [arXiv:2301.10226](https://arxiv.org/abs/2301.10226)
