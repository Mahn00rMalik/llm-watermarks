"""Attack the three watermarking algorithms of "A Watermark for Large Language Models"
(Kirchenbauer et al., 2023, https://arxiv.org/abs/2301.10226) with the three attack
types described in Section 7 of the paper.

Watermarks (all use gamma = 0.5 by default so they are directly comparable):
  Alg 1  Hard red list         - public: green list seeded by a hash of the previous token alone
                                 (no secret key), red tokens are never sampled.
  Alg 2  Soft red list         - public, same green list as Alg 1, but green logits only get a
                                 bias of +delta.
  Alg 3  Robust private (self-hash) - private: a token's colour depends on itself and one of the h
                                 previous tokens, picked by a keyed PRF (i* = argmin_i F_K(s_t, s_{t-i})).
                                 This is the only one of the three that takes the secret key.
                                 The paper states it as a greedy sampler; here sampling uses the
                                 Gumbel-max trick, so temperature 0 recovers the paper's greedy rule.

Attacks (budget eps = fraction of the words in the text that get edited):
  insertion     insert eps*W words that an attacker LM considers plausible at random positions.
  deletion      delete eps*W random words.
  substitution  replace eps*W random words with the attacker LM's most likely *different* word
                (a decoder-only stand-in for the paper's T5 span-replacement attack, Sec. 7.1).
                Replacements are proposed from one forward pass over the original text.

For every (algorithm, attack, eps) we report the mean z-score, the detection rate at z > threshold
(TPR), ROC-AUC against un-watermarked text from the same model, and the perplexity under a larger
oracle model.

Defaults run on a CPU: Qwen/Qwen2.5-0.5B generates and attacks, Qwen/Qwen3-1.7B is the oracle.

    python watermark_lab.py --quick            # ~5-10 minute smoke test
    python watermark_lab.py                    # full run (about an hour on a 4-core CPU)
    python watermark_lab.py --no-ppl --num-samples 50

Outputs go to --out-dir (default attack_results/): results.md, results.json, samples.jsonl,
examples.html (tokens coloured green/red) and plot.png (if matplotlib is installed).
"""

from __future__ import annotations

import argparse
import html
import json
import math
import os
import random
import re
import time
from functools import lru_cache

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MASK64 = (1 << 64) - 1

DEFAULT_PROMPTS = [
    "The city council voted on Tuesday night to approve a new budget that includes funding for road repairs, two new libraries and an expanded bus network. Supporters said the plan",
    "Researchers at a university marine laboratory have discovered that coral reefs in warmer waters are adapting faster than expected. The team spent three years collecting samples and",
    "After months of negotiations, the two technology companies announced a merger that would create one of the largest software firms in Europe. Analysts expect the deal to",
    "Farmers across the region are bracing for another dry summer as reservoir levels fall well below their seasonal average. Local officials have asked residents to",
    "The museum's new exhibition brings together more than two hundred paintings from private collections that have never been shown to the public. The curator explained that",
    "A small bakery on the corner of Main Street has become an unlikely tourist attraction after a video of its owner went viral. Every morning, a line of visitors",
    "The national football team secured a place in the final after a dramatic penalty shootout on Saturday evening. The coach told reporters after the match that",
    "Scientists have long debated why some birds migrate thousands of miles each year while closely related species stay put. A new study published this week suggests",
    "Electric scooters have flooded the streets of many large cities over the past few years, and not everyone is happy about it. In a recent survey, residents",
    "The school district announced that it will extend the school day by thirty minutes starting next fall. Parents and teachers have mixed feelings about the change, with some",
    "A powerful storm swept through the coastal towns overnight, knocking out power to thousands of homes and flooding several streets. Emergency crews worked through the night to",
    "The startup, founded by two former engineers, says its new battery can charge an electric car in under ten minutes. Investors have poured millions into the company, but",
    "For the first time in decades, the old railway station downtown will reopen to passengers. The restoration project took nearly five years and cost",
    "Hospitals in the area are reporting a sharp rise in seasonal flu cases, and doctors are urging people to get vaccinated. According to health officials,",
    "The annual food festival returned this weekend with more than one hundred stalls offering dishes from around the world. Organizers estimated that",
    "A group of volunteers has spent the summer cleaning up the river that runs through the center of town. What started as a weekend project",
    "Housing prices in the capital rose again last quarter, putting home ownership further out of reach for many young families. Economists say the main reason",
    "The space agency confirmed that its latest probe has entered orbit around the planet after a journey of nearly seven years. Engineers cheered as the first signals",
    "The local orchestra is celebrating its fiftieth anniversary with a season of free concerts in parks across the city. The conductor said the idea was to",
    "A new law requiring restaurants to display calorie counts on their menus takes effect next month. Restaurant owners have raised concerns about the cost, while",
    "Archaeologists working near the old harbor have uncovered the remains of a merchant ship that sank more than five hundred years ago. The cargo, which included",
    "The airline said it would cancel dozens of flights over the holiday weekend because of a shortage of pilots. Travelers who had booked tickets were told",
    "The public library has launched a program that lets residents borrow tools, musical instruments and even camping gear. Since it started in the spring,",
    "Wildlife officials say the population of gray wolves in the northern forests has doubled over the past decade. Ranchers in the area, however,",
]


def splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK64
    return x ^ (x >> 31)


def sample(scores: torch.Tensor, gen: torch.Generator, temperature: float) -> int:
    if temperature == 0:
        return int(scores.argmax())
    return int(torch.multinomial(F.softmax(scores, dim=-1), 1, generator=gen))


def gumbel_scores(logits: torch.Tensor, gen: torch.Generator, temperature: float) -> torch.Tensor:
    """logits/T + Gumbel noise: the argmax of this is an exact sample from softmax(logits/T)."""
    if temperature == 0:
        return logits.clone()
    u = torch.rand(logits.shape, generator=gen).clamp_(1e-10, 1 - 1e-10)
    return logits / temperature - torch.log(-torch.log(u))


# ----------------------------------------------------------------------------------------------
# Watermarks
# ----------------------------------------------------------------------------------------------


class Unwatermarked:
    name = "Unwatermarked"

    def __init__(self, temperature: float):
        self.temperature = temperature

    def choose(self, ids: list[int], logits: torch.Tensor, gen: torch.Generator) -> int:
        scores = logits / self.temperature if self.temperature else logits
        return sample(scores, gen, self.temperature)


class RedListWatermark:
    """Algorithms 1 (hard=True) and 2 (hard=False): green list seeded by the previous token alone.

    Public watermark, per the paper (Sec. 5: "the watermark algorithms above are designed to be
    public") -- unlike Algorithm 3, this hash takes no secret key."""

    def __init__(self, vocab_size: int, gamma: float, delta: float, hard: bool, temperature: float):
        self.vocab_size, self.gamma, self.delta = vocab_size, gamma, delta
        self.hard, self.temperature = hard, temperature
        self.name = "Alg 1: Hard red list" if hard else "Alg 2: Soft red list"
        self.min_prefix = 1
        self.green_mask = lru_cache(maxsize=512)(self._green_mask)

    def _green_mask(self, prev_token: int) -> torch.Tensor:
        gen = torch.Generator().manual_seed(splitmix64(prev_token))
        perm = torch.randperm(self.vocab_size, generator=gen)
        mask = torch.zeros(self.vocab_size, dtype=torch.bool)
        mask[perm[: int(self.gamma * self.vocab_size)]] = True
        return mask

    def choose(self, ids, logits, gen):
        mask = self.green_mask(ids[-1])
        scores = logits / self.temperature if self.temperature else logits.clone()
        if self.hard:
            scores = scores.masked_fill(~mask, float("-inf"))
        else:
            scores = scores + self.delta * mask
        return sample(scores, gen, self.temperature)

    def colours(self, ids: list[int]) -> list[bool | None]:
        return [None] + [bool(self.green_mask(ids[t - 1])[ids[t]]) for t in range(1, len(ids))]


class SelfHashWatermark:
    """Algorithm 3: robust private watermarking with window h and a keyed PRF (gamma is 1/2)."""

    def __init__(self, delta: float, h: int, key: int, temperature: float):
        self.name = "Alg 3: Robust private (self-hash)"
        self.gamma, self.delta, self.h, self.key, self.temperature = 0.5, delta, h, key, temperature
        self.min_prefix = h

    def prf(self, a: int, b: int) -> int:
        return splitmix64(self.key ^ splitmix64((a << 32) ^ b))

    def is_green(self, prefix: list[int], token: int) -> bool:
        h_star = min(self.prf(token, prefix[-i]) for i in range(1, self.h + 1))
        return splitmix64(h_star) & 1 == 1

    def choose(self, ids, logits, gen):
        scores = gumbel_scores(logits, gen, self.temperature)
        order = scores.topk(256).indices.tolist()
        top = scores[order[0]]
        for k, token in enumerate(order[:-1]):
            if self.is_green(ids, token):
                return token
            if scores[order[k + 1]] < top - self.delta:
                return order[0]  # give up: keep the best (red) token
        return order[0]

    def colours(self, ids):
        return [None] * self.h + [self.is_green(ids[:t], ids[t]) for t in range(self.h, len(ids))]


def z_score(colours: list[bool | None], gamma: float) -> tuple[float, float]:
    scored = [c for c in colours if c is not None]
    T = len(scored)
    if T == 0:
        return 0.0, 0.0
    green = sum(scored)
    return (green - gamma * T) / math.sqrt(T * gamma * (1 - gamma)), green / T


# ----------------------------------------------------------------------------------------------
# Generation
# ----------------------------------------------------------------------------------------------


@torch.no_grad()
def generate(model, prompt_ids: list[int], max_new_tokens: int, chooser, banned: torch.Tensor, seed: int) -> list[int]:
    gen = torch.Generator().manual_seed(seed)
    ids = list(prompt_ids)
    out = model(torch.tensor([ids]), use_cache=True)
    new = []
    for _ in range(max_new_tokens):
        logits = out.logits[0, -1].float()
        logits[banned] = float("-inf")  # no EOS / special tokens, so every text has the full length
        token = chooser.choose(ids, logits, gen)
        ids.append(token)
        new.append(token)
        out = model(torch.tensor([[token]]), cache=out.cache, use_cache=True)
    return new


# ----------------------------------------------------------------------------------------------
# Attacks
# ----------------------------------------------------------------------------------------------

WORD = re.compile(r"[A-Za-z]+")


class Attacker:
    """Proposes words with a (public, weaker) causal LM, one forward pass per text."""

    def __init__(self, model, tokenizer):
        self.model, self.tok = model, tokenizer
        vocab_size = model.get_output_embeddings().weight.shape[0]
        self.word_with_space = torch.zeros(vocab_size, dtype=torch.bool)
        self.word_no_space = torch.zeros(vocab_size, dtype=torch.bool)
        self.decoded = {}
        for i in range(len(tokenizer)):
            m = re.fullmatch(r"( ?)([A-Za-z]{2,})", tokenizer.decode([i]))
            if m:
                (self.word_with_space if m.group(1) else self.word_no_space)[i] = True
                self.decoded[i] = m.group(2)

    @torch.no_grad()
    def attack(self, text: str, kind: str, eps: float, rng: random.Random) -> tuple[str, int]:
        words = list(WORD.finditer(text))
        budget = round(eps * len(words))
        if budget == 0:
            return text, 0
        order = list(range(1, len(words)))
        rng.shuffle(order)
        if kind == "deletion":
            return self._splice(text, [(words[i].start(), words[i].end(), None) for i in order[:budget]]), budget

        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        offsets = enc["offset_mapping"]
        logits = self.model(torch.tensor([enc["input_ids"]])).logits[0].float()
        edits = []
        for i in order:
            if len(edits) == budget:
                break
            w = words[i]
            j = next((j for j, (_, end) in enumerate(offsets) if end > w.start()), None)
            if j is None or j == 0 or offsets[j][0] not in (w.start() - 1, w.start()):
                continue  # word does not start at a token boundary
            allowed = self.word_with_space if offsets[j][0] == w.start() - 1 else self.word_no_space
            scores = logits[j - 1].masked_fill(~allowed, float("-inf"))
            cand = next((self.decoded[t] for t in scores.topk(10).indices.tolist()
                         if t in self.decoded and self.decoded[t].lower() != w.group().lower()), None)
            if cand is None:
                continue
            if w.group()[0].isupper():
                cand = cand[0].upper() + cand[1:]
            if kind == "substitution":
                edits.append((w.start(), w.end(), cand))
            else:  # insertion: put the new word in front of the original one
                edits.append((w.start(), w.start(), cand + " "))
        return self._splice(text, edits), len(edits)

    @staticmethod
    def _splice(text: str, edits: list[tuple[int, int, str | None]]) -> str:
        for start, end, new in sorted(edits, reverse=True):
            if new is None:  # deletion: also drop one neighbouring space
                if end < len(text) and text[end] == " ":
                    end += 1
                elif start > 0 and text[start - 1] == " ":
                    start -= 1
                new = ""
            text = text[:start] + new + text[end:]
        return text


# ----------------------------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------------------------


def auc(positives: list[float], negatives: list[float]) -> float:
    if not positives or not negatives:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in positives for n in negatives)
    return wins / (len(positives) * len(negatives))


@torch.no_grad()
def perplexity(model, tok, prompt: str, text: str) -> float:
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    c = tok(text, add_special_tokens=False)["input_ids"]
    logits = model(torch.tensor([p + c])).logits[0, len(p) - 1 : -1].float()
    return math.exp(F.cross_entropy(logits, torch.tensor(c)).item())


def mean(xs):
    xs = [x for x in xs if x is not None and not math.isnan(x)]
    return sum(xs) / len(xs) if xs else float("nan")


def std(xs):
    m = mean(xs)
    return math.sqrt(mean([(x - m) ** 2 for x in xs])) if xs else float("nan")


# ----------------------------------------------------------------------------------------------
# Reports
# ----------------------------------------------------------------------------------------------


def write_markdown(path, args, rows, fpr):
    lines = [
        "# Watermark attack results",
        "",
        f"Generator `{args.generator}`, attacker `{args.attacker}`, oracle `{args.oracle if not args.no_ppl else 'n/a'}`. "
        f"{args.num_samples} prompts, {args.max_new_tokens} new tokens each, temperature {args.temperature}, "
        f"gamma {args.gamma}, delta {args.delta}, h {args.context_width} (Alg 3), detection threshold z > {args.z_threshold}.",
        "",
        "TPR = fraction of watermarked texts still detected. AUC = ROC-AUC vs. un-watermarked texts. "
        "eps = fraction of words edited.",
        "",
        "| Algorithm | Attack | eps | words edited | mean z (± std) | green fraction | TPR | AUC | oracle PPL |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['algorithm']} | {r['attack']} | {r['eps']:.2f} | {r['edits']:.1f} | {r['mean_z']:.2f} ± {r['std_z']:.2f} "
            f"| {r['green_fraction']:.2f} | {r['tpr']:.2f} | {r['auc']:.3f} | {r['ppl']:.2f} |"
        )
    lines += ["", "## Un-watermarked baseline", "", "| Detector | mean z | false-positive rate | oracle PPL |", "|---|---|---|---|"]
    for name, v in fpr.items():
        lines.append(f"| {name} | {v['mean_z']:.2f} | {v['fpr']:.2f} | {v['ppl']:.2f} |")

    lines += ["", "## Detection rate (TPR) at a glance", ""]
    attacks = sorted({(r["attack"], r["eps"]) for r in rows if r["attack"] != "none"}, key=lambda x: (x[0], x[1]))
    lines.append("| Algorithm | none | " + " | ".join(f"{a} {e:.1f}" for a, e in attacks) + " |")
    lines.append("|---" * (len(attacks) + 2) + "|")
    for alg in dict.fromkeys(r["algorithm"] for r in rows):
        get = {(r["attack"], r["eps"]): r["tpr"] for r in rows if r["algorithm"] == alg}
        lines.append(f"| {alg} | {get[('none', 0.0)]:.2f} | " + " | ".join(f"{get[k]:.2f}" for k in attacks) + " |")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def coloured_html(tok, ids, colours):
    parts = []
    for i, c in zip(ids, colours):
        cls = "n" if c is None else ("g" if c else "r")
        parts.append(f'<span class="{cls}">{html.escape(tok.decode([i]))}</span>')
    return "".join(parts)


def write_examples(path, tok, prompt, examples):
    css = """
    body{font-family:system-ui,sans-serif;max-width:900px;margin:2rem auto;padding:0 16px;line-height:1.6;background:#fff;color:#222}
    .g{background:#c8f0c8}.r{background:#f6c6c6}.n{color:#777}
    .box{border:1px solid #ddd;border-radius:6px;padding:.8rem;margin:.5rem 0 1.5rem;white-space:pre-wrap}
    h3{margin-bottom:.2rem}.meta{color:#555;font-size:.9rem}
    @media (prefers-color-scheme: dark){body{background:#16181c;color:#ddd}.g{background:#1f5c2a}.r{background:#6b2525}.box{border-color:#444}.meta{color:#aaa}}
    """
    body = [f"<h1>Watermark attack examples</h1><p><b>Prompt:</b> {html.escape(prompt)}</p>",
            '<p class="meta">Green = token in its green list, red = red list, grey = not scored.</p>']
    for alg, items in examples.items():
        body.append(f"<h2>{html.escape(alg)}</h2>")
        for label, ids, colours, z in items:
            body.append(f'<h3>{html.escape(label)}</h3><div class="meta">z = {z:.2f}</div>'
                        f'<div class="box">{coloured_html(tok, ids, colours)}</div>')
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"<!doctype html><html><head><meta charset='utf-8'><title>Watermark attacks</title>"
                f"<style>{css}</style></head><body>{''.join(body)}</body></html>")


def write_plot(path, rows, z_threshold):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed, skipping plot.png (pip install matplotlib)")
        return False
    attacks = list(dict.fromkeys(r["attack"] for r in rows if r["attack"] != "none"))
    if not attacks:
        return False
    fig, axes = plt.subplots(1, len(attacks), figsize=(5 * len(attacks), 4.5), sharey=True, squeeze=False)
    axes = axes[0]
    for ax, attack in zip(axes, attacks):
        for alg in dict.fromkeys(r["algorithm"] for r in rows):
            pts = sorted((r["eps"], r["mean_z"]) for r in rows if r["algorithm"] == alg and r["attack"] in ("none", attack))
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=alg)
        ax.axhline(z_threshold, color="gray", linestyle="--", linewidth=1, label=f"z = {z_threshold}")
        ax.set_title(f"{attack.capitalize()} attack")
        ax.set_xlabel("attack budget eps (fraction of words edited)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("mean z-score")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"wrote {path}")
    return True


# ----------------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------------


ATTACKS = ["insertion", "deletion", "substitution"]


@lru_cache(maxsize=3)
def load_model(name):
    print(f"loading {name} ...")
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).eval()
    return model, tok


@lru_cache(maxsize=2)
def load_attacker(name):
    return Attacker(*load_model(name))


def banned_token_ids(model, tok) -> torch.Tensor:
    vocab_size = model.get_output_embeddings().weight.shape[0]
    banned = set(tok.get_added_vocab().values()) | set(tok.all_special_ids) | set(range(len(tok), vocab_size))
    return torch.tensor(sorted(banned), dtype=torch.long)


def build_algorithms(vocab_size, gamma, delta, h, key, temperature, which=(1, 2, 3)):
    algorithms = {
        1: lambda: RedListWatermark(vocab_size, gamma, delta, hard=True, temperature=temperature),
        2: lambda: RedListWatermark(vocab_size, gamma, delta, hard=False, temperature=temperature),
        3: lambda: SelfHashWatermark(delta, h, key, temperature=temperature),
    }
    return [algorithms[i]() for i in which]


def print_log(message, fraction=None):
    print(message)


def run_experiment(args, prompts=None, log=print_log):
    """Generate, attack, detect and score. `prompts` overrides args.prompts_file / the built-in prompts."""
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    start = time.time()

    if prompts is None:
        prompts = DEFAULT_PROMPTS
        if args.prompts_file:
            with open(args.prompts_file, encoding="utf-8") as f:
                prompts = [line.strip() for line in f if line.strip()]
    prompts = [prompts[i % len(prompts)] for i in range(args.num_samples)]

    log(f"loading {args.generator}", 0.0)
    gen_model, tok = load_model(args.generator)
    vocab_size = gen_model.get_output_embeddings().weight.shape[0]
    banned = banned_token_ids(gen_model, tok)
    algorithms = build_algorithms(vocab_size, args.gamma, args.delta, args.context_width, args.key,
                                  args.temperature, args.algorithms)
    baseline = Unwatermarked(args.temperature)
    attacks = args.attacks

    total_ppl = 0 if args.no_ppl else len(prompts) * (1 + len(algorithms) * (1 + len(attacks) * len(args.eps)))
    total = len(prompts) * (1 + len(algorithms)) + len(algorithms) * len(prompts) + total_ppl
    done = 0

    # 1. Generate un-watermarked and watermarked continuations for every prompt.
    samples = []
    for i, prompt in enumerate(prompts):
        prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        sample_seed = args.seed * 100003 + i
        entry = {"prompt": prompt, "texts": {}}
        for chooser in [baseline] + algorithms:
            t0 = time.time()
            ids = generate(gen_model, prompt_ids, args.max_new_tokens, chooser, banned, sample_seed)
            entry["texts"][chooser.name] = tok.decode(ids, skip_special_tokens=True)
            done += 1
            log(f"[{i + 1}/{len(prompts)}] generated {chooser.name:<36} ({time.time() - t0:.1f}s)", done / total)
        samples.append(entry)

    # 2. Attack every watermarked text and run the detectors.
    attacker = load_attacker(args.attacker)
    retok = lambda text: tok(text, add_special_tokens=False)["input_ids"]
    records = []  # (alg, attack, eps, sample index, text, z, green fraction, edits)
    for alg in algorithms:
        for i, entry in enumerate(samples):
            text = entry["texts"][alg.name]
            z, gf = z_score(alg.colours(retok(text)), alg.gamma)
            records.append((alg.name, "none", 0.0, i, text, z, gf, 0))
            for attack in attacks:
                for eps in args.eps:
                    rng = random.Random(f"{args.seed}-{i}-{alg.name}-{attack}-{eps}")
                    attacked, edits = attacker.attack(text, attack, eps, rng)
                    z, gf = z_score(alg.colours(retok(attacked)), alg.gamma)
                    records.append((alg.name, attack, eps, i, attacked, z, gf, edits))
            done += 1
            log(f"attacked {alg.name} sample {i + 1}/{len(samples)}", done / total)

    negatives = {}
    for alg in algorithms:
        negatives[alg.name] = [z_score(alg.colours(retok(e["texts"][baseline.name])), alg.gamma)[0] for e in samples]

    # 3. Perplexity of every text under the oracle model.
    ppl = {}
    if not args.no_ppl:
        log(f"loading {args.oracle}", done / total)
        oracle, oracle_tok = load_model(args.oracle)
        todo = [(baseline.name, "none", 0.0, i, e["texts"][baseline.name]) for i, e in enumerate(samples)]
        todo += [r[:5] for r in records]
        for n, (alg_name, attack, eps, i, text) in enumerate(todo):
            ppl[(alg_name, attack, eps, i)] = perplexity(oracle, oracle_tok, samples[i]["prompt"], text)
            done += 1
            if (n + 1) % 25 == 0 or n + 1 == len(todo):
                log(f"perplexity {n + 1}/{len(todo)}", done / total)

    # 4. Aggregate and write reports.
    rows = []
    for alg in algorithms:
        for attack, eps in [("none", 0.0)] + [(a, e) for a in attacks for e in args.eps]:
            group = [r for r in records if r[0] == alg.name and r[1] == attack and r[2] == eps]
            zs = [r[5] for r in group]
            rows.append({
                "algorithm": alg.name, "attack": attack, "eps": eps,
                "edits": mean([r[7] for r in group]),
                "mean_z": mean(zs), "std_z": std(zs),
                "green_fraction": mean([r[6] for r in group]),
                "tpr": mean([z > args.z_threshold for z in zs]),
                "auc": auc(zs, negatives[alg.name]),
                "ppl": mean([ppl.get((alg.name, attack, eps, r[3]), float("nan")) for r in group]),
            })
    fpr = {
        alg.name: {
            "mean_z": mean(negatives[alg.name]),
            "fpr": mean([z > args.z_threshold for z in negatives[alg.name]]),
            "ppl": mean([ppl.get((baseline.name, "none", 0.0, i), float("nan")) for i in range(len(samples))]),
        }
        for alg in algorithms
    }

    paths = {name: os.path.join(args.out_dir, name)
             for name in ["results.md", "results.json", "samples.jsonl", "examples.html", "plot.png"]}
    write_markdown(paths["results.md"], args, rows, fpr)
    with open(paths["results.json"], "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "rows": rows, "unwatermarked": fpr}, f, indent=2)
    with open(paths["samples.jsonl"], "w", encoding="utf-8") as f:
        for e in samples:
            f.write(json.dumps(e) + "\n")
        for alg_name, attack, eps, i, text, z, gf, edits in records:
            f.write(json.dumps({"algorithm": alg_name, "attack": attack, "eps": eps, "sample": i,
                                "z": z, "green_fraction": gf, "edits": edits, "text": text}) + "\n")

    show_eps = args.eps[len(args.eps) // 2]
    examples = {}
    for alg in algorithms:
        items = []
        for r in records:
            if r[0] == alg.name and r[3] == 0 and (r[1] == "none" or r[2] == show_eps):
                ids = retok(r[4])
                label = "Watermarked, no attack" if r[1] == "none" else f"{r[1].capitalize()} attack, eps = {r[2]}"
                items.append((label, ids, alg.colours(ids), r[5]))
        examples[alg.name] = items
    write_examples(paths["examples.html"], tok, samples[0]["prompt"], examples)
    if not write_plot(paths["plot.png"], rows, args.z_threshold):
        del paths["plot.png"]

    log(f"done in {(time.time() - start) / 60:.1f} min, results in {args.out_dir}/", 1.0)
    return {"rows": rows, "unwatermarked": fpr, "paths": paths}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--generator", default="Qwen/Qwen2.5-0.5B", help="watermarked model")
    p.add_argument("--attacker", default="Qwen/Qwen2.5-0.5B", help="model the attacker uses to propose words")
    p.add_argument("--oracle", default="Qwen/Qwen3-1.7B", help="larger model used to measure perplexity")
    p.add_argument("--no-ppl", action="store_true", help="skip the oracle perplexity (much faster)")
    p.add_argument("--num-samples", type=int, default=20)
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--algorithms", type=int, nargs="+", default=[1, 2, 3], choices=[1, 2, 3])
    p.add_argument("--attacks", nargs="+", default=ATTACKS, choices=ATTACKS)
    p.add_argument("--eps", type=float, nargs="+", default=[0.1, 0.3, 0.5], help="attack budgets")
    p.add_argument("--gamma", type=float, default=0.5, help="green list fraction (Alg 1 and 2)")
    p.add_argument("--delta", type=float, default=2.0, help="green logit bias (Alg 2) / give-up margin (Alg 3)")
    p.add_argument("--context-width", type=int, default=4, help="window h of Alg 3")
    p.add_argument("--temperature", type=float, default=0.7, help="sampling temperature, 0 = greedy")
    p.add_argument("--z-threshold", type=float, default=4.0)
    p.add_argument("--key", type=int, default=15485863, help="secret watermark key (Alg 3 only; Alg 1/2 are public)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--prompts-file", help="text file with one prompt per line (default: built-in news prompts)")
    p.add_argument("--out-dir", default="attack_results")
    p.add_argument("--quick", action="store_true", help="3 prompts, 100 tokens, no perplexity")
    if "--quick" in (argv if argv is not None else os.sys.argv):
        p.set_defaults(num_samples=3, max_new_tokens=100, no_ppl=True)
    return p.parse_args(argv)


def main():
    args = parse_args()
    result = run_experiment(args)
    with open(result["paths"]["results.md"], encoding="utf-8") as f:
        print("\n" + f.read())


if __name__ == "__main__":
    main()
