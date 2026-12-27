"""Interactive Gradio app for watermark_lab.py.

    python watermark_app.py            # http://127.0.0.1:7860
    python watermark_app.py --share    # public link

Tabs:
  Playground        pick a prompt and parameters, generate with the three watermarks, then attack the
                    texts (insertion / deletion / substitution) and watch the z-scores fall.
  Detector          paste or hand-edit any text and run any of the three detectors on it.

Batch experiments are run separately via watermark_lab.py, not from this app.
"""

from __future__ import annotations

import argparse
import html
import math
import random

import gradio as gr
import pandas as pd

import watermark_lab as aw

MODELS = ["Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen3-0.6B", "Qwen/Qwen2.5-1.5B", "Qwen/Qwen3-1.7B"]
ALG_LABELS = {1: "Alg 1: Hard red list", 2: "Alg 2: Soft red list", 3: "Alg 3: Robust private (self-hash)"}
LABEL_TO_ID = {v: k for k, v in ALG_LABELS.items()}
GREEN, RED = "rgba(34,197,94,0.35)", "rgba(239,68,68,0.35)"
LEGEND = (f"<div style='margin-bottom:10px;font-size:.9em'><span style='background:{GREEN};padding:1px 6px;border-radius:3px'>green list</span> "
          f"<span style='background:{RED};padding:1px 6px;border-radius:3px'>red list</span> "
          "<span style='opacity:.55'>not scored</span></div>")

BLACK_THEME = gr.themes.Soft().set(
    body_background_fill_dark="#000000",
    background_fill_primary_dark="#0a0a0a",
    background_fill_secondary_dark="#111111",
    block_background_fill_dark="#0a0a0a",
    panel_background_fill_dark="#0a0a0a",
    input_background_fill_dark="#141414",
    block_border_color_dark="#262626",
    border_color_primary_dark="#262626",
)
# Gradio picks light/dark from the browser; reload with ?__theme=dark so the app is always black.
FORCE_DARK = """() => {
    const url = new URL(window.location);
    if (url.searchParams.get('__theme') !== 'dark') {
        url.searchParams.set('__theme', 'dark');
        window.location.replace(url.href);
    }
}"""


# ----------------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------------


def settings_dict(generator, alg_labels, gamma, delta, h, key, temperature):
    return {"generator": generator, "algs": [LABEL_TO_ID[a] for a in alg_labels], "gamma": gamma, "delta": delta,
            "h": int(h), "key": int(key), "temperature": temperature}


def algorithms_for(settings, which=None):
    model, tok = aw.load_model(settings["generator"])
    vocab_size = model.get_output_embeddings().weight.shape[0]
    algs = aw.build_algorithms(vocab_size, settings["gamma"], settings["delta"], settings["h"], settings["key"],
                               settings["temperature"], which or settings["algs"])
    return algs, model, tok


def coloured(tok, ids, colours):
    parts = []
    for i, c in zip(ids, colours):
        piece = html.escape(tok.decode([i]))
        if c is None:
            parts.append(f"<span style='opacity:.55'>{piece}</span>")
        else:
            parts.append(f"<span style='background:{GREEN if c else RED};border-radius:2px'>{piece}</span>")
    return "".join(parts)


def block(title, subtitle, body):
    return (f"<div style='margin:0 0 16px'><div style='font-weight:600'>{html.escape(title)}</div>"
            f"<div style='opacity:.75;font-size:.88em;margin-bottom:4px'>{subtitle}</div>"
            f"<div style='border:1px solid rgba(128,128,128,.35);border-radius:8px;padding:10px;"
            f"white-space:pre-wrap;line-height:1.75'>{body}</div></div>")


def score(alg, tok, text, z_threshold):
    ids = tok(text, add_special_tokens=False)["input_ids"]
    colours = alg.colours(ids)[: len(ids)]
    z, green_fraction = aw.z_score(colours, alg.gamma)
    scored = sum(c is not None for c in colours)
    stats = {"tokens scored": scored, "green fraction": round(green_fraction, 3), "z": round(z, 2),
             "p-value": float(f"{0.5 * math.erfc(z / math.sqrt(2)):.2e}"), "detected": bool(z > z_threshold)}
    subtitle = (f"z = {z:.2f} · green {green_fraction:.0%} of {scored} tokens · "
                f"<b>{'WATERMARK DETECTED' if z > z_threshold else 'not detected'}</b> (threshold z &gt; {z_threshold})")
    return stats, subtitle, coloured(tok, ids, colours)


def require(state):
    if not state or "texts" not in state:
        raise gr.Error("Generate some text in the Playground first.")


# ----------------------------------------------------------------------------------------------
# Playground
# ----------------------------------------------------------------------------------------------


def generate_texts(prompt, generator, alg_labels, gamma, delta, h, key, temperature, max_new_tokens, seed,
                   z_threshold, progress=gr.Progress()):
    if not prompt.strip():
        raise gr.Error("Enter a prompt.")
    if not alg_labels:
        raise gr.Error("Select at least one watermarking algorithm.")
    yield (gr.update(), gr.update(), gr.update(), gr.update(), gr.update(value="Generating…", interactive=False),
           "⏳ Loading the model and generating — this can take a few minutes on CPU.", gr.update(visible=False),
           gr.update(visible=False), gr.update(visible=False), gr.update(visible=True), True)
    try:
        progress(0, desc=f"Loading {generator}")
        settings = settings_dict(generator, alg_labels, gamma, delta, h, key, temperature)
        algorithms, model, tok = algorithms_for(settings)
        banned = aw.banned_token_ids(model, tok)
        prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]

        texts = {}
        choosers = [aw.Unwatermarked(temperature)] + algorithms
        for k, chooser in enumerate(choosers):
            progress(k / len(choosers), desc=f"Generating: {chooser.name}")
            ids = aw.generate(model, prompt_ids, int(max_new_tokens), chooser, banned, int(seed))
            texts[chooser.name] = tok.decode(ids, skip_special_tokens=True)

        state = {"prompt": prompt, "settings": settings, "texts": texts}
        rows, blocks = [], [LEGEND]
        for alg in algorithms:
            for source in (alg.name, "Unwatermarked"):
                stats, subtitle, body = score(alg, tok, texts[source], z_threshold)
                rows.append({"detector": alg.name, "text": source, **stats})
                if source == alg.name:
                    blocks.append(block(f"{alg.name}: watermarked output", subtitle, body))
        _, subtitle, body = score(algorithms[-1], tok, texts["Unwatermarked"], z_threshold)
        blocks.append(block(f"Unwatermarked output (scored with {algorithms[-1].name})", subtitle, body))
        choices = list(texts)
    except Exception:
        yield (gr.update(), gr.update(), gr.update(), gr.update(), gr.update(value="Generate", interactive=True),
               "", gr.update(), gr.update(), gr.update(), gr.update(), True)
        raise
    yield (state, "".join(blocks), pd.DataFrame(rows), gr.update(choices=choices, value=choices[-1]),
           gr.update(value="Generate", interactive=True), "", gr.update(visible=True),
           gr.update(visible=False), gr.update(visible=False), gr.update(visible=True), True)


def run_attacks(state, attacks, eps, attacker_name, compute_ppl, oracle_name, z_threshold, seed, progress=gr.Progress()):
    require(state)
    if not attacks:
        raise gr.Error("Select at least one attack.")
    yield (gr.update(), gr.update(), gr.update(value="Running attacks…", interactive=False),
           "⏳ Running attacks — this can take a while on CPU.", gr.update(visible=False),
           gr.update(visible=False), gr.update(visible=False), gr.update(visible=True), True)
    try:
        progress(0, desc=f"Loading attacker {attacker_name}")
        algorithms, _, tok = algorithms_for(state["settings"])
        attacker = aw.load_attacker(attacker_name)
        oracle = aw.load_model(oracle_name) if compute_ppl else None

        rows, blocks = [], [LEGEND]
        jobs = [(alg, attack) for alg in algorithms for attack in ["none"] + attacks]
        for n, (alg, attack) in enumerate(jobs):
            progress(n / len(jobs), desc=f"{alg.name}: {attack}")
            text = state["texts"][alg.name]
            edits = 0
            if attack != "none":
                rng = random.Random(f"{seed}-{alg.name}-{attack}-{eps}")
                text, edits = attacker.attack(text, attack, eps, rng)
            stats, subtitle, body = score(alg, tok, text, z_threshold)
            row = {"algorithm": alg.name, "attack": attack, "eps": 0.0 if attack == "none" else eps, "words edited": edits, **stats}
            if oracle:
                row["oracle PPL"] = round(aw.perplexity(*oracle, state["prompt"], text), 2)
                subtitle += f" · oracle PPL {row['oracle PPL']}"
            rows.append(row)
            title = f"{alg.name}: {'no attack' if attack == 'none' else f'{attack} attack, eps = {eps:.2f} ({edits} words)'}"
            blocks.append(block(title, subtitle, body))
    except Exception:
        yield (gr.update(), gr.update(), gr.update(value="Run attacks", interactive=True), "", gr.update(),
               gr.update(), gr.update(), gr.update(), True)
        raise
    yield ("".join(blocks), pd.DataFrame(rows), gr.update(value="Run attacks", interactive=True), "", gr.update(visible=True),
           gr.update(visible=False), gr.update(visible=False), gr.update(visible=True), True)


def run_sweep(state, attacks, attacker_name, max_eps, steps, repeats, z_threshold, seed, progress=gr.Progress()):
    require(state)
    if not attacks:
        raise gr.Error("Select at least one attack.")
    yield (gr.update(), gr.update(), gr.update(value="Sweeping…", interactive=False),
           "⏳ Sweeping the attack budget — this can take a while on CPU.", gr.update(visible=False),
           gr.update(visible=False), gr.update(visible=False), gr.update(visible=True), True)
    try:
        algorithms, _, tok = algorithms_for(state["settings"])
        attacker = aw.load_attacker(attacker_name)
        grid = [round(max_eps * k / (steps - 1), 3) for k in range(int(steps))]
        rows = []
        jobs = [(alg, attack) for alg in algorithms for attack in attacks]
        for n, (alg, attack) in enumerate(jobs):
            progress(n / len(jobs), desc=f"Sweeping {alg.name}: {attack}")
            for eps in grid:
                zs = []
                for r in range(int(repeats)):
                    rng = random.Random(f"{seed}-{alg.name}-{attack}-{eps}-{r}")
                    text, _ = attacker.attack(state["texts"][alg.name], attack, eps, rng)
                    zs.append(score(alg, tok, text, z_threshold)[0]["z"])
                rows.append({"eps": eps, "mean z": sum(zs) / len(zs), "algorithm": alg.name.split(":")[0],
                             "attack": attack, "series": f"{alg.name.split(':')[0]} · {attack}",
                             "detected": sum(z > z_threshold for z in zs) / len(zs)})
        df = pd.DataFrame(rows)
    except Exception:
        yield (gr.update(), gr.update(), gr.update(value="Sweep", interactive=True), "", gr.update(),
               gr.update(), gr.update(), gr.update(), True)
        raise
    yield (df, df, gr.update(value="Sweep", interactive=True), "", gr.update(visible=True),
           gr.update(visible=False), gr.update(visible=False), gr.update(visible=True), True)


# ----------------------------------------------------------------------------------------------
# Detector
# ----------------------------------------------------------------------------------------------


def load_into_detector(state, source):
    require(state)
    return state["texts"].get(source, "")


def detect_text(text, generator, alg_label, gamma, delta, h, key, temperature, z_threshold):
    if not text.strip():
        raise gr.Error("Paste some text to check.")
    yield (gr.update(), gr.update(), gr.update(value="Detecting…", interactive=False),
           "⏳ Scoring…", gr.update(visible=False), gr.update(visible=True), True)
    try:
        settings = settings_dict(generator, [alg_label], gamma, delta, h, key, temperature)
        (alg,), _, tok = algorithms_for(settings)
        stats, subtitle, body = score(alg, tok, text, z_threshold)
    except Exception:
        yield (gr.update(), gr.update(), gr.update(value="Detect", interactive=True), "", gr.update(),
               gr.update(), True)
        raise
    yield (LEGEND + block(alg.name, subtitle, body), pd.DataFrame([stats]),
           gr.update(value="Detect", interactive=True), "", gr.update(visible=True),
           gr.update(visible=True), True)


# ----------------------------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------------------------


def build_ui():
    with gr.Blocks(title="Watermark attacks") as demo:
        gr.Markdown(
            "# Attacking LLM watermarks\n"
            "Three watermarks from [Kirchenbauer et al. 2023](https://arxiv.org/abs/2301.10226) "
            "(hard red list, soft red list, robust private self-hash) against the paper's three attack types "
            "(insertion, deletion, substitution), running locally on small Qwen models."
        )
        state = gr.State({})
        playground_has_results = gr.State(False)
        detector_has_results = gr.State(False)

        with gr.Row():
            with gr.Column(scale=1, min_width=320):
                gr.Markdown("**Settings** — click a section to expand it")
                with gr.Accordion("Model & watermark", open=False):
                    generator = gr.Dropdown(MODELS, value="Qwen/Qwen2.5-0.5B", label="Generator (watermarked model)", allow_custom_value=True)
                    attacker = gr.Dropdown(MODELS, value="Qwen/Qwen2.5-0.5B", label="Attacker model", allow_custom_value=True)
                    oracle = gr.Dropdown(MODELS, value="Qwen/Qwen3-1.7B", label="Oracle model (perplexity)", allow_custom_value=True)
                    gamma = gr.Slider(0.05, 0.95, value=0.5, step=0.05, label="gamma: green list fraction (Alg 1, 2)")
                    delta = gr.Slider(0.0, 10.0, value=2.0, step=0.25, label="delta: green bias (Alg 2) / give-up margin (Alg 3)")
                    h = gr.Slider(1, 8, value=4, step=1, label="h: context window (Alg 3)")
                    temperature = gr.Slider(0.0, 1.5, value=0.7, step=0.05, label="temperature (0 = greedy)")
                    z_threshold = gr.Slider(1.0, 8.0, value=4.0, step=0.1, label="detection threshold z")
                    key = gr.Number(value=15485863, precision=0, label="secret key (Alg 3 only \u2014 Alg 1/2 are public)")
                    seed = gr.Number(value=0, precision=0,
                                      label="random seed (reproducibility only: LM sampling draw + attack word choices \u2014 never the green/red list)")

                with gr.Column(visible=True) as playground_params:
                    with gr.Accordion("1. Generate", open=False):
                        algs = gr.CheckboxGroup(list(ALG_LABELS.values()), value=list(ALG_LABELS.values()), label="Watermarks")
                        max_new_tokens = gr.Slider(20, 400, value=150, step=10, label="new tokens")
                        gen_btn = gr.Button("Generate", variant="primary")

                    with gr.Accordion("2. Attack", open=False):
                        attacks = gr.CheckboxGroup(aw.ATTACKS, value=aw.ATTACKS, label="Attacks")
                        eps = gr.Slider(0.0, 1.0, value=0.3, step=0.05, label="budget eps (fraction of words edited)")
                        compute_ppl = gr.Checkbox(False, label="oracle perplexity (slower)")
                        attack_btn = gr.Button("Run attacks", variant="primary")

                    with gr.Accordion("3. Sweep", open=False):
                        max_eps = gr.Slider(0.1, 1.0, value=0.6, step=0.05, label="max eps")
                        steps = gr.Slider(3, 13, value=7, step=1, label="points")
                        repeats = gr.Slider(1, 10, value=3, step=1, label="repeats per point (random edit positions)")
                        sweep_btn = gr.Button("Sweep")

                with gr.Column(visible=False) as detector_params:
                    with gr.Accordion("Detector", open=False):
                        det_alg = gr.Radio(list(ALG_LABELS.values()), value=ALG_LABELS[2], label="Detector")
                        det_btn = gr.Button("Detect", variant="primary")

            with gr.Column(scale=2):
                with gr.Tabs() as tabs:
                    with gr.Tab("Playground"):
                        example = gr.Dropdown([(p[:90] + "...", p) for p in aw.DEFAULT_PROMPTS], label="Example prompts")
                        prompt = gr.Textbox(value=aw.DEFAULT_PROMPTS[0], lines=10, label="Prompt")
                    with gr.Tab("Detector"):
                        gr.Markdown("Paste any text, or load one from the Playground and edit it by hand (try your own paraphrase).")
                        with gr.Row():
                            source = gr.Dropdown([], label="Load a Playground text")
                            load_btn = gr.Button("Load")
                        det_text = gr.Textbox(lines=12, label="Text to check")

                    with gr.Tab("Read me"):
                        gr.Markdown(
                            "**Workflow:** Generate \u2192 Run attacks / Sweep (optional) \u2192 Detector (optional)\n\n"
                            "1. **Generate** (Playground tab): enter a prompt, tick which watermark algorithms to generate with, "
                            "then click **Generate**. This produces one watermarked text per ticked algorithm, plus one "
                            "unwatermarked text, from the same model, prompt and seed. On CPU this can take a few minutes \u2014 "
                            "the button and the status line under **Results** will tell you it's working.\n"
                            "2. **Run attacks** / **Sweep**: pick attack types (insertion, deletion, substitution) and a budget, "
                            "then click **Run attacks** for one budget or **Sweep** for a z-score-vs-budget curve. Both attack "
                            "the texts from your most recent **Generate** click, not whatever the sliders currently show \u2014 "
                            "if you change the prompt or the watermark parameters, click Generate again before attacking.\n"
                            "3. **Detector** (tab): paste any text \u2014 a hand-edited paraphrase, or text from elsewhere \u2014 "
                            "and score it with one chosen algorithm. Useful for testing edits the automatic attacks can't "
                            "simulate, such as a manual rewrite.\n\n"
                            "**Reading the highlighted text:** green/red = the token was on that detector's green/red list; "
                            "dimmed = too early in the text to score (the first token for Alg 1/2, the first *h* tokens for "
                            "Alg 3). **z > threshold** means \"watermark detected.\"\n\n"
                            "**Settings (left panel):** every section starts collapsed \u2014 click one to expand it. "
                            "*Model & watermark* applies to every tab; *Generate / Attack / Sweep* are Playground-only; "
                            "*Detector* is Detector-tab-only."
                        )

                with gr.Column(visible=False) as results_section:
                    gr.Markdown("### Results")
                    results_status = gr.Markdown()
                    with gr.Column(visible=True) as playground_results:
                        with gr.Column(visible=False) as gen_results_group:
                            gen_html = gr.HTML()
                            gen_table = gr.Dataframe(label="Detection on the generated texts", interactive=False)
                        with gr.Column(visible=False) as attack_results_group:
                            attack_table = gr.Dataframe(label="Attack results", interactive=False)
                            attack_html = gr.HTML()
                        with gr.Column(visible=False) as sweep_results_group:
                            sweep_plot = gr.LinePlot(x="eps", y="mean z", color="series", title="z-score vs attack budget",
                                                     x_title="eps (fraction of words edited)", y_title="mean z-score", height=380)
                            sweep_table = gr.Dataframe(label="Sweep data", interactive=False)
                    with gr.Column(visible=False) as detector_results:
                        with gr.Column(visible=False) as det_results_group:
                            det_table = gr.Dataframe(interactive=False)
                            det_html = gr.HTML()

        def switch_tab(evt: gr.SelectData, playground_done, detector_done):
            is_playground = evt.value == "Playground"
            is_detector = evt.value == "Detector"
            return (gr.update(visible=is_playground), gr.update(visible=is_detector),
                    gr.update(visible=is_playground), gr.update(visible=is_detector),
                    gr.update(visible=(is_playground and playground_done) or (is_detector and detector_done)))

        tabs.select(switch_tab, [playground_has_results, detector_has_results],
                    [playground_params, detector_params, playground_results, detector_results, results_section])

        example.change(lambda p: p or gr.update(), example, prompt)
        gen_btn.click(generate_texts,
                      [prompt, generator, algs, gamma, delta, h, key, temperature, max_new_tokens, seed, z_threshold],
                      [state, gen_html, gen_table, source, gen_btn, results_status, gen_results_group,
                       attack_results_group, sweep_results_group, results_section, playground_has_results],
                      show_progress="hidden")
        attack_btn.click(run_attacks, [state, attacks, eps, attacker, compute_ppl, oracle, z_threshold, seed],
                         [attack_html, attack_table, attack_btn, results_status, attack_results_group,
                          gen_results_group, sweep_results_group, results_section, playground_has_results],
                         show_progress="hidden")
        sweep_btn.click(run_sweep, [state, attacks, attacker, max_eps, steps, repeats, z_threshold, seed],
                        [sweep_plot, sweep_table, sweep_btn, results_status, sweep_results_group,
                         gen_results_group, attack_results_group, results_section, playground_has_results],
                        show_progress="hidden")
        load_btn.click(load_into_detector, [state, source], det_text)
        det_btn.click(detect_text, [det_text, generator, det_alg, gamma, delta, h, key, temperature, z_threshold],
                      [det_html, det_table, det_btn, results_status, det_results_group,
                       results_section, detector_has_results],
                      show_progress="hidden")
    return demo


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--share", action="store_true", help="create a public gradio link")
    p.add_argument("--port", type=int, default=7860)
    a = p.parse_args()
    build_ui().queue(default_concurrency_limit=1).launch(share=a.share, server_port=a.port, theme=BLACK_THEME, js=FORCE_DARK)
