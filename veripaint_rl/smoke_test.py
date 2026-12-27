"""Pre-flight smoke test for local VeriPaint-RL (tokenizer, local GPU render, logprobs=5, evaluator, SDK)."""

from __future__ import annotations

import argparse
import asyncio
import inspect
import logging
from pathlib import Path

from .config import RunConfig, configure_windows_stdio, ensure_upstream_on_path, load_api_keys
from .fw_sdk import build_prompt_tokens, get_stop_sequences, init_fireworks_training_sdk, load_glm_tokenizer
from .renderer import LocalSketchServer, SketchRenderer
from .verifier import (
    DEFAULT_CRITERIA,
    FireworksAbsoluteScorer,
    FireworksPairwiseVerifier,
    extract_logprob_letter_score,
    pairwise_prompt,
    png_b64_url,
)

SMOKE_JS = """
function setup() {
  createCanvas(512, 512, WEBGL);
  angleMode(DEGREES);
  background("#f8f5ec");
  brush.load();
  brush.seed(42);
  brush.noStroke();
  brush.fill("#c0392b", 120);
  brush.bleed(0.3, "out");
  brush.circle(0, -10, 120);
  brush.fill("#27ae60", 110);
  brush.polygon([[-40, 110], [40, 110], [15, 220], [-15, 220]]);
  brush.pick("2B");
  brush.stroke("#333");
  brush.strokeWeight(1.5);
  brush.noFill();
  brush.flowLine(-60, 0, 120, 90);
}
"""


async def _run(offline_render_only: bool, prefer_gpu: bool) -> None:
    configure_windows_stdio()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    ensure_upstream_on_path()
    import prompts as paint_prompts

    cfg = RunConfig(prefer_gpu=prefer_gpu)
    out_dir = Path(cfg.output_root)
    out_dir.mkdir(parents=True, exist_ok=True)

    server = LocalSketchServer()
    renderer = SketchRenderer(
        server=server,
        canvas_size=cfg.canvas_size,
        max_concurrency=2,
        timeout_s=cfg.render_timeout_s,
        min_brush_calls=cfg.min_brush_calls,
        prefer_gpu=cfg.prefer_gpu,
    )

    try:
        render_res = await renderer.render(SMOKE_JS)
        smoke_png = out_dir / "smoke_test.png"
        if render_res.png:
            smoke_png.write_bytes(render_res.png)
        print(
            f"[Render] OK={render_res.ok} | mode={renderer.active_mode} | "
            f"brush_calls={render_res.n_brush_calls} | time={render_res.duration_s:.2f}s | "
            f"err={render_res.error} | saved={smoke_png}"
        )
        assert render_res.ok and render_res.png is not None, f"Render failed: {render_res.error}"

        if offline_render_only:
            print("Offline render smoke test PASSED.")
            return

        fw_key, _ = load_api_keys()
        smoke_img = render_res.image()
        assert smoke_img is not None

        # 1) Tokenizer
        tokenizer = load_glm_tokenizer(cfg.hf_tokenizer_id)
        stop_seqs = get_stop_sequences(tokenizer)
        sys_prompt = paint_prompts.system_prompt(cfg.canvas_size)
        train_prompts, _ = paint_prompts.build_prompt_splits(
            n_train=cfg.n_train_prompts, n_test=cfg.n_test_prompts, seed=cfg.split_seed
        )
        tok_ids = build_prompt_tokens(tokenizer, sys_prompt, train_prompts[0].text, cfg.policy_reasoning_effort)
        print(f"[Tokenizer] OK | prompt_tokens={len(tok_ids)} | stop_seqs={stop_seqs}")

        # 2) Verifier API + top_logprobs=5
        verifier = FireworksPairwiseVerifier(cfg, fw_key)
        evaluator = FireworksAbsoluteScorer(
            api_base_url=cfg.evaluator_api_base_url,
            api_key=fw_key,
            model=cfg.evaluator_model,
            letter_grades=cfg.evaluator_letter_grades,
            image_size=cfg.evaluator_image_size,
            max_tokens=cfg.evaluator_max_tokens,
            reasoning_effort=cfg.evaluator_reasoning_effort,
            max_concurrency=4,
        )
        try:
            url = png_b64_url(smoke_img, cfg.verifier_image_size)
            v_text, v_lps, v_trunc = await verifier._http.chat_vision(
                pairwise_prompt(
                    "Paint a crimson circle over a green stem in wet-on-wet watercolor wash.",
                    ("Watercolor Technique", DEFAULT_CRITERIA["Watercolor Technique"]),
                    granularity=cfg.verifier_granularity,
                ),
                [url, url],
                max_tokens=cfg.verifier_max_tokens,
                temperature=0.2,
                reasoning_effort=cfg.verifier_reasoning_effort,
                logprobs=True,
                top_logprobs=cfg.verifier_top_logprobs,
            )
            sa, used_lp = extract_logprob_letter_score(v_text, v_lps, "score_A", cfg.verifier_granularity)
            print(
                f"[Verifier] OK | model={cfg.verifier_model} | truncated={v_trunc} | "
                f"score_A={sa} | used_logprobs={used_lp} | lp_cap={verifier._http._lp_cap} | "
                f"cost=${verifier.estimated_cost_usd:.5f}"
            )
            print(f"           tail={v_text[-140:]!r}")

            # 3) Independent Evaluator check
            ev_res = await evaluator.score_group(
                "Paint a crimson circle over a green stem in wet-on-wet watercolor wash.",
                [smoke_img],
            )
            if ev_res.n_truncated == ev_res.n_calls:
                print(
                    f"[Evaluator] WARNING: {cfg.evaluator_model} unavailable "
                    f"(will fall back to {cfg.evaluator_fallback_model} during eval)."
                )
            else:
                print(
                    f"[Evaluator] OK | model={cfg.evaluator_model} | score={ev_res.scores[0]:.3f} | "
                    f"cost=${evaluator.estimated_cost_usd:.5f}"
                )
        finally:
            await verifier.close()
            await evaluator.close()

        # 4) Fireworks Training SDK signatures
        fw = init_fireworks_training_sdk()
        print(f"[SDK] resolved={sorted(k for k in fw if k != 'sdk')}")
        print(f"      create_lora_training_client: {inspect.signature(fw['FiretitanServiceClient'].create_lora_training_client)}")
        print(f"      create_sampling_client     : {inspect.signature(fw['FiretitanServiceClient'].create_sampling_client)}")
        print("All smoke tests finished.")
    finally:
        await renderer.close()
        server.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Local VeriPaint-RL pre-flight smoke test")
    parser.add_argument("--offline-render-only", action="store_true")
    parser.add_argument("--no-gpu", action="store_true")
    args = parser.parse_args()
    asyncio.run(_run(args.offline_render_only, prefer_gpu=not args.no_gpu))


if __name__ == "__main__":
    main()
