"""Interactive custom-prompt playground using Serverless Checkpoint Sampling."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import RunConfig, configure_windows_stdio, ensure_upstream_on_path, load_api_keys
from .fw_sdk import (
    build_prompt_tokens,
    create_checkpoint_sampler,
    create_serverless_service,
    get_stop_sequences,
    init_fireworks_training_sdk,
    load_glm_tokenizer,
    sample_from_checkpoint,
)
from .renderer import LocalSketchServer, SketchRenderer, extract_code


async def _run_playground(run_dir: Path, prompt_text: str, num_samples: int, checkpoint: str) -> None:
    configure_windows_stdio()
    fw_key, _ = load_api_keys()
    ensure_upstream_on_path()
    import prompts as paint_prompts

    raw_cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    if "prompt_tiers" in raw_cfg:
        raw_cfg["prompt_tiers"] = tuple(raw_cfg["prompt_tiers"])
    cfg = RunConfig(**raw_cfg)

    ckpts_path = run_dir / "checkpoints.jsonl"
    rows = [json.loads(ln) for ln in ckpts_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert rows, f"No checkpoints found in {ckpts_path}"
    if checkpoint == "latest":
        chosen = rows[-1]
    else:
        matches = [r for r in rows if r.get("name") == checkpoint or str(r.get("batch")) == checkpoint]
        if not matches:
            raise ValueError(f"Checkpoint '{checkpoint}' not found. Available: {[r.get('name') for r in rows]}")
        chosen = matches[-1]

    print(f"Sampling {num_samples} painting(s) from {chosen['name']} (step {chosen['batch']}): {chosen['sampler_path']}")

    tokenizer = load_glm_tokenizer(cfg.hf_tokenizer_id)
    stop_seqs = get_stop_sequences(tokenizer)
    fw = init_fireworks_training_sdk()
    service = create_serverless_service(fw, cfg, fw_key)
    sampler = create_checkpoint_sampler(service, chosen["sampler_path"], tokenizer)

    server = LocalSketchServer()
    renderer = SketchRenderer(
        server=server,
        canvas_size=cfg.canvas_size,
        max_concurrency=min(num_samples, cfg.render_concurrency),
        timeout_s=cfg.render_timeout_s,
        min_brush_calls=cfg.min_brush_calls,
        prefer_gpu=cfg.prefer_gpu,
    )
    out_dir = run_dir / "playground"
    out_dir.mkdir(exist_ok=True)

    try:
        p_tokens = build_prompt_tokens(
            tokenizer, paint_prompts.system_prompt(cfg.canvas_size), prompt_text, cfg.policy_reasoning_effort
        )
        rollouts = await asyncio.to_thread(
            sample_from_checkpoint,
            fw,
            sampler,
            p_tokens,
            num_samples,
            cfg.max_tokens,
            cfg.temperature,
            tokenizer,
            stop_seqs,
            cfg.top_p,
            cfg.top_k,
        )
        fig, axes = plt.subplots(1, max(1, len(rollouts)), figsize=(4 * max(1, len(rollouts)), 4), constrained_layout=True)
        if len(rollouts) == 1:
            axes = [axes]
        for i, (ax, ro) in enumerate(zip(axes, rollouts)):
            code = extract_code(ro["text"])
            if code:
                (out_dir / f"sample_{i}.js").write_text(code, encoding="utf-8")
                res = await renderer.render(code)
                if res.png:
                    (out_dir / f"sample_{i}.png").write_bytes(res.png)
                    ax.imshow(res.image())
                    ax.set_title(f"#{i} ok ({res.n_brush_calls} calls)")
                else:
                    ax.text(0.5, 0.5, (res.error or "failed")[:80], ha="center", va="center", fontsize=8, wrap=True)
                    ax.set_title(f"#{i} failed")
            else:
                ax.text(0.5, 0.5, "no code block", ha="center", va="center")
                ax.set_title(f"#{i} no code")
            ax.axis("off")
        fig.suptitle(prompt_text, fontsize=11)
        grid_path = out_dir / "grid.png"
        fig.savefig(grid_path, dpi=150)
        plt.close(fig)
        print(f"Saved playground results to {out_dir} (grid: {grid_path})")
    finally:
        await renderer.close()
        server.close()
        try:
            sampler.close()
        except Exception:
            pass
        if hasattr(service, "close"):
            try:
                service.close()
            except Exception:
                pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate custom paintings from a saved VeriPaint-RL checkpoint")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--checkpoint", type=str, default="latest")
    args = parser.parse_args()
    asyncio.run(_run_playground(args.run_dir, args.prompt, args.num_samples, args.checkpoint))


if __name__ == "__main__":
    main()
