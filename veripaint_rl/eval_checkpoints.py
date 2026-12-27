"""Standalone Held-out Evaluation via Serverless Checkpoint Sampling (supports --follow)."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
from pathlib import Path
from typing import Any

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
from .renderer import LocalSketchServer, RenderResult, SketchRenderer, extract_code, failed_render
from .train import save_group_artifacts
from .verifier import FireworksAbsoluteScorer

logger = logging.getLogger("veripaint_rl_eval")


def _load_checkpoints(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_key: dict[tuple[int, str], dict[str, Any]] = {}
    for r in rows:
        if r.get("sampler_path"):
            step = int(r.get("batch", 0))
            if step >= 0:
                by_key[(step, str(r.get("name", "")))] = r
    return [by_key[k] for k in sorted(by_key)]


def _load_done_keys(path: Path) -> set[tuple[int, str]]:
    if not path.exists():
        return set()
    out = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out.add((int(r["step"]), str(r.get("checkpoint", ""))))
    return out


async def _run_eval(
    run_dir: Path,
    follow: bool,
    poll_seconds: float,
    n_eval_prompts: int,
    eval_group_size: int,
    evaluator_model: str | None,
    evaluator_max_tokens: int,
    force_reeval: bool,
    max_step: int | None,
    render_concurrency: int,
    prefer_gpu: bool,
) -> None:
    configure_windows_stdio()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    fw_key, _ = load_api_keys()
    ensure_upstream_on_path()
    import prompts as paint_prompts

    raw_cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    if "prompt_tiers" in raw_cfg:
        raw_cfg["prompt_tiers"] = tuple(raw_cfg["prompt_tiers"])
    cfg = RunConfig(**raw_cfg)
    cfg.n_eval_prompts = n_eval_prompts
    cfg.eval_group_size = eval_group_size
    cfg.evaluator_max_tokens = evaluator_max_tokens
    cfg.render_concurrency = render_concurrency
    cfg.prefer_gpu = prefer_gpu
    if evaluator_model:
        cfg.evaluator_model = evaluator_model

    paint_prompts.TIERS = tuple(cfg.prompt_tiers)
    _, test_prompts = paint_prompts.build_prompt_splits(
        n_train=cfg.n_train_prompts, n_test=cfg.n_test_prompts, seed=cfg.split_seed
    )
    eval_prompts = test_prompts[: cfg.n_eval_prompts]
    sys_prompt = paint_prompts.system_prompt(cfg.canvas_size)

    checkpoints_path = run_dir / "checkpoints.jsonl"
    eval_dir = run_dir / "heldout_eval"
    eval_metrics_path = eval_dir / "metrics.jsonl"
    eval_artifacts_dir = eval_dir / "paintings"
    eval_artifacts_dir.mkdir(parents=True, exist_ok=True)
    if force_reeval and eval_metrics_path.exists():
        bak_path = eval_dir / "metrics.jsonl.bak"
        eval_metrics_path.replace(bak_path)
        print(f"Backed up previous eval metrics to {bak_path}")

    tokenizer = load_glm_tokenizer(cfg.hf_tokenizer_id)
    stop_seqs = get_stop_sequences(tokenizer)
    fw = init_fireworks_training_sdk()
    service = create_serverless_service(fw, cfg, fw_key)

    server = LocalSketchServer()
    renderer = SketchRenderer(
        server=server,
        canvas_size=cfg.canvas_size,
        max_concurrency=cfg.render_concurrency,
        timeout_s=cfg.render_timeout_s,
        min_brush_calls=cfg.min_brush_calls,
        prefer_gpu=cfg.prefer_gpu,
    )
    evaluator = FireworksAbsoluteScorer(
        api_base_url=cfg.evaluator_api_base_url,
        api_key=fw_key,
        model=cfg.evaluator_model,
        letter_grades=cfg.evaluator_letter_grades,
        image_size=cfg.evaluator_image_size,
        max_tokens=cfg.evaluator_max_tokens,
        reasoning_effort=cfg.evaluator_reasoning_effort,
        max_concurrency=cfg.evaluator_max_concurrency,
    )
    eval_sem = asyncio.Semaphore(cfg.sample_concurrency)

    try:
        while True:
            ckpts = _load_checkpoints(checkpoints_path)
            if max_step is not None:
                ckpts = [c for c in ckpts if int(c["batch"]) <= max_step]
            done = _load_done_keys(eval_metrics_path)
            todo = [c for c in ckpts if (int(c["batch"]), str(c.get("name", ""))) not in done]

            for ckpt in todo:
                step = int(ckpt["batch"])
                name = str(ckpt.get("name", ""))
                model_path = ckpt["sampler_path"]
                print(f"\nEvaluating step {step} ({name}) via Serverless Checkpoint Sampling...")
                sampler = create_checkpoint_sampler(service, model_path, tokenizer)

                all_scores: list[float] = []
                compiled_scores: list[float] = []
                compile_flags: list[float] = []
                eval_calls = eval_trunc = 0

                async def _sample_one(prompt: Any) -> tuple[Any, list[dict[str, Any]]]:
                    p_tokens = build_prompt_tokens(
                        tokenizer, sys_prompt, prompt.text, cfg.policy_reasoning_effort
                    )
                    async with eval_sem:
                        rollouts = await asyncio.to_thread(
                            sample_from_checkpoint,
                            fw,
                            sampler,
                            p_tokens,
                            cfg.eval_group_size,
                            cfg.max_tokens,
                            cfg.temperature,
                            tokenizer,
                            stop_seqs,
                            cfg.top_p,
                            cfg.top_k,
                        )
                    return prompt, rollouts

                try:
                    sampled = await asyncio.gather(*(_sample_one(p) for p in eval_prompts))
                    for prompt, rollouts in sampled:
                        render_tasks = []
                        for ro in rollouts:
                            trunc = ro.get("stop_reason") == "length"
                            ro["code"] = None if trunc else extract_code(ro["text"])
                            if trunc:
                                render_tasks.append(
                                    asyncio.sleep(0, result=failed_render("truncated (max_tokens)"))
                                )
                            elif ro["code"]:
                                render_tasks.append(renderer.render(ro["code"]))
                            else:
                                render_tasks.append(asyncio.sleep(0, result=failed_render("no code block")))
                        renders: list[RenderResult] = list(await asyncio.gather(*render_tasks))

                        valid_idx = [i for i, r in enumerate(renders) if r.ok]
                        valid_imgs = [renders[i].image() for i in valid_idx]
                        valid_imgs = [im for im in valid_imgs if im is not None]

                        if valid_imgs:
                            ev = await evaluator.score_group(prompt.text, valid_imgs)
                            eval_calls += ev.n_calls
                            eval_trunc += ev.n_truncated
                            ev_map = dict(zip(valid_idx, ev.scores, strict=True))
                        else:
                            ev_map = {}

                        g_eval: list[float | None] = []
                        for i, r in enumerate(renders):
                            compile_flags.append(float(r.ok))
                            sc = float(ev_map.get(i, 0.0))
                            all_scores.append(sc)
                            if r.ok:
                                compiled_scores.append(sc)
                            g_eval.append(sc if r.ok else 0.0)

                        save_group_artifacts(
                            "test",
                            step,
                            prompt,
                            rollouts,
                            renders,
                            rewards=[0.0] * len(rollouts),
                            scores=[0.0] * len(rollouts),
                            cfg=cfg,
                            root=eval_artifacts_dir,
                            eval_scores=g_eval,
                        )
                finally:
                    try:
                        sampler.close()
                    except Exception:
                        pass

                mean_score = float(sum(all_scores) / max(1, len(all_scores)))
                cond_score = (
                    float(sum(compiled_scores) / len(compiled_scores)) if compiled_scores else 0.0
                )
                compile_rate = float(sum(compile_flags) / max(1, len(compile_flags)))
                row = {
                    "step": step,
                    "checkpoint": name,
                    "sampler_path": model_path,
                    "evaluator_model": cfg.evaluator_model,
                    "test/env/all/eval_strong/score": mean_score,
                    "test/env/all/eval_strong/score_if_compiled": cond_score,
                    "test/env/all/reward/compile_ok": compile_rate,
                    "test/env/all/eval_strong/failed_frac": float(eval_trunc / max(1, eval_calls)),
                    "n_prompts": len(eval_prompts),
                    "n_rollouts": len(all_scores),
                    "eval/est_cost_usd": round(evaluator.estimated_cost_usd, 5),
                }
                with eval_metrics_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
                print(
                    f"  step {step} ({name}): overall={mean_score:.4f} | "
                    f"score_if_compiled={cond_score:.4f} | compile_ok={compile_rate:.3f} | "
                    f"cost=${evaluator.estimated_cost_usd:.4f}"
                )

            finished = any(
                c.get("name") == "final" and int(c.get("batch", 0)) >= cfg.max_steps for c in ckpts
            )
            if not follow or finished:
                break
            print(f"Waiting {poll_seconds:.0f}s for new checkpoints...")
            await asyncio.sleep(poll_seconds)
    finally:
        await evaluator.close()
        await renderer.close()
        server.close()
        if hasattr(service, "close"):
            try:
                service.close()
            except Exception:
                pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate VeriPaint-RL checkpoints via Serverless Checkpoint Sampling")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--follow", action="store_true")
    parser.add_argument("--poll-seconds", type=float, default=60.0)
    parser.add_argument("--n-eval-prompts", type=int, default=25)
    parser.add_argument("--eval-group-size", type=int, default=3)
    parser.add_argument("--evaluator-model", type=str, default=None)
    parser.add_argument("--evaluator-max-tokens", type=int, default=4096)
    parser.add_argument("--force-reeval", action="store_true")
    parser.add_argument("--max-step", type=int, default=None)
    parser.add_argument("--render-concurrency", type=int, default=8)
    parser.add_argument("--no-gpu", action="store_true")
    args = parser.parse_args()
    asyncio.run(
        _run_eval(
            args.run_dir,
            args.follow,
            args.poll_seconds,
            args.n_eval_prompts,
            args.eval_group_size,
            args.evaluator_model,
            args.evaluator_max_tokens,
            args.force_reeval,
            args.max_step,
            args.render_concurrency,
            prefer_gpu=not args.no_gpu,
        )
    )


if __name__ == "__main__":
    main()
