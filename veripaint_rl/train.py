"""Local VeriPaint-RL training runner: RFT warmup + pipelined PPO + Decoupled Advantage + Self-Verification."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import random
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image

from .config import RunConfig, configure_windows_stdio, ensure_upstream_on_path, load_api_keys
from .fw_sdk import (
    build_prompt_tokens,
    cleanup_active_serverless_sessions,
    close_trainer_and_service,
    cosine_lr_with_warmup,
    create_checkpoint_sampler,
    create_free_lora_trainer,
    create_serverless_service,
    get_stop_sequences,
    init_fireworks_training_sdk,
    load_glm_tokenizer,
    make_rl_datum,
    make_sft_datum,
    reconnect_trainer_from_state,
    run_rl_forward_backward,
    run_rl_optim_step,
    sample_from_checkpoint,
    save_sampler_checkpoint,
    save_trainer_state,
    unwrap_result,
    warm_start_from_sampler_checkpoint,
)
from .renderer import LocalSketchServer, RenderResult, SketchRenderer, extract_code, failed_render
from .verifier import (
    FireworksAbsoluteScorer,
    FireworksPairwiseVerifier,
    compute_decoupled_advantages,
    top_is_tied,
)

logger = logging.getLogger("veripaint_rl")


def save_group_artifacts(
    split: str,
    step: int,
    prompt: Any,
    rollouts: list[dict[str, Any]],
    renders: list[RenderResult],
    rewards: list[float],
    scores: list[float],
    cfg: RunConfig,
    root: Path,
    advantages: list[float] | None = None,
    eval_scores: list[float | None] | None = None,
) -> None:
    group_dir = root / split / f"step_{step:04d}" / prompt.id
    group_dir.mkdir(parents=True, exist_ok=True)
    with (root / "index.jsonl").open("a", encoding="utf-8") as f:
        for i, (ro, r, rew, sc) in enumerate(zip(rollouts, renders, rewards, scores)):
            js_rel = None
            png_rel = None
            (group_dir / f"g{i}.response.txt").write_text(ro["text"], encoding="utf-8")
            if ro.get("code"):
                jp = group_dir / f"g{i}.js"
                jp.write_text(ro["code"], encoding="utf-8")
                js_rel = str(jp.relative_to(root)).replace("\\", "/")
            if r.png is not None:
                pp = group_dir / f"g{i}.png"
                pp.write_bytes(r.png)
                png_rel = str(pp.relative_to(root)).replace("\\", "/")
            ev = eval_scores[i] if eval_scores is not None else None
            adv_val = advantages[i] if advantages is not None else None
            code_chars = len(ro.get("code") or "")
            rec = {
                "split": split,
                "iteration": step,
                "prompt_id": prompt.id,
                "prompt": prompt.text,
                "tier": prompt.tier,
                "index": i,
                "reward": float(rew),
                "score": float(sc),
                "advantage": float(adv_val) if adv_val is not None else None,
                "eval_score": float(ev) if ev is not None else None,
                "compiled": bool(r.ok),
                "truncated": bool(ro.get("stop_reason") == "length"),
                "length_ok": bool(r.ok and cfg.min_code_chars <= code_chars <= cfg.max_code_chars),
                "render_error": r.error,
                "code_chars": code_chars,
                "brush_calls": r.n_brush_calls,
                "js_path": js_rel,
                "png_path": png_rel,
            }
            f.write(json.dumps(rec) + "\n")


def _record_checkpoint(
    path: Path,
    step: int,
    name: str,
    sampler_path: str,
    state_path: str | None = None,
    session_name: str | None = None,
) -> None:
    row: dict[str, Any] = {
        "batch": step,
        "name": name,
        "sampler_path": sampler_path,
        "timestamp": datetime.now().isoformat(),
    }
    if state_path:
        row["state_path"] = state_path
    if session_name:
        row["session_name"] = session_name
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def _load_latest_checkpoint(path: Path, checkpoint_name: str | None = None) -> dict[str, Any] | None:
    if not path.exists():
        return None
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    valid = [r for r in rows if r.get("sampler_path") and int(r.get("batch", -1)) >= 0]
    if not valid:
        return None
    if checkpoint_name:
        matches = [
            r for r in valid
            if str(r.get("name", "")) == checkpoint_name or str(r.get("batch", "")) == checkpoint_name
        ]
        if not matches:
            available = [f"{r.get('name')}(step={r.get('batch')})" for r in valid]
            raise ValueError(f"Checkpoint '{checkpoint_name}' not found. Available: {available}")
        return matches[-1]
    return max(valid, key=lambda r: (int(r["batch"]), r.get("timestamp", "")))


def _load_last_step(metrics_path: Path) -> int:
    if not metrics_path.exists():
        return 0
    rows = [json.loads(ln) for ln in metrics_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return max((int(r["step"]) for r in rows if "step" in r), default=0)


def _is_recoverable_trainer_error(exc: Exception) -> bool:
    msg = f"{type(exc).__name__}: {exc}".lower()
    return any(
        tok in msg
        for tok in (
            "timeout",
            "timed out",
            "sequence failed",
            "unload this model",
            "reconnect",
            "not found",
            "not_found",
            "503",
            "404",
            "service_unavailable",
            "trainer route",
            "session or run",
        )
    )


def _is_free_tier_concurrency_error(exc: Exception) -> bool:
    msg = f"{type(exc).__name__}: {exc}"
    return (
        "FreeTierError" in msg
        or "FREE_TIER_CONCURRENCY_LIMIT" in msg
        or "still active" in msg
    )


async def run_training(
    cfg: RunConfig,
    cleanup_stale: bool,
    delete_on_exit: bool,
    resume_dir: Path | None = None,
    resume_checkpoint: str | None = None,
    collapse_trunc_threshold: float = 0.45,
    collapse_patience: int = 3,
) -> Path:
    configure_windows_stdio()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    fw_key, _ = load_api_keys()
    ensure_upstream_on_path()
    import prompts as paint_prompts

    start_step = 1
    resume_ckpt: dict[str, Any] | None = None
    if resume_dir is not None:
        if not resume_dir.exists():
            raise FileNotFoundError(f"Resume directory does not exist: {resume_dir}")
        raw_cfg = json.loads((resume_dir / "config.json").read_text(encoding="utf-8"))
        if "prompt_tiers" in raw_cfg:
            raw_cfg["prompt_tiers"] = tuple(raw_cfg["prompt_tiers"])
        saved_max_steps = cfg.max_steps
        saved_fb_bs = cfg.fb_micro_batch_size
        saved_rc = cfg.render_concurrency
        saved_no_gpu = not cfg.prefer_gpu
        cfg = RunConfig(**raw_cfg)
        cfg.max_steps = saved_max_steps
        cfg.fb_micro_batch_size = saved_fb_bs
        cfg.render_concurrency = saved_rc
        cfg.prefer_gpu = not saved_no_gpu
        cfg.enable_rft_warmup = False
        log_dir = resume_dir
        resume_ckpt = _load_latest_checkpoint(log_dir / "checkpoints.jsonl", resume_checkpoint)
        if resume_ckpt is None:
            raise RuntimeError(f"No checkpoints found in {log_dir / 'checkpoints.jsonl'}")
        start_step = int(resume_ckpt["batch"]) + 1
        print(f"Resuming run  : {log_dir} from step {start_step} (ckpt={resume_ckpt.get('name')})")
    else:
        if not cfg.run_name:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            cfg.run_name = f"glm5p3-v2-{cfg.reward_mode}-r{cfg.lora_rank}-{stamp}"
        log_dir = Path(cfg.output_root) / cfg.run_name

    paint_prompts.TIERS = tuple(cfg.prompt_tiers)
    train_prompts, test_prompts = paint_prompts.build_prompt_splits(
        n_train=cfg.n_train_prompts,
        n_test=cfg.n_test_prompts,
        seed=cfg.split_seed,
    )
    sys_prompt = paint_prompts.system_prompt(cfg.canvas_size)

    artifact_dir = log_dir / "paintings"
    log_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_path = log_dir / "checkpoints.jsonl"
    metrics_path = log_dir / "metrics.jsonl"

    (log_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    if not (artifact_dir / "prompts.json").exists():
        (artifact_dir / "prompts.json").write_text(
            json.dumps(
                {
                    "train": [asdict(p) for p in train_prompts],
                    "test": [asdict(p) for p in test_prompts],
                },
                indent=1,
            ),
            encoding="utf-8",
        )

    print(f"Run directory : {log_dir}")
    print(f"Model         : {cfg.base_model} (tier={cfg.training_tier}, rank={cfg.lora_rank})")
    print(f"Loss / LR     : {cfg.rl_loss_fn} (clip={cfg.clip_low_threshold}~{cfg.clip_high_threshold}, micro_bs={cfg.fb_micro_batch_size}) | {cfg.learning_rate}->{cfg.lr_min}")
    print(f"Batch / Steps : {start_step}..{cfg.max_steps} x {cfg.groups_per_batch} prompts x {cfg.group_size} rollouts")
    print(f"Reward mode   : {cfg.reward_mode} (K={cfg.verifier_n_evaluations}, G={cfg.verifier_granularity}, top_lp={cfg.verifier_top_logprobs})")
    print(f"Renderer      : conc={cfg.render_concurrency}, timeout={cfg.render_timeout_s}s, prefer_gpu={cfg.prefer_gpu}")

    tokenizer = load_glm_tokenizer(cfg.hf_tokenizer_id)
    stop_seqs = get_stop_sequences(tokenizer)
    fw = init_fireworks_training_sdk()

    server = LocalSketchServer()
    renderer = SketchRenderer(
        server=server,
        canvas_size=cfg.canvas_size,
        max_concurrency=cfg.render_concurrency,
        timeout_s=cfg.render_timeout_s,
        min_brush_calls=cfg.min_brush_calls,
        prefer_gpu=cfg.prefer_gpu,
    )
    scorer = (
        FireworksPairwiseVerifier(cfg, fw_key)
        if cfg.reward_mode == "verifier"
        else FireworksAbsoluteScorer(
            api_base_url=cfg.inference_base_url,
            api_key=fw_key,
            model=cfg.verifier_model,
            letter_grades=cfg.evaluator_letter_grades,
            image_size=cfg.verifier_image_size,
            max_tokens=cfg.verifier_max_tokens,
            reasoning_effort=cfg.verifier_reasoning_effort,
            max_concurrency=cfg.verifier_max_concurrency,
        )
    )

    service = None
    trainer = None
    current_sampler = None
    completed_any_step = False
    try:
        try:
            service = create_serverless_service(fw, cfg, fw_key)
            trainer = create_free_lora_trainer(service, cfg)
        except Exception as exc:
            if cleanup_stale and _is_free_tier_concurrency_error(exc):
                logger.warning("Free-tier concurrency limit hit; cleaning up stale trainingSessions...")
                cleanup_active_serverless_sessions(fw_key)
                time.sleep(3)
                service = create_serverless_service(fw, cfg, fw_key)
                trainer = create_free_lora_trainer(service, cfg)
            else:
                raise

        session_id = getattr(service, "training_session_id", "unknown")
        session_name = getattr(service, "training_session_name", None)
        run_id = getattr(trainer, "run_id", "unknown")
        print(f"Serverless session ready | session_id={session_id} | run_id={run_id}")

        last_state_path: str | None = None
        cold_opt_resume = False
        if resume_ckpt is not None:
            if resume_ckpt.get("state_path"):
                last_state_path = str(resume_ckpt["state_path"])
                print(f"Restoring DCP trainer state from {last_state_path}...")
                try:
                    trainer.unload_model()
                except Exception:
                    pass
                trainer = reconnect_trainer_from_state(service, last_state_path)
            else:
                sp = str(resume_ckpt["sampler_path"])
                out_model_id = f"veripaint-rl-res-{datetime.now().strftime('%m%d%H%M%S')}"
                print(f"Promoting & warm-starting from sampler checkpoint: {sp} -> {out_model_id}")
                model_res = warm_start_from_sampler_checkpoint(
                    fw_key,
                    trainer,
                    sp,
                    cfg.base_model,
                    out_model_id,
                    session_name=resume_ckpt.get("session_name"),
                )
                print(f"Warm-started adapter weights from {model_res}")
                cold_opt_resume = True
                last_state_path = save_trainer_state(trainer, f"st-res-{int(resume_ckpt['batch']):04d}")
            current_sampler_path = save_sampler_checkpoint(trainer, f"res-{int(resume_ckpt['batch']):04d}")
            print(f"Resume checkpoint ready -> {current_sampler_path}")
            if cold_opt_resume:
                print(
                    f"Cold AdamW resume safeguard: applying 5-step gentle LR warmup "
                    f"(max={min(cfg.learning_rate, 1.0e-5):.1e}, min=3.0e-6)"
                )
        else:
            step0_path = save_sampler_checkpoint(trainer, "step-0000")
            try:
                last_state_path = save_trainer_state(trainer, "st-0000")
            except Exception as e:
                logger.warning("save_state(st-0000) skipped: %s", e)
            _record_checkpoint(checkpoints_path, 0, "step-0000", step0_path, last_state_path, session_name)
            current_sampler_path = step0_path
            print(f"Saved base checkpoint step-0000 -> {step0_path}")

        sample_sem = asyncio.Semaphore(cfg.sample_concurrency)

        # ---- Optional Cold-Start RFT Warmup ----
        if cfg.enable_rft_warmup and resume_ckpt is None:
            print(f"\nRunning RFT warmup ({cfg.rft_n_prompts} x {cfg.rft_group_size})...")
            rft_prompts = random.Random(cfg.seed + 999).sample(
                train_prompts, min(cfg.rft_n_prompts, len(train_prompts))
            )
            rft_sampler = create_checkpoint_sampler(service, step0_path, tokenizer)
            sft_datums: list[Any] = []
            rft_compiled = 0
            rft_total = 0

            async def _collect_rft(prompt: Any) -> list[Any]:
                nonlocal rft_compiled, rft_total
                p_tokens = build_prompt_tokens(tokenizer, sys_prompt, prompt.text, cfg.policy_reasoning_effort)
                async with sample_sem:
                    rollouts = await asyncio.to_thread(
                        sample_from_checkpoint,
                        fw,
                        rft_sampler,
                        p_tokens,
                        cfg.rft_group_size,
                        cfg.max_tokens,
                        cfg.temperature,
                        tokenizer,
                        stop_seqs,
                        cfg.top_p,
                        cfg.top_k,
                    )
                rft_total += len(rollouts)
                render_tasks = []
                for ro in rollouts:
                    trunc = ro.get("stop_reason") == "length"
                    ro["code"] = None if trunc else extract_code(ro["text"])
                    render_tasks.append(
                        renderer.render(ro["code"])
                        if ro["code"]
                        else asyncio.sleep(0, result=failed_render("truncated" if trunc else "no code"))
                    )
                renders = list(await asyncio.gather(*render_tasks))
                valid_pairs = [(ro, r) for ro, r in zip(rollouts, renders) if r.ok and r.image() is not None]
                rft_compiled += len(valid_pairs)
                if not valid_pairs:
                    return []
                imgs = [r.image() for _, r in valid_pairs]
                gs = await scorer.score_group(prompt.text, imgs)
                ranked = sorted(
                    [(sc, ro) for sc, (ro, _) in zip(gs.scores, valid_pairs) if sc >= cfg.rft_min_score],
                    key=lambda x: -x[0],
                )[: cfg.rft_max_per_prompt]
                out_d = []
                for _, ro in ranked:
                    d = make_sft_datum(fw, p_tokens, ro["tokens"])
                    if d is not None:
                        out_d.append(d)
                return out_d

            try:
                per_p = await asyncio.gather(*(_collect_rft(p) for p in rft_prompts))
                for lst in per_p:
                    sft_datums.extend(lst)
            finally:
                try:
                    rft_sampler.close()
                except Exception:
                    pass

            print(
                f"RFT collected: {rft_compiled}/{rft_total} compiled | "
                f"{len(sft_datums)} SFT datums (score >= {cfg.rft_min_score}) | "
                f"est_cost=${scorer.estimated_cost_usd:.4f}"
            )
            if sft_datums:
                rft_adam = fw["AdamParams"](
                    learning_rate=cfg.rft_lr,
                    beta1=cfg.beta1,
                    beta2=cfg.beta2,
                    eps=cfg.eps,
                    weight_decay=cfg.weight_decay,
                )
                for ep in range(1, cfg.rft_epochs + 1):
                    random.Random(cfg.seed + ep).shuffle(sft_datums)
                    unwrap_result(trainer.forward_backward(sft_datums, loss_fn="cross_entropy"))
                    unwrap_result(trainer.optim_step(rft_adam))
                    print(f"  RFT epoch {ep}/{cfg.rft_epochs} complete")
                current_sampler_path = save_sampler_checkpoint(trainer, "rft-warmup")
                try:
                    last_state_path = save_trainer_state(trainer, "st-rft")
                except Exception as e:
                    logger.warning("save_state(st-rft) skipped: %s", e)
                _record_checkpoint(checkpoints_path, 0, "rft-warmup", current_sampler_path, last_state_path, session_name)
                print(f"Saved RFT warmup checkpoint -> {current_sampler_path}")
            else:
                print("No RFT datums passed filter; proceeding directly from step-0000.")

        # ---- Main RL Loop ----
        prompt_history: dict[str, float] = {}

        def _pick_batch(batch_idx: int) -> list[Any]:
            if not cfg.use_adaptive_prompts or not prompt_history:
                n = len(train_prompts)
                picked = []
                for j in range(cfg.groups_per_batch):
                    flat = batch_idx * cfg.groups_per_batch + j
                    epoch, offset = divmod(flat, n)
                    order = list(range(n))
                    random.Random(f"{cfg.seed}:{epoch}").shuffle(order)
                    picked.append(train_prompts[order[offset]])
                return picked
            rng = random.Random(f"{cfg.seed}:adaptive:{batch_idx}")
            pool = list(range(len(train_prompts)))
            weights = [1.0 + max(0.0, 1.0 - prompt_history.get(p.id, 0.5)) for p in train_prompts]
            chosen = []
            for _ in range(min(cfg.groups_per_batch, len(pool))):
                idx = rng.choices(range(len(pool)), weights=weights, k=1)[0]
                chosen.append(train_prompts[pool.pop(idx)])
                weights.pop(idx)
            return chosen

        current_sampler = create_checkpoint_sampler(service, current_sampler_path, tokenizer)
        print(
            f"\nStarting RL loop (steps {start_step}..{cfg.max_steps})... "
            f"[collapse guard: trunc>={collapse_trunc_threshold:.2f} or comp<=0.15 for {collapse_patience} steps]"
        )
        consecutive_failures = 0
        collapse_streak = 0

        try:
            for step in range(start_step, cfg.max_steps + 1):
                t_step = time.monotonic()
                batch_prompts = _pick_batch(step - 1)
                if cold_opt_resume:
                    rel_step = step - start_step + 1
                    step_lr = cosine_lr_with_warmup(
                        rel_step,
                        max(1, cfg.max_steps - start_step + 1),
                        min(cfg.learning_rate, 1.0e-5),
                        3.0e-6,
                        5,
                    )
                else:
                    step_lr = cosine_lr_with_warmup(
                        step, cfg.max_steps, cfg.learning_rate, cfg.lr_min, cfg.lr_warmup_steps
                    )

                async def _process_prompt(prompt: Any) -> dict[str, Any] | None:
                    p_tokens = build_prompt_tokens(
                        tokenizer, sys_prompt, prompt.text, cfg.policy_reasoning_effort
                    )
                    async with sample_sem:
                        rollouts = await asyncio.to_thread(
                            sample_from_checkpoint,
                            fw,
                            current_sampler,
                            p_tokens,
                            cfg.group_size,
                            cfg.max_tokens,
                            cfg.temperature,
                            tokenizer,
                            stop_seqs,
                            cfg.top_p,
                            cfg.top_k,
                        )
                    if not rollouts:
                        return None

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
                    group_seed = random.Random(f"{cfg.seed}:{step}:{prompt.id}").randrange(1 << 30)

                    top_tie = None
                    lp_hits = s_calls = s_trunc = 0
                    if valid_imgs:
                        gs = await scorer.score_group(prompt.text, valid_imgs, seed=group_seed)
                        s_calls = gs.n_calls
                        s_trunc = gs.n_truncated
                        lp_hits = gs.n_logprob_hits
                        score_map = dict(zip(valid_idx, gs.scores, strict=True))
                        if len(gs.scores) >= 2:
                            top_tie = float(top_is_tied(gs.scores))
                    else:
                        score_map = {}

                    compiled_list = [bool(r.ok) for r in renders]
                    chars_list = [len(ro["code"] or "") for ro in rollouts]
                    length_ok_list = [
                        c and (cfg.min_code_chars <= ch <= cfg.max_code_chars)
                        for c, ch in zip(compiled_list, chars_list)
                    ]
                    qual_list = [float(score_map.get(i, 0.0)) for i in range(len(rollouts))]
                    rewards = [
                        cfg.w_compile * c + cfg.w_length * l + cfg.w_score * q
                        for c, l, q in zip(compiled_list, length_ok_list, qual_list)
                    ]
                    advs = compute_decoupled_advantages(
                        compiled_list,
                        length_ok_list,
                        qual_list,
                        w_compile_adv=cfg.w_compile_adv,
                        w_qual_adv=cfg.w_qual_adv,
                        length_adv_coef=cfg.length_adv_coef,
                        solo_qual_adv_coef=cfg.solo_qual_adv_coef,
                        adv_clip=cfg.adv_clip,
                        code_chars=chars_list,
                        max_code_chars=cfg.max_code_chars,
                    )

                    prompt_history[prompt.id] = sum(rewards) / max(1, len(rewards))
                    save_group_artifacts(
                        "train",
                        step,
                        prompt,
                        rollouts,
                        renders,
                        rewards,
                        qual_list,
                        cfg=cfg,
                        root=artifact_dir,
                        advantages=advs,
                    )

                    datums = []
                    if not (cfg.remove_constant_reward_groups and max(abs(a) for a in advs) < 1e-8):
                        for ro, adv in zip(rollouts, advs):
                            d = make_rl_datum(fw, p_tokens, ro["tokens"], ro["logprobs"], adv)
                            if d is not None:
                                datums.append(d)

                    return {
                        "datums": datums,
                        "compiled": compiled_list,
                        "truncated": [ro.get("stop_reason") == "length" for ro in rollouts],
                        "length_ok": length_ok_list,
                        "rewards": rewards,
                        "qual": [q for c, q in zip(compiled_list, qual_list) if c],
                        "chars": chars_list,
                        "top_tie": top_tie,
                        "lp_hits": lp_hits,
                        "s_calls": s_calls,
                        "s_trunc": s_trunc,
                    }

                group_results = [
                    g for g in await asyncio.gather(*(_process_prompt(p) for p in batch_prompts)) if g is not None
                ]

                all_datums: list[Any] = []
                compile_flags: list[float] = []
                trunc_flags: list[float] = []
                length_flags: list[float] = []
                all_rewards: list[float] = []
                compiled_scores: list[float] = []
                code_lengths: list[int] = []
                top_ties: list[float] = []
                lp_hits = scorer_calls = scorer_trunc = 0

                for g in group_results:
                    all_datums.extend(g["datums"])
                    compile_flags.extend(float(x) for x in g["compiled"])
                    trunc_flags.extend(float(x) for x in g["truncated"])
                    length_flags.extend(float(x) for x in g["length_ok"])
                    all_rewards.extend(g["rewards"])
                    compiled_scores.extend(g["qual"])
                    code_lengths.extend(g["chars"])
                    if g["top_tie"] is not None:
                        top_ties.append(g["top_tie"])
                    lp_hits += g["lp_hits"]
                    scorer_calls += g["s_calls"]
                    scorer_trunc += g["s_trunc"]

                updated = False
                used_loss = cfg.rl_loss_fn
                if all_datums:
                    adam_params = fw["AdamParams"](
                        learning_rate=step_lr,
                        beta1=cfg.beta1,
                        beta2=cfg.beta2,
                        eps=cfg.eps,
                        weight_decay=cfg.weight_decay,
                    )
                    try:
                        used_loss = run_rl_forward_backward(trainer, all_datums, cfg)
                        run_rl_optim_step(trainer, adam_params)
                        updated = True
                        completed_any_step = True
                        consecutive_failures = 0
                    except Exception as exc:
                        if _is_recoverable_trainer_error(exc) and consecutive_failures < cfg.max_reconnect_retries:
                            consecutive_failures += 1
                            logger.warning(
                                "step %d trainer/session error (%s); recreating session & reconnecting (attempt %d/%d)",
                                step,
                                exc,
                                consecutive_failures,
                                cfg.max_reconnect_retries,
                            )
                            try:
                                trainer.unload_model()
                            except Exception:
                                pass
                            try:
                                service.close()
                            except Exception:
                                pass
                            service = create_serverless_service(fw, cfg, fw_key)
                            session_id = getattr(service, "training_session_id", "unknown")
                            session_name = getattr(service, "training_session_name", None)
                            if last_state_path:
                                try:
                                    trainer = reconnect_trainer_from_state(service, last_state_path)
                                except Exception as st_exc:
                                    logger.warning(
                                        "DCP state restore failed (%s); falling back to fresh trainer + adapter warm-start",
                                        st_exc,
                                    )
                                    trainer = create_free_lora_trainer(service, cfg)
                                    out_mid = f"veripaint-rl-rc-{datetime.now().strftime('%m%d%H%M%S')}"
                                    warm_start_from_sampler_checkpoint(
                                        fw_key, trainer, current_sampler_path, cfg.base_model, out_mid, session_name
                                    )
                                    last_state_path = save_trainer_state(trainer, f"st-rc-{step:04d}")
                            else:
                                trainer = create_free_lora_trainer(service, cfg)
                            current_sampler_path = save_sampler_checkpoint(trainer, f"rc-{step:04d}")
                            try:
                                current_sampler.close()
                            except Exception:
                                pass
                            current_sampler = create_checkpoint_sampler(service, current_sampler_path, tokenizer)
                            logger.info("Reconnected on new session %s; skipping failed step %d.", session_id, step)
                            continue
                        raise
                else:
                    logger.warning("step %d: no valid datums, skipping optim_step", step)

                ckpt_saved = (step % cfg.save_every == 0) or (step == cfg.max_steps)
                if ckpt_saved:
                    ckpt_name = "final" if step == cfg.max_steps else f"step-{step:04d}"
                    current_sampler_path = save_sampler_checkpoint(trainer, ckpt_name)
                    try:
                        last_state_path = save_trainer_state(trainer, f"st-{step:04d}")
                    except Exception as e:
                        logger.warning("save_state(st-%04d) skipped: %s", step, e)
                    _record_checkpoint(checkpoints_path, step, ckpt_name, current_sampler_path, last_state_path, session_name)
                elif updated:
                    current_sampler_path = save_sampler_checkpoint(trainer, f"tmp-{step:04d}")

                if updated or ckpt_saved:
                    try:
                        current_sampler.close()
                    except Exception:
                        pass
                    current_sampler = create_checkpoint_sampler(service, current_sampler_path, tokenizer)

                dt = time.monotonic() - t_step
                metrics = {
                    "step": step,
                    "train/lr": step_lr,
                    "train/loss_fn": used_loss,
                    "env/all/reward/total": float(sum(all_rewards) / max(1, len(all_rewards))),
                    "env/all/reward/compile_ok": float(sum(compile_flags) / max(1, len(compile_flags))),
                    "env/all/reward/length_ok": float(sum(length_flags) / max(1, len(length_flags))),
                    "env/all/policy/truncated_frac": float(sum(trunc_flags) / max(1, len(trunc_flags))),
                    "env/all/reward/score_if_compiled": (
                        float(sum(compiled_scores) / len(compiled_scores)) if compiled_scores else 0.0
                    ),
                    "env/all/scorer/top_tie": (float(sum(top_ties) / len(top_ties)) if top_ties else 0.0),
                    "env/all/scorer/failed_frac": float(scorer_trunc / max(1, scorer_calls)),
                    "env/all/scorer/logprob_frac": float(lp_hits / max(1, scorer_calls)),
                    "env/all/code/chars": float(sum(code_lengths) / max(1, len(code_lengths))),
                    "train/n_datums": len(all_datums),
                    "train/est_cost_usd": round(scorer.estimated_cost_usd, 5),
                    "time/step_s": round(dt, 2),
                }
                with metrics_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(metrics) + "\n")

                print(
                    f"[step {step:03d}/{cfg.max_steps}] "
                    f"rew={metrics['env/all/reward/total']:.3f} | "
                    f"comp={metrics['env/all/reward/compile_ok']:.2f} | "
                    f"sc={metrics['env/all/reward/score_if_compiled']:.3f} | "
                    f"trunc={metrics['env/all/policy/truncated_frac']:.2f} | "
                    f"lp={metrics['env/all/scorer/logprob_frac']:.2f} | "
                    f"lr={step_lr:.1e} | cost=${scorer.estimated_cost_usd:.4f} | {dt:.1f}s"
                    + (" [SAVED]" if ckpt_saved else "")
                )

                if (
                    metrics["env/all/policy/truncated_frac"] >= collapse_trunc_threshold
                    or metrics["env/all/reward/compile_ok"] <= 0.15
                ):
                    collapse_streak += 1
                    logger.warning(
                        "Collapse watch %d/%d at step %d (trunc=%.2f, comp=%.2f)",
                        collapse_streak,
                        collapse_patience,
                        step,
                        metrics["env/all/policy/truncated_frac"],
                        metrics["env/all/reward/compile_ok"],
                    )
                    if collapse_streak >= collapse_patience:
                        print(
                            f"\nStopping early at step {step}: policy collapse detected "
                            f"for {collapse_patience} consecutive steps "
                            f"(trunc={metrics['env/all/policy/truncated_frac']:.2f}, "
                            f"comp={metrics['env/all/reward/compile_ok']:.2f})."
                        )
                        break
                else:
                    collapse_streak = 0

        except KeyboardInterrupt:
            print("\nInterrupted! Saving emergency checkpoint...")
            emer_path = save_sampler_checkpoint(trainer, "interrupted")
            try:
                last_state_path = save_trainer_state(trainer, "st-interrupted")
            except Exception:
                pass
            _record_checkpoint(checkpoints_path, -1, "interrupted", emer_path, last_state_path, session_name)
            print(f"Saved emergency checkpoint -> {emer_path}")

    finally:
        if current_sampler is not None:
            try:
                current_sampler.close()
            except Exception:
                pass
        await scorer.close()
        await renderer.close()
        server.close()
        close_trainer_and_service(
            trainer,
            service,
            fw_key,
            delete_remote_session=(delete_on_exit or not completed_any_step),
        )

    print(f"Training complete. Artifacts saved at: {log_dir}")
    return log_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Local VeriPaint-RL training on Fireworks Free Serverless")
    parser.add_argument("--reward-mode", choices=["verifier", "judge"], default="verifier")
    parser.add_argument("--max-steps", type=int, default=80)
    parser.add_argument("--groups-per-batch", type=int, default=6)
    parser.add_argument("--group-size", type=int, default=5)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--lr", type=float, default=2.5e-5)
    parser.add_argument("--loss-fn", choices=["ppo", "importance_sampling", "cispo"], default="ppo")
    parser.add_argument("--no-rft", action="store_true")
    parser.add_argument("--fb-micro-batch-size", type=int, default=6)
    parser.add_argument("--resume-dir", type=Path, default=None)
    parser.add_argument("--resume-checkpoint", type=str, default=None)
    parser.add_argument("--collapse-trunc-threshold", type=float, default=0.45)
    parser.add_argument("--collapse-patience", type=int, default=3)
    parser.add_argument("--render-concurrency", type=int, default=8)
    parser.add_argument("--no-gpu", action="store_true")
    parser.add_argument("--tiers", type=int, nargs="+", default=[1])
    parser.add_argument("--run-name", type=str, default="")
    parser.add_argument("--cleanup-stale-sessions", action="store_true", default=True)
    parser.add_argument("--delete-session-on-exit", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    cfg = RunConfig(
        reward_mode=args.reward_mode,
        max_steps=args.max_steps,
        groups_per_batch=args.groups_per_batch,
        group_size=args.group_size,
        save_every=args.save_every,
        learning_rate=args.lr,
        rl_loss_fn=args.loss_fn,
        fb_micro_batch_size=args.fb_micro_batch_size,
        enable_rft_warmup=not args.no_rft,
        render_concurrency=args.render_concurrency,
        prefer_gpu=not args.no_gpu,
        prompt_tiers=tuple(args.tiers),
        run_name=args.run_name,
        seed=args.seed,
    )
    asyncio.run(
        run_training(
            cfg,
            args.cleanup_stale_sessions,
            args.delete_session_on_exit,
            args.resume_dir,
            args.resume_checkpoint,
            args.collapse_trunc_threshold,
            args.collapse_patience,
        )
    )


if __name__ == "__main__":
    main()
