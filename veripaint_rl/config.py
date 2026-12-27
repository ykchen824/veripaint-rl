"""Configuration, .env loading, and Windows console helpers for local VeriPaint-RL."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
UPSTREAM_DIR = WORKSPACE_ROOT / "third_party" / "upstream"


def configure_windows_stdio() -> None:
    """Ensure UTF-8 stdout/stderr on Windows terminals to avoid GBK UnicodeEncodeError."""
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def ensure_upstream_on_path() -> Path:
    if not UPSTREAM_DIR.exists():
        raise FileNotFoundError(
            f"Upstream reference implementation not found at {UPSTREAM_DIR}. "
            "Clone the upstream repository (see README, Acknowledgements) into third_party/upstream."
        )
    path_str = str(UPSTREAM_DIR)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)
    return UPSTREAM_DIR


def load_api_keys() -> tuple[str, str]:
    """Load FIREWORKS_API_KEY and HF_TOKEN from environment or workspace .env file."""
    env_file = WORKSPACE_ROOT / ".env"
    if env_file.exists():
        load_dotenv(dotenv_path=env_file, override=False)

    fw_key = os.environ.get("FIREWORKS_API_KEY", "").strip()
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if not fw_key:
        raise RuntimeError(
            "FIREWORKS_API_KEY is not set. Add it to .env or your environment variables."
        )
    os.environ.setdefault("FIREWORKS_TRAINING_TIER", "free")
    if hf_token:
        os.environ.setdefault("HUGGING_FACE_HUB_TOKEN", hf_token)
    return fw_key, hf_token


@dataclass
class RunConfig:
    # ---- Model & Fireworks endpoints ----
    base_model: str = "accounts/fireworks/models/glm-5p3-flash"
    hf_tokenizer_id: str = "zai-org/GLM-5.3-Flash"
    serverless_training_url: str = "https://api.fireworks.ai/training/v1/serverless"
    inference_base_url: str = "https://api.fireworks.ai/inference/v1"
    training_tier: str = "free"
    lora_rank: int = 32

    # ---- Policy sampling ----
    policy_reasoning_effort: str = "low"
    max_tokens: int = 8192
    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int = 50
    sample_concurrency: int = 6

    # ---- Optimization (fused PPO + Cosine LR) ----
    rl_loss_fn: str = "ppo"
    clip_low_threshold: float = 0.8
    clip_high_threshold: float = 1.2
    fb_micro_batch_size: int = 6
    max_reconnect_retries: int = 3
    learning_rate: float = 2.5e-5
    lr_min: float = 1.0e-5
    lr_warmup_steps: int = 3
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    weight_decay: float = 0.0
    max_steps: int = 80
    groups_per_batch: int = 6
    group_size: int = 5
    save_every: int = 10
    remove_constant_reward_groups: bool = True

    # ---- Cold-start RFT (Rejection-Sampling SFT) warmup ----
    enable_rft_warmup: bool = True
    rft_n_prompts: int = 16
    rft_group_size: int = 4
    rft_min_score: float = 0.55
    rft_max_per_prompt: int = 2
    rft_epochs: int = 2
    rft_lr: float = 5e-5

    # ---- Decoupled advantages & reward weights ----
    reward_mode: Literal["verifier", "judge"] = "verifier"
    w_compile: float = 0.05
    w_length: float = 0.05
    w_score: float = 0.90
    w_compile_adv: float = 0.25
    w_qual_adv: float = 0.75
    length_adv_coef: float = 0.30
    solo_qual_adv_coef: float = 0.50
    adv_clip: float = 1.5
    min_code_chars: int = 300
    max_code_chars: int = 8000

    # ---- LLM-as-a-Verifier (20-level A-T, top_logprobs<=5 ladder) ----
    verifier_model: str = "accounts/fireworks/models/glm-5p3-flash"
    verifier_reasoning_effort: str = "low"
    verifier_max_tokens: int = 1024
    verifier_n_evaluations: int = 2
    verifier_granularity: int = 20
    verifier_use_logprobs: bool = True
    verifier_top_logprobs: int = 5
    verifier_image_size: int = 448
    verifier_max_concurrency: int = 24

    # ---- Independent Held-out Evaluator ----
    evaluator_model: str = "accounts/fireworks/models/deepseek-v4p1-flash"
    evaluator_fallback_model: str = "accounts/fireworks/models/glm-5p3-flash"
    evaluator_api_base_url: str = "https://api.fireworks.ai/inference/v1"
    evaluator_api_key_env: str = "FIREWORKS_API_KEY"
    evaluator_reasoning_effort: str = "low"
    evaluator_max_tokens: int = 4096
    evaluator_letter_grades: int = 10
    evaluator_image_size: int = 448
    evaluator_max_concurrency: int = 24

    # ---- Data & local rendering ----
    prompt_tiers: tuple[int, ...] = (1,)
    use_adaptive_prompts: bool = True
    n_train_prompts: int = 256
    n_test_prompts: int = 50
    n_eval_prompts: int = 25
    eval_group_size: int = 3
    canvas_size: int = 512
    render_concurrency: int = 8
    render_timeout_s: float = 120.0
    prefer_gpu: bool = True
    min_brush_calls: int = 3
    seed: int = 0
    split_seed: int = 0

    # ---- Output ----
    run_name: str = ""
    output_root: str = str(WORKSPACE_ROOT / "runs")
