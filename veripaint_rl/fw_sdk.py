"""GLM-5.3-Flash tokenizer helpers & Fireworks Training SDK compatibility layer."""

from __future__ import annotations

import inspect
import logging
import math
from typing import Any

import numpy as np

from .config import RunConfig

logger = logging.getLogger(__name__)


def load_glm_tokenizer(model_id: str) -> Any:
    from transformers import AutoProcessor, AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        logger.info("Loaded AutoTokenizer for %s", model_id)
        return tok
    except Exception as e:
        logger.warning("AutoTokenizer failed (%s); falling back to AutoProcessor", e)
        proc = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        tok = getattr(proc, "tokenizer", proc)
        logger.info("Loaded tokenizer from AutoProcessor for %s", model_id)
        return tok


def build_prompt_tokens(
    tokenizer: Any,
    system_text: str,
    user_text: str,
    reasoning_effort: str = "low",
) -> list[int]:
    messages = [
        {"role": "system", "content": system_text},
        {"role": "user", "content": user_text},
    ]
    if hasattr(tokenizer, "apply_chat_template"):
        kwargs: dict[str, Any] = {"tokenize": True, "add_generation_prompt": True}
        for extra in ({"reasoning_effort": reasoning_effort}, {"clear_thinking": False}):
            try:
                _ = tokenizer.apply_chat_template(messages, **kwargs, **extra)
                kwargs.update(extra)
            except TypeError:
                pass
        ids = tokenizer.apply_chat_template(messages, **kwargs)
        if isinstance(ids, dict) or hasattr(ids, "input_ids"):
            ids = ids["input_ids"]
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        return [int(x) for x in ids]
    raw = f"System: {system_text}\n\nUser: {user_text}\n\nAssistant:"
    return [int(x) for x in tokenizer.encode(raw)]


def get_stop_sequences(tokenizer: Any) -> list[str]:
    stops: list[str] = []
    if getattr(tokenizer, "eos_token", None):
        stops.append(tokenizer.eos_token)
    for tok in ("<|endoftext|>", "<|user|>", "<|observation|>"):
        if tok not in stops:
            try:
                tid = tokenizer.convert_tokens_to_ids(tok)
                if tid is not None and tid != tokenizer.unk_token_id:
                    stops.append(tok)
            except Exception:
                pass
    return stops


def cosine_lr_with_warmup(
    step: int, total_steps: int, lr_max: float, lr_min: float, warmup_steps: int
) -> float:
    if total_steps <= 1:
        return lr_max
    if warmup_steps > 0 and step <= warmup_steps:
        return lr_min + (lr_max - lr_min) * (step / warmup_steps)
    progress = min(1.0, max(0.0, (step - warmup_steps) / max(1, total_steps - warmup_steps)))
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * progress))


def init_fireworks_training_sdk() -> dict[str, Any]:
    import fireworks.training.sdk as sdk

    def _find(name: str, modules: list[Any]) -> Any:
        for mod in modules:
            if mod is not None and hasattr(mod, name):
                return getattr(mod, name)
        raise ImportError(f"Could not locate {name} in fireworks.training SDK modules")

    sdk_types = None
    try:
        from fireworks.training.sdk import types as sdk_types  # type: ignore
    except Exception:
        pass
    fw_types = None
    try:
        from fireworks.training import types as fw_types  # type: ignore
    except Exception:
        pass

    mods = [sdk, sdk_types, fw_types]
    return {
        "sdk": sdk,
        "FiretitanServiceClient": _find("FiretitanServiceClient", mods),
        "AdamParams": _find("AdamParams", mods),
        "Datum": _find("Datum", mods),
        "ModelInput": _find("ModelInput", mods),
        "TensorData": _find("TensorData", mods),
        "SamplingParams": _find("SamplingParams", mods),
    }


def create_serverless_service(fw: dict[str, Any], config: RunConfig, api_key: str) -> Any:
    cls = fw["FiretitanServiceClient"]
    kwargs: dict[str, Any] = {
        "api_key": api_key,
        "base_url": config.serverless_training_url,
    }
    sig = inspect.signature(cls.__init__)
    if "training_tier" in sig.parameters:
        kwargs["training_tier"] = config.training_tier
    return cls(**kwargs)


def create_free_lora_trainer(service: Any, config: RunConfig) -> Any:
    fn = service.create_lora_training_client
    sig = inspect.signature(fn)
    kwargs: dict[str, Any] = {
        "base_model": config.base_model,
        "rank": config.lora_rank,
    }
    if "training_tier" in sig.parameters:
        kwargs["training_tier"] = config.training_tier
    elif "tier" in sig.parameters:
        kwargs["tier"] = config.training_tier
    return fn(**kwargs)


def save_sampler_checkpoint(trainer: Any, name: str) -> str:
    safe_name = name[:17]
    fut = trainer.save_weights_for_sampler(safe_name)
    res = fut.result() if hasattr(fut, "result") else fut
    return str(getattr(res, "path", res))


def create_checkpoint_sampler(service: Any, model_path: str, tokenizer: Any) -> Any:
    fn = service.create_sampling_client
    sig = inspect.signature(fn)
    kwargs: dict[str, Any] = {"model_path": model_path}
    if "tokenizer" in sig.parameters:
        kwargs["tokenizer"] = tokenizer
    return fn(**kwargs)


def _extract_sampler_runner(sampling_client: Any) -> Any:
    if hasattr(sampling_client, "sample"):
        return sampling_client
    if hasattr(sampling_client, "deployment_sampler"):
        return sampling_client.deployment_sampler
    raise AttributeError(
        f"Sampling client {type(sampling_client)} has neither .sample() nor .deployment_sampler"
    )


def unwrap_result(maybe_future: Any) -> Any:
    return maybe_future.result() if hasattr(maybe_future, "result") else maybe_future


def _make_sampling_params(
    fw: dict[str, Any],
    max_tokens: int,
    temperature: float,
    stop: list[str] | None = None,
    top_p: float | None = 0.95,
    top_k: int | None = 50,
) -> Any:
    sp_cls = fw["SamplingParams"]
    sig = inspect.signature(sp_cls)
    kwargs: dict[str, Any] = {"max_tokens": max_tokens, "temperature": temperature}
    if top_p is not None and "top_p" in sig.parameters:
        kwargs["top_p"] = top_p
    if top_k is not None and "top_k" in sig.parameters:
        kwargs["top_k"] = top_k
    if stop and "stop" in sig.parameters:
        kwargs["stop"] = stop
    if "logprobs" in sig.parameters:
        kwargs["logprobs"] = True
    try:
        return sp_cls(**kwargs)
    except TypeError:
        fb: dict[str, Any] = {"max_tokens": max_tokens, "temperature": temperature, "logprobs": True}
        if top_p is not None:
            fb["top_p"] = top_p
        if top_k is not None:
            fb["top_k"] = top_k
        return fb


def sample_from_checkpoint(
    fw: dict[str, Any],
    sampling_client: Any,
    prompt_tokens: list[int],
    num_samples: int,
    max_tokens: int,
    temperature: float,
    tokenizer: Any,
    stop: list[str] | None = None,
    top_p: float | None = 0.95,
    top_k: int | None = 50,
) -> list[dict[str, Any]]:
    runner = _extract_sampler_runner(sampling_client)
    model_input = fw["ModelInput"].from_ints(prompt_tokens)
    params = _make_sampling_params(fw, max_tokens, temperature, stop=stop, top_p=top_p, top_k=top_k)

    try:
        res = unwrap_result(
            runner.sample(prompt=model_input, num_samples=num_samples, sampling_params=params)
        )
    except TypeError:
        prompt_text = tokenizer.decode(prompt_tokens, skip_special_tokens=False)
        fb: dict[str, Any] = {"max_tokens": max_tokens, "temperature": temperature, "logprobs": True}
        if top_p is not None:
            fb["top_p"] = top_p
        if top_k is not None:
            fb["top_k"] = top_k
        res = unwrap_result(
            runner.sample(prompt=prompt_text, num_samples=num_samples, sampling_params=fb)
        )

    sequences = getattr(res, "sequences", res if isinstance(res, list) else [])
    out: list[dict[str, Any]] = []
    for seq in sequences:
        tokens = list(getattr(seq, "tokens", []) or [])
        logprobs = getattr(seq, "logprobs", None)
        if logprobs is not None:
            logprobs = [float(x) for x in logprobs]
        text = getattr(seq, "text", None)
        if text is None and tokens:
            text = tokenizer.decode(tokens, skip_special_tokens=True)
        out.append(
            {
                "tokens": [int(t) for t in tokens],
                "logprobs": logprobs,
                "text": text or "",
                "stop_reason": getattr(seq, "stop_reason", None),
            }
        )
    return out


def _to_tensor_data(fw: dict[str, Any], arr: np.ndarray) -> Any:
    td_cls = fw["TensorData"]
    if hasattr(td_cls, "from_numpy"):
        return td_cls.from_numpy(arr)
    import torch

    if hasattr(td_cls, "from_torch"):
        return td_cls.from_torch(torch.from_numpy(arr))
    raise AttributeError("TensorData has neither from_numpy nor from_torch")


def make_sft_datum(
    fw: dict[str, Any], prompt_tokens: list[int], completion_tokens: list[int]
) -> Any | None:
    """Build cross_entropy SFT Datum (0.0 weight on prompt, 1.0 on completion)."""
    if not prompt_tokens or not completion_tokens:
        return None
    full_seq = list(prompt_tokens) + list(completion_tokens)
    n_prefix = len(prompt_tokens) - 1
    model_input_arr = full_seq[:-1]
    target_arr = np.asarray(full_seq[1:], dtype=np.int64)
    weights_arr = np.asarray([0.0] * n_prefix + [1.0] * len(completion_tokens), dtype=np.float32)
    return fw["Datum"](
        model_input=fw["ModelInput"].from_ints(model_input_arr),
        loss_fn_inputs={
            "target_tokens": _to_tensor_data(fw, target_arr),
            "weights": _to_tensor_data(fw, weights_arr),
        },
    )


def make_rl_datum(
    fw: dict[str, Any],
    prompt_tokens: list[int],
    sampled_tokens: list[int],
    sampling_logprobs: list[float] | None,
    advantage: float,
) -> Any | None:
    """Build RL Datum strictly matching ppo / importance_sampling contract.

    loss_fn_inputs contains ONLY: target_tokens, logprobs, advantages (no weights key).
    """
    if not sampled_tokens or sampling_logprobs is None:
        return None
    if len(sampled_tokens) != len(sampling_logprobs):
        logger.warning(
            "Skipping rollout: len(tokens)=%d != len(logprobs)=%d",
            len(sampled_tokens),
            len(sampling_logprobs),
        )
        return None
    if len(prompt_tokens) < 1:
        return None

    full_seq = list(prompt_tokens) + list(sampled_tokens)
    n_prefix = len(prompt_tokens) - 1
    model_input_arr = full_seq[:-1]
    target_arr = np.asarray(full_seq[1:], dtype=np.int64)
    logprobs_arr = np.asarray([0.0] * n_prefix + list(sampling_logprobs), dtype=np.float32)
    adv_arr = np.asarray([0.0] * n_prefix + [float(advantage)] * len(sampled_tokens), dtype=np.float32)

    return fw["Datum"](
        model_input=fw["ModelInput"].from_ints(model_input_arr),
        loss_fn_inputs={
            "target_tokens": _to_tensor_data(fw, target_arr),
            "logprobs": _to_tensor_data(fw, logprobs_arr),
            "advantages": _to_tensor_data(fw, adv_arr),
        },
    )


def _is_capability_error(exc: Exception) -> bool:
    """Return True only for argument/loss-capability errors safe to fall back on."""
    if isinstance(exc, (TypeError, ValueError)):
        return True
    msg = f"{type(exc).__name__}: {exc}".lower()
    if "timeout" in msg or "timed out" in msg or "sequence failed" in msg:
        return False
    return any(
        tok in msg
        for tok in ("400", "422", "unsupported loss", "unknown loss", "not supported", "invalid loss")
    )


def run_rl_forward_backward(trainer: Any, datums: list[Any], config: RunConfig) -> str:
    """Submit RL forward_backward in micro-batches so large batches do not hit HTTP read timeouts.

    Never catches timeout or poisoned-sequence errors to retry on the same trainer;
    those propagate to train.py for clean unload + reconnect recovery.
    """
    chunk_size = max(1, int(getattr(config, "fb_micro_batch_size", 6)))
    chunks = [datums[i : i + chunk_size] for i in range(0, len(datums), chunk_size)]

    if config.rl_loss_fn == "ppo":
        loss_cfg = {
            "clip_low_threshold": config.clip_low_threshold,
            "clip_high_threshold": config.clip_high_threshold,
        }
        for idx, chunk in enumerate(chunks):
            try:
                unwrap_result(trainer.forward_backward(chunk, "ppo", loss_cfg))
            except Exception as exc:
                if idx == 0 and _is_capability_error(exc):
                    logger.warning("PPO forward_backward rejected (%s); trying loss_fn_config kwarg", exc)
                    try:
                        unwrap_result(trainer.forward_backward(chunk, loss_fn="ppo", loss_fn_config=loss_cfg))
                    except Exception as exc2:
                        if _is_capability_error(exc2):
                            logger.warning(
                                "PPO unavailable (%s); falling back to importance_sampling for this batch",
                                exc2,
                            )
                            for rem in chunks[idx:]:
                                unwrap_result(trainer.forward_backward(rem, loss_fn="importance_sampling"))
                            return "importance_sampling"
                        raise
                else:
                    raise
        return "ppo"

    if config.rl_loss_fn == "cispo":
        for idx, chunk in enumerate(chunks):
            try:
                unwrap_result(trainer.forward_backward(chunk, loss_fn="cispo"))
            except Exception as exc:
                if idx == 0 and _is_capability_error(exc):
                    logger.warning("CISPO unavailable (%s); falling back to importance_sampling", exc)
                    for rem in chunks[idx:]:
                        unwrap_result(trainer.forward_backward(rem, loss_fn="importance_sampling"))
                    return "importance_sampling"
                raise
        return "cispo"

    for chunk in chunks:
        unwrap_result(trainer.forward_backward(chunk, loss_fn="importance_sampling"))
    return "importance_sampling"


def run_rl_optim_step(trainer: Any, adam_params: Any) -> None:
    """Run optimizer step with num_loss_tokens normalization so long sequences do not dominate RL updates."""
    sig = inspect.signature(trainer.optim_step)
    if "grad_accumulation_normalization" in sig.parameters:
        unwrap_result(
            trainer.optim_step(adam_params, grad_accumulation_normalization="num_loss_tokens")
        )
    else:
        unwrap_result(trainer.optim_step(adam_params))


def save_trainer_state(trainer: Any, name: str) -> str:
    """Save resumable DCP trainer state (weights + optimizer) and return its path."""
    safe_name = name[:17]
    fut = trainer.save_state(safe_name)
    res = unwrap_result(fut)
    return str(getattr(res, "path", res))


def reconnect_trainer_from_state(service: Any, state_path: str) -> Any:
    """Restore a training client from a DCP state_path (optimizer state preferred)."""
    if hasattr(service, "create_training_client_from_state_with_optimizer"):
        try:
            return service.create_training_client_from_state_with_optimizer(state_path)
        except Exception as exc:
            logger.warning("Restore with optimizer failed (%s); trying weights-only state restore", exc)
    return service.create_training_client_from_state(state_path)


def _parse_sampler_path(sampler_path: str) -> tuple[str, str]:
    """Parse '<account_id>/<run_id>/<ckpt_suffix>' into (account_id, '<run_id>-<ckpt_suffix>')."""
    parts = [p.strip() for p in (sampler_path or "").strip("/").split("/") if p.strip()]
    if len(parts) != 3:
        raise ValueError(
            f"Invalid sampler_path {sampler_path!r}; expected '<account_id>/<run_id>/<ckpt_suffix>'"
        )
    account_id, run_id, ckpt_suffix = parts
    return account_id, f"{run_id}-{ckpt_suffix}"


def resolve_session_checkpoint_name(
    api_key: str,
    sampler_path: str,
    session_name: str | None = None,
    timeout_s: float = 20.0,
) -> str:
    """Resolve a serverless sampler_path to its 4-segment promotable session checkpoint name."""
    import httpx
    from fireworks.training.sdk.fireworks_client import FireworksClient

    account_id, target_id = _parse_sampler_path(sampler_path)
    fc = FireworksClient(api_key=api_key)

    candidate_sessions: list[str] = []
    if session_name:
        candidate_sessions.append(session_name)

    headers = {"Authorization": f"Bearer {api_key}"}
    try:
        resp = httpx.get(
            f"https://api.fireworks.ai/v1/accounts/{account_id}/trainingSessions",
            headers=headers,
            timeout=timeout_s,
        )
        if resp.status_code == 200:
            data = resp.json() or {}
            sessions = data.get("trainingSessions") or data.get("training_sessions") or []
            for s in sessions:
                s_name = str(s.get("name") or "").strip()
                if s_name and s_name not in candidate_sessions:
                    candidate_sessions.append(s_name)
    except Exception as exc:
        logger.warning("Failed to list trainingSessions for %s: %s", account_id, exc)

    for s_name in candidate_sessions:
        try:
            ckpts = fc.list_training_session_checkpoints(s_name)
        except Exception as exc:
            logger.debug("Skipping session %s while resolving checkpoint (%s)", s_name, exc)
            continue
        for c in ckpts:
            c_name = str(c.get("name") or "")
            if c_name.endswith(f"/{target_id}"):
                if not c.get("promotable", False):
                    raise RuntimeError(f"Checkpoint {c_name} was found but is not promotable.")
                return c_name

    raise RuntimeError(
        f"Could not find promotable serverless session checkpoint for {sampler_path!r} "
        f"(target_id={target_id!r}) across {len(candidate_sessions)} session(s)."
    )


def warm_start_from_sampler_checkpoint(
    api_key: str,
    trainer: Any,
    sampler_path: str,
    base_model: str,
    output_model_id: str,
    session_name: str | None = None,
) -> str:
    """Promote a serverless session checkpoint to a PEFT model resource and load its adapter weights."""
    from fireworks.training.sdk.fireworks_client import FireworksClient

    account_id, _ = _parse_sampler_path(sampler_path)
    session_ckpt_name = resolve_session_checkpoint_name(
        api_key=api_key,
        sampler_path=sampler_path,
        session_name=session_name,
    )
    logger.info("Promoting serverless checkpoint %s -> accounts/%s/models/%s", session_ckpt_name, account_id, output_model_id)
    fc = FireworksClient(api_key=api_key)
    promoted = fc.promote_session_checkpoint(
        name=session_ckpt_name,
        output_model_id=output_model_id,
        base_model=base_model,
    )
    model_name = ""
    if isinstance(promoted, dict):
        model_name = str(promoted.get("name") or promoted.get("model") or "")
    else:
        model_name = str(getattr(promoted, "name", "") or promoted)
    if not model_name.startswith("accounts/"):
        model_name = f"accounts/{account_id}/models/{output_model_id}"
    unwrap_result(trainer.load_adapter(model_name))
    return model_name


def list_fireworks_accounts(api_key: str, timeout_s: float = 20.0) -> list[str]:
    import httpx

    headers = {"Authorization": f"Bearer {api_key}"}
    try:
        resp = httpx.get("https://api.fireworks.ai/v1/accounts", headers=headers, timeout=timeout_s)
        if resp.status_code != 200:
            logger.warning("GET /v1/accounts HTTP %d: %s", resp.status_code, resp.text[:200])
            return []
        data = resp.json() or {}
        items = data.get("accounts") or (data if isinstance(data, list) else [])
        out: list[str] = []
        for item in items:
            raw = item.get("name") or item.get("id") or ""
            acct_id = raw.split("/")[-1].strip()
            if acct_id:
                out.append(acct_id)
        return out
    except Exception as e:
        logger.warning("Failed to list Fireworks accounts: %s", e)
        return []


def cleanup_active_serverless_sessions(
    api_key: str,
    only_session_id: str | None = None,
    timeout_s: float = 20.0,
) -> list[str]:
    import httpx

    headers = {"Authorization": f"Bearer {api_key}"}
    accounts = list_fireworks_accounts(api_key, timeout_s=timeout_s)
    deleted: list[str] = []
    if not accounts:
        return deleted

    for acct_id in accounts:
        base_url = f"https://api.fireworks.ai/v1/accounts/{acct_id}/trainingSessions"
        targets: list[str] = []
        if only_session_id:
            targets = [only_session_id.split("/")[-1].strip()]
        else:
            try:
                resp = httpx.get(base_url, headers=headers, timeout=timeout_s)
                if resp.status_code != 200:
                    logger.warning("GET trainingSessions (%s) HTTP %d", acct_id, resp.status_code)
                    continue
                data = resp.json() or {}
                sessions = data.get("trainingSessions") or data.get("training_sessions") or []
                for s in sessions:
                    state = str(s.get("state") or "").upper()
                    if state in ("EXPIRED", "DELETED"):
                        continue
                    raw = s.get("name") or s.get("id") or s.get("trainingSessionId") or ""
                    sid = raw.split("/")[-1].strip()
                    if sid:
                        targets.append(sid)
            except Exception as e:
                logger.warning("Failed to list trainingSessions for %s: %s", acct_id, e)
                continue

        for sid in targets:
            try:
                d_resp = httpx.delete(f"{base_url}/{sid}", headers=headers, timeout=timeout_s)
                if d_resp.status_code in (200, 204):
                    print(f"Deleted trainingSession: accounts/{acct_id}/trainingSessions/{sid} (HTTP {d_resp.status_code})")
                    deleted.append(sid)
                elif d_resp.status_code == 404:
                    logger.info("trainingSession %s already gone (HTTP 404)", sid)
                else:
                    logger.warning("DELETE trainingSession %s HTTP %d: %s", sid, d_resp.status_code, d_resp.text[:200])
            except Exception as e:
                logger.warning("Failed to delete trainingSession %s: %s", sid, e)
    return deleted


def close_trainer_and_service(
    trainer: Any | None,
    service: Any | None,
    api_key: str,
    delete_remote_session: bool = True,
) -> None:
    sid = getattr(service, "training_session_id", None) if service is not None else None
    if trainer is not None and hasattr(trainer, "close"):
        try:
            trainer.close()
        except Exception as e:
            logger.warning("trainer.close() warning: %s", e)
    if service is not None and hasattr(service, "close"):
        try:
            service.close()
        except Exception as e:
            logger.warning("service.close() warning: %s", e)
    if delete_remote_session and sid:
        cleanup_active_serverless_sessions(api_key, only_session_id=str(sid))
