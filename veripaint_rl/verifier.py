"""Multimodal Self-Verification (top_logprobs<=5 ladder), Judge baseline, Evaluator & Decoupled Advantages."""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import math
import random
import re
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any

import httpx
from PIL import Image

from .config import RunConfig

logger = logging.getLogger(__name__)

GROUND_TRUTH_NOTE = (
    "Judge ONLY what is visible in the rendered painting(s). The code that "
    "produced them is not shown and does not matter. A blank, near-uniform, "
    "or noise-filled canvas is a complete failure regardless of intent. Do "
    "not assume effort or hidden detail: if you cannot see it, it does not count."
)

DEFAULT_CRITERIA: dict[str, str] = {
    "Subject and Prompt Fidelity": (
        "How accurately does the painting depict the requested subject, "
        "scene, and colors? Evaluate whether the main subject is clearly "
        "recognizable, its defining features are present, and any requested "
        "objects, relationships, or color attributes are represented. "
        "Score HIGH for a clear, specific, and faithful depiction. "
        "Score LOW for ambiguous shapes, missing defining features, "
        "incorrect subjects, or omitted scene elements. "
        "Ignore artistic technique and overall visual appeal."
    ),
    "Watercolor Technique": (
        "How skillfully does the painting use watercolor techniques? "
        "Evaluate the quality of translucent washes, pigment variation, "
        "color blending, layered brushstrokes, and the balance between "
        "soft and defined edges. Consider whether the brushwork feels "
        "intentional and whether the requested watercolor style, "
        "such as loose washes, wet-on-wet blending, or ink outlines, "
        "is convincingly executed. "
        "Score HIGH for expressive, controlled, and natural-looking "
        "watercolor effects. Score LOW for flat digital shapes, "
        "mechanical outlines, muddy washes, or random scribbles. "
        "Do not reward complexity or texture for their own sake. "
        "Ignore subject accuracy and overall composition."
    ),
    "Composition and Aesthetic Appeal": (
        "How visually appealing and artistically cohesive is the painting? "
        "Evaluate visual balance, focal point clarity, spatial arrangement, "
        "color harmony, contrast, and the intentional use of negative space. "
        "Consider whether the painting feels complete, expressive, and "
        "visually engaging within its intended style. "
        "Score HIGH for harmonious colors, effective visual hierarchy, "
        "balanced proportions, and a compelling overall impression. "
        "Score LOW for awkward framing, distracting clutter, poor color "
        "relationships, or visually incoherent arrangements. "
        "Minimalist compositions and intentional white space should "
        "not be penalized. Ignore subject accuracy and "
        "watercolor-specific technique."
    ),
}


@dataclass
class Verdict:
    criterion: str
    rep: int
    slot_a: int
    slot_b: int | None
    score_a: float
    score_b: float | None
    text: str
    truncated: bool
    used_logprobs: bool = False


@dataclass
class GroupScores:
    scores: list[float]
    verdicts: list[Verdict] = field(default_factory=list)
    n_calls: int = 0
    n_truncated: int = 0
    n_logprob_hits: int = 0


def top_is_tied(scores: list[float]) -> bool:
    if len(scores) < 2:
        return False
    top = max(scores)
    return sum(abs(s - top) < 1e-9 for s in scores) > 1


def compute_decoupled_advantages(
    compiled: list[bool],
    length_ok: list[bool],
    qual_scores: list[float],
    *,
    w_compile_adv: float = 0.25,
    w_qual_adv: float = 0.75,
    length_adv_coef: float = 0.30,
    solo_qual_adv_coef: float = 0.50,
    adv_clip: float = 1.5,
    code_chars: list[int] | None = None,
    max_code_chars: int = 8000,
) -> list[float]:
    """Decouple compile/format advantage from painting-quality advantage.

    - Compile & length gates are centered across all rollouts.
    - Quality score is centered strictly over compiled rollouts (n >= 2).
    - Solo compiled rollout (n == 1) uses solo_qual_adv_coef * (q_0 - 0.5).
    - Optional smooth excess length penalty when compiled code exceeds max_code_chars.
    """
    n = len(compiled)
    if n == 0:
        return []
    c_vals = [1.0 if c else 0.0 for c in compiled]
    l_vals = [1.0 if l else 0.0 for l in length_ok]
    c_mean = sum(c_vals) / n
    l_mean = sum(l_vals) / n

    valid_idx = [i for i, c in enumerate(compiled) if c]
    q_adv = [0.0] * n
    if len(valid_idx) >= 2:
        q_mean = sum(qual_scores[i] for i in valid_idx) / len(valid_idx)
        for i in valid_idx:
            q_adv[i] = w_qual_adv * (qual_scores[i] - q_mean)
    elif len(valid_idx) == 1:
        idx0 = valid_idx[0]
        q_adv[idx0] = w_qual_adv * solo_qual_adv_coef * (qual_scores[idx0] - 0.5)

    out: list[float] = []
    for i in range(n):
        c_adv = w_compile_adv * ((c_vals[i] - c_mean) + length_adv_coef * (l_vals[i] - l_mean))
        # Gate compile bonus: a degenerate/low-quality compiled painting must not be reinforced
        # just because sibling rollouts truncated or failed to compile.
        if compiled[i] and qual_scores[i] < 0.35:
            c_adv = min(0.0, c_adv)
        excess_pen = 0.0
        if code_chars is not None and compiled[i] and code_chars[i] > max_code_chars and max_code_chars > 0:
            excess_pen = min(0.25, 0.25 * (code_chars[i] - max_code_chars) / max_code_chars)
        val = max(-adv_clip, min(adv_clip, c_adv + q_adv[i] - excess_pen))
        out.append(float(val))
    return out


def _fit(image: Image.Image, size: int) -> Image.Image:
    im = image.convert("RGB")
    im.thumbnail((size, size))
    return im


def png_b64_url(image: Image.Image, size: int) -> str:
    buf = io.BytesIO()
    _fit(image, size).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def round_robin_pairs(n: int, rng: random.Random) -> list[tuple[int, int]]:
    pairs = [(a, b) if rng.random() < 0.5 else (b, a) for a, b in combinations(range(n), 2)]
    rng.shuffle(pairs)
    return pairs


def _mean_per_painting(verdicts: list[Verdict], n: int, ok: list[bool]) -> list[float]:
    total = [0.0] * n
    count = [0] * n
    for v, usable in zip(verdicts, ok, strict=True):
        if not usable:
            continue
        total[v.slot_a] += v.score_a
        count[v.slot_a] += 1
        if v.slot_b is not None and v.score_b is not None:
            total[v.slot_b] += v.score_b
            count[v.slot_b] += 1
    return [total[i] / count[i] if count[i] else 0.5 for i in range(n)]


def pairwise_prompt(problem: str, criterion: tuple[str, str], granularity: int = 20) -> str:
    name, description = criterion
    last = chr(ord("A") + granularity - 1)
    return (
        "You are an expert verifier of watercolor paintings. Compare TWO candidate "
        "paintings made for the same request on ONE criterion.\n\n"
        f"The candidates are watercolor paintings made by code for the painting request "
        f"in the task, attached as images. A letter grade of A means outstanding on the "
        f"criterion and {last} means a complete failure, e.g. a blank canvas or pure noise. "
        f"{GROUND_TRUTH_NOTE}\n\n"
        "Painting A: the FIRST attached image.\n"
        "Painting B: the SECOND attached image.\n\n"
        f"**Evaluation Guideline — {name}:**\n{description}\n\n"
        f"**Task (the painting request):**\n{problem}\n\n"
        f"Rate each painting on a {granularity}-point scale using letters A through {last}: "
        f"A = outstanding (best), {last} = complete failure (worst), letters in between evenly spaced.\n"
        "Compare both paintings concisely first, then END your reply with EXACTLY these two lines:\n"
        "<score_A>LETTER</score_A>\n"
        "<score_B>LETTER</score_B>\n"
    )


def absolute_prompt(problem: str, criterion: tuple[str, str], letter_grades: int = 10) -> str:
    name, description = criterion
    last = chr(ord("A") + letter_grades - 1)
    ask = (
        f'Grade the painting on this criterion ("{name}") with one letter from A '
        f"(outstanding) to {last} (complete failure), the letters in between "
        "evenly spaced.\n\n"
        "Reason it through first, then END your reply with exactly this line and "
        f"nothing after it, replacing the placeholder with a single letter A-{last}:\n"
        f"<score> LETTER_A_TO_{last} </score>\n"
    )
    return (
        "You are an expert reviewer of watercolor paintings. You will be given a "
        "painting request and one painting made for it, and you score it on ONE "
        f"criterion.\n\n{GROUND_TRUTH_NOTE}\n"
        f"\n**Evaluation Guideline — {name}:**\n{description}\n\n"
        + ask
        + f"\n**Task (the painting request):**\n{problem}\n"
        "\nThe painting is attached below.\n\nBegin your analysis now."
    )


_LETTER_TAG = re.compile(r"<score>\s*\**\s*([A-Za-z])(?![A-Za-z_])")


def _tag_pattern(tag: str) -> re.Pattern[str]:
    return re.compile(rf"<{re.escape(tag)}>\s*\**\s*([A-Za-z])(?![A-Za-z_])")


def extract_letter_score(text: str, letter_grades: int = 10, tag: str = "score") -> float | None:
    pat = _LETTER_TAG if tag == "score" else _tag_pattern(tag)
    matches = pat.findall(text or "")
    if not matches:
        return None
    index = ord(matches[-1].upper()) - ord("A")
    if not 0 <= index < letter_grades:
        return None
    return 1.0 - index / (letter_grades - 1)


def _letter_value_map(granularity: int) -> dict[str, float]:
    return {chr(ord("A") + i): 1.0 - i / (granularity - 1) for i in range(granularity)}


def extract_logprob_letter_score(
    text: str,
    logprobs_content: list[dict[str, Any]] | None,
    tag: str,
    granularity: int = 20,
) -> tuple[float | None, bool]:
    text_score = extract_letter_score(text, letter_grades=granularity, tag=tag)
    if not logprobs_content:
        return text_score, False

    val_map = _letter_value_map(granularity)
    pat = _tag_pattern(tag)
    pieces = [str(item.get("token", "")) for item in logprobs_content]
    joined = "".join(pieces)
    matches = list(pat.finditer(joined))
    if not matches:
        return text_score, False

    letter_char_idx = matches[-1].start(1)
    cursor = 0
    target_pos: int | None = None
    for idx, piece in enumerate(pieces):
        end = cursor + len(piece)
        if cursor <= letter_char_idx < end:
            target_pos = idx
            break
        cursor = end

    if target_pos is None:
        return text_score, False

    entry = logprobs_content[target_pos]
    top_lps = entry.get("top_logprobs") or []
    weights: dict[str, float] = {}
    for cand in top_lps:
        raw_tok = str(cand.get("token", "")).strip().upper()
        # Handle merged BPE tokens like ">B", " >A", "**B" in GLM-5.3-Flash tokenizer
        tok = raw_tok.lstrip(">* ").strip()
        if len(tok) == 1 and tok in val_map:
            lp = float(cand.get("logprob", -1e9))
            weights[tok] = max(weights.get(tok, -1e9), lp)

    if not weights:
        return text_score, False

    max_lp = max(weights.values())
    exp_w = {k: math.exp(v - max_lp) for k, v in weights.items()}
    z = sum(exp_w.values())
    if z <= 0.0:
        return text_score, False

    expected = sum((w / z) * val_map[k] for k, w in exp_w.items())
    return float(expected), True


class FireworksVisionHTTP:
    """Async OpenAI-compatible vision client with top_logprobs 5->2->None ladder & cost tracking."""

    def __init__(
        self,
        api_base_url: str,
        api_key: str,
        model: str,
        max_concurrency: int = 24,
        timeout_s: float = 180.0,
        price_in_per_1m: float = 0.15,
        price_out_per_1m: float = 0.50,
    ):
        self.model = model
        self.api_key = api_key
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._client = httpx.AsyncClient(
            base_url=api_base_url.rstrip("/"),
            timeout=timeout_s,
            limits=httpx.Limits(max_connections=max_concurrency, max_keepalive_connections=max_concurrency),
        )
        self._lp_cap: int | None = 5
        self._lp_warned = False
        self.total_prompt_tokens: int = 0
        self.total_completion_tokens: int = 0
        self.total_calls: int = 0
        self.price_in_per_1m = price_in_per_1m
        self.price_out_per_1m = price_out_per_1m

    @property
    def estimated_cost_usd(self) -> float:
        return (
            (self.total_prompt_tokens / 1_000_000.0) * self.price_in_per_1m
            + (self.total_completion_tokens / 1_000_000.0) * self.price_out_per_1m
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def chat_vision(
        self,
        prompt: str,
        image_urls: list[str],
        *,
        max_tokens: int = 1024,
        temperature: float = 0.2,
        reasoning_effort: str | None = "low",
        logprobs: bool = False,
        top_logprobs: int | None = None,
    ) -> tuple[str, list[dict[str, Any]] | None, bool]:
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for url in image_urls:
            content.append({"type": "image_url", "image_url": {"url": url}})

        body: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if reasoning_effort:
            body["reasoning_effort"] = reasoning_effort

        if logprobs and self._lp_cap is not None:
            req_lp = top_logprobs if top_logprobs is not None else self._lp_cap
            body["logprobs"] = True
            body["top_logprobs"] = min(req_lp, self._lp_cap)

        last_err = ""
        async with self._semaphore:
            for attempt in range(6):
                try:
                    resp = await self._client.post(
                        "/chat/completions",
                        json=body,
                        headers={"Authorization": f"Bearer {self.api_key}"},
                    )
                except httpx.HTTPError as e:
                    last_err = f"{type(e).__name__}: {e}"
                else:
                    if resp.status_code == 200:
                        data = resp.json() or {}
                        usage = data.get("usage") or {}
                        self.total_prompt_tokens += int(usage.get("prompt_tokens") or 0)
                        self.total_completion_tokens += int(usage.get("completion_tokens") or 0)
                        self.total_calls += 1
                        choices = data.get("choices") or []
                        if choices:
                            ch = choices[0]
                            msg = ch.get("message") or {}
                            text = msg.get("content") or ""
                            lp_obj = ch.get("logprobs") or {}
                            lp_content = lp_obj.get("content") if isinstance(lp_obj, dict) else None
                            truncated = ch.get("finish_reason") == "length" or not text
                            return text, lp_content, truncated
                        last_err = "HTTP 200 without choices"
                    else:
                        last_err = f"HTTP {resp.status_code}: {resp.text[:260]}"
                        if resp.status_code == 400 and body.get("logprobs"):
                            cur = int(body.get("top_logprobs") or 0)
                            if cur > 2:
                                self._lp_cap = 2
                                body["top_logprobs"] = 2
                                if not self._lp_warned:
                                    logger.warning(
                                        "top_logprobs=%d rejected (%s); stepping down to 2", cur, last_err
                                    )
                                    self._lp_warned = True
                                continue
                            self._lp_cap = None
                            body.pop("logprobs", None)
                            body.pop("top_logprobs", None)
                            logger.warning(
                                "Endpoint rejected logprobs (%s); disabling logprobs for this client",
                                last_err,
                            )
                            continue
                        if resp.status_code < 500 and resp.status_code != 429:
                            break
                await asyncio.sleep(min(30.0, 2.0 ** attempt) * (0.5 + random.random()))

        logger.warning("Fireworks vision call failed (%s): %s", self.model, last_err)
        return "", None, True


class FireworksPairwiseVerifier:
    def __init__(self, config: RunConfig, api_key: str):
        self.cfg = config
        self._http = FireworksVisionHTTP(
            api_base_url=config.inference_base_url,
            api_key=api_key,
            model=config.verifier_model,
            max_concurrency=config.verifier_max_concurrency,
        )

    @property
    def estimated_cost_usd(self) -> float:
        return self._http.estimated_cost_usd

    async def close(self) -> None:
        await self._http.close()

    async def score_single(self, problem: str, image: Image.Image) -> GroupScores:
        criteria = list(DEFAULT_CRITERIA.items())
        url = png_b64_url(image, self.cfg.verifier_image_size)

        async def run_crit(crit: tuple[str, str]) -> Verdict:
            prompt = absolute_prompt(problem, crit, self.cfg.verifier_granularity)
            text, lp_content, truncated = await self._http.chat_vision(
                prompt,
                [url],
                max_tokens=self.cfg.verifier_max_tokens,
                temperature=0.2 if self.cfg.verifier_use_logprobs else 1.0,
                reasoning_effort=self.cfg.verifier_reasoning_effort,
                logprobs=self.cfg.verifier_use_logprobs,
                top_logprobs=self.cfg.verifier_top_logprobs if self.cfg.verifier_use_logprobs else None,
            )
            sc, used_lp = extract_logprob_letter_score(
                text, lp_content, "score", self.cfg.verifier_granularity
            )
            return Verdict(
                criterion=crit[0],
                rep=0,
                slot_a=0,
                slot_b=None,
                score_a=0.5 if sc is None else sc,
                score_b=None,
                text=text,
                truncated=truncated or sc is None,
                used_logprobs=used_lp,
            )

        verdicts = list(await asyncio.gather(*(run_crit(c) for c in criteria)))
        usable = [not v.truncated for v in verdicts]
        return GroupScores(
            scores=_mean_per_painting(verdicts, 1, usable),
            verdicts=verdicts,
            n_calls=len(verdicts),
            n_truncated=sum(v.truncated for v in verdicts),
            n_logprob_hits=sum(v.used_logprobs for v in verdicts),
        )

    async def score_group(
        self, problem: str, images: list[Image.Image], seed: int = 0
    ) -> GroupScores:
        n = len(images)
        if n == 0:
            return GroupScores(scores=[])
        if n == 1:
            return await self.score_single(problem, images[0])

        criteria = list(DEFAULT_CRITERIA.items())
        urls = [png_b64_url(im, self.cfg.verifier_image_size) for im in images]
        jobs = [
            (a, b, crit, rep, rep % 2 == 1)
            for a, b in round_robin_pairs(n, random.Random(seed))
            for crit in criteria
            for rep in range(self.cfg.verifier_n_evaluations)
        ]

        async def run_one(job: tuple[int, int, tuple[str, str], int, bool]) -> Verdict:
            a, b, crit, rep, swap = job
            first, second = (b, a) if swap else (a, b)
            prompt = pairwise_prompt(problem, crit, self.cfg.verifier_granularity)
            text, lp_content, truncated = await self._http.chat_vision(
                prompt,
                [urls[first], urls[second]],
                max_tokens=self.cfg.verifier_max_tokens,
                temperature=0.2 if self.cfg.verifier_use_logprobs else 1.0,
                reasoning_effort=self.cfg.verifier_reasoning_effort,
                logprobs=self.cfg.verifier_use_logprobs,
                top_logprobs=self.cfg.verifier_top_logprobs if self.cfg.verifier_use_logprobs else None,
            )
            sa, used_a = extract_logprob_letter_score(
                text, lp_content, "score_A", self.cfg.verifier_granularity
            )
            sb, used_b = extract_logprob_letter_score(
                text, lp_content, "score_B", self.cfg.verifier_granularity
            )
            failed = truncated or sa is None or sb is None
            return Verdict(
                criterion=crit[0],
                rep=rep,
                slot_a=first,
                slot_b=second,
                score_a=0.5 if sa is None else sa,
                score_b=0.5 if sb is None else sb,
                text=text,
                truncated=failed,
                used_logprobs=used_a and used_b,
            )

        verdicts = list(await asyncio.gather(*(run_one(j) for j in jobs)))
        return GroupScores(
            scores=_mean_per_painting(verdicts, n, [True] * len(verdicts)),
            verdicts=verdicts,
            n_calls=len(verdicts),
            n_truncated=sum(v.truncated for v in verdicts),
            n_logprob_hits=sum(v.used_logprobs for v in verdicts),
        )


class FireworksAbsoluteScorer:
    def __init__(
        self,
        api_base_url: str,
        api_key: str,
        model: str,
        letter_grades: int = 10,
        image_size: int = 448,
        max_tokens: int = 1024,
        reasoning_effort: str | None = "low",
        max_concurrency: int = 24,
    ):
        self.model = model
        self.letter_grades = letter_grades
        self.image_size = image_size
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self._http = FireworksVisionHTTP(
            api_base_url=api_base_url,
            api_key=api_key,
            model=model,
            max_concurrency=max_concurrency,
        )

    @property
    def estimated_cost_usd(self) -> float:
        return self._http.estimated_cost_usd

    async def close(self) -> None:
        await self._http.close()

    async def score_group(
        self, problem: str, images: list[Image.Image], seed: int = 0
    ) -> GroupScores:
        del seed
        n = len(images)
        if n == 0:
            return GroupScores(scores=[])
        criteria = list(DEFAULT_CRITERIA.items())
        urls = [png_b64_url(im, self.image_size) for im in images]
        jobs = [(i, crit) for i in range(n) for crit in criteria]

        async def run_one(job: tuple[int, tuple[str, str]]) -> tuple[Verdict, bool]:
            i, crit = job
            prompt = absolute_prompt(problem, crit, self.letter_grades)
            text, _, truncated = await self._http.chat_vision(
                prompt,
                [urls[i]],
                max_tokens=self.max_tokens,
                temperature=0.2,
                reasoning_effort=self.reasoning_effort,
                logprobs=False,
            )
            score = extract_letter_score(text, self.letter_grades, tag="score")
            v = Verdict(
                criterion=crit[0],
                rep=0,
                slot_a=i,
                slot_b=None,
                score_a=0.5 if score is None else score,
                score_b=None,
                text=text,
                truncated=truncated or score is None,
            )
            return v, score is not None

        results = await asyncio.gather(*(run_one(j) for j in jobs))
        verdicts = [v for v, _ in results]
        usable = [ok for _, ok in results]
        return GroupScores(
            scores=_mean_per_painting(verdicts, n, usable),
            verdicts=verdicts,
            n_calls=len(verdicts),
            n_truncated=sum(v.truncated for v in verdicts),
        )
