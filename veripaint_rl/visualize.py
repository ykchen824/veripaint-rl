"""Headless visualization utilities for local VeriPaint-RL runs."""

from __future__ import annotations

import argparse
import html
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

from .config import configure_windows_stdio


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _smooth(ys: list[float], k: int = 3) -> list[float]:
    if k <= 1 or len(ys) <= 1:
        return ys
    return [sum(ys[max(0, i - k + 1) : i + 1]) / len(ys[max(0, i - k + 1) : i + 1]) for i in range(len(ys))]


def build_gallery_and_progression(artifact_root: Path, split: str, out_html: Path, thumb: int = 160) -> None:
    rows = [r for r in _load_jsonl(artifact_root / "index.jsonl") if r.get("split") == split]
    if not rows:
        return
    by_step: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_step[int(r["iteration"])].append(r)
    sorted_steps = sorted(by_step)
    top_k = 3
    sheet = Image.new("RGB", (90 + top_k * (thumb + 6), max(1, len(sorted_steps)) * (thumb + 6)), "white")
    draw = ImageDraw.Draw(sheet)
    for ri, s in enumerate(sorted_steps):
        y = ri * (thumb + 6)
        draw.text((6, y + thumb // 2 - 6), f"step {s}", fill="black")
        key_fn = (
            (lambda r: -(r["eval_score"] if r.get("eval_score") is not None else -1.0))
            if split == "test"
            else (lambda r: -r["reward"])
        )
        best = sorted([r for r in by_step[s] if r.get("png_path")], key=key_fn)[:top_k]
        for ci, r in enumerate(best):
            p = artifact_root / r["png_path"]
            if p.exists():
                im = Image.open(p).convert("RGB")
                im.thumbnail((thumb, thumb))
                x = 90 + ci * (thumb + 6)
                sheet.paste(im, (x, y))
                val = r["eval_score"] if split == "test" and r.get("eval_score") is not None else r["reward"]
                draw.text((x + 4, y + 2), f"{val:.2f}", fill="black")
    prog_path = artifact_root / f"progression_{split}.png"
    sheet.save(prog_path)

    parts = [
        "<html><head><meta charset='utf-8'><style>"
        "body{font-family:system-ui,sans-serif;margin:20px;background:#fafafa}"
        ".grid{display:flex;flex-wrap:wrap;gap:10px}"
        ".card{width:220px;background:#fff;border:1px solid #ddd;border-radius:6px;padding:6px;font-size:12px}"
        ".card img{width:206px;height:206px;object-fit:contain;border:1px solid #eee}"
        "</style></head><body>",
        f"<h1>VeriPaint-RL GLM 5.3 Flash — {html.escape(split)}</h1>",
    ]
    for s in sorted_steps:
        parts.append(f"<h2>Step {s}</h2><div class='grid'>")
        for r in by_step[s][:24]:
            img_tag = f"<img src='{r['png_path']}'/>" if r.get("png_path") else "<div>(no image)</div>"
            val = r.get("eval_score") if split == "test" else r.get("reward")
            val_str = f"{val:.3f}" if val is not None else "n/a"
            parts.append(
                f"<div class='card'>{img_tag}<div><b>{html.escape(r['prompt'])}</b></div>"
                f"<div>score={val_str} | compiled={r['compiled']}</div></div>"
            )
        parts.append("</div>")
    parts.append("</body></html>")
    out_html.write_text("\n".join(parts), encoding="utf-8")
    print(f"Saved {prog_path} and {out_html}")


def visualize(run_dir: Path) -> None:
    configure_windows_stdio()
    artifact_dir = run_dir / "paintings"
    eval_dir = run_dir / "heldout_eval"
    eval_artifacts_dir = eval_dir / "paintings"

    train_rows = _load_jsonl(run_dir / "metrics.jsonl")
    eval_rows = _load_jsonl(eval_dir / "metrics.jsonl")

    panels = [
        (eval_rows, "test/env/all/eval_strong/score", "Held-out Score (Overall)"),
        (eval_rows, "test/env/all/eval_strong/score_if_compiled", "Held-out Quality (Compiled Only)"),
        (train_rows, "env/all/reward/compile_ok", "Compile Gate Pass Rate"),
        (train_rows, "env/all/reward/score_if_compiled", "Verifier Score (Compiled)"),
        (train_rows, "env/all/scorer/logprob_frac", "Verifier Logprob Hit Rate"),
        (train_rows, "env/all/code/chars", "Code Length (chars)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    for ax, (rows, key, title) in zip(axes.flat, panels):
        xs = [int(r["step"]) for r in rows if key in r and "step" in r]
        ys = [float(r[key]) for r in rows if key in r and "step" in r]
        if xs:
            ax.plot(xs, ys, alpha=0.35, label="raw")
            ax.plot(xs, _smooth(ys, 3), linewidth=2.0, label="smooth(3)")
            ax.legend(fontsize=8)
        else:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title)
        ax.set_xlabel("step")
        ax.grid(alpha=0.25)
    fig.savefig(run_dir / "curves.png", dpi=150)
    plt.close(fig)
    print(f"Saved {run_dir / 'curves.png'}")

    # Before vs After
    eval_index = _load_jsonl(eval_artifacts_dir / "index.jsonl")
    if eval_index:
        steps_avail = sorted({int(r["iteration"]) for r in eval_index})
        first_step, last_step = steps_avail[0], steps_avail[-1]
        by_ps: dict[tuple[str, int], dict[str, Any]] = {}
        for r in eval_index:
            k = (r["prompt_id"], int(r["iteration"]))
            sv = r["eval_score"] if r.get("eval_score") is not None else -1.0
            cur = by_ps.get(k)
            if cur is None or sv > (cur["eval_score"] if cur.get("eval_score") is not None else -1.0):
                by_ps[k] = r
        common = sorted({pid for (pid, s) in by_ps if s == first_step} & {pid for (pid, s) in by_ps if s == last_step})[:5]
        if common:
            fig, axes = plt.subplots(len(common), 2, figsize=(7.5, 3.2 * len(common)), constrained_layout=True)
            if len(common) == 1:
                axes = [axes]
            for row_ax, pid in zip(axes, common):
                for ax, s, label in zip(row_ax, (first_step, last_step), (f"Step {first_step} (Base)", f"Step {last_step} (Trained)")):
                    rec = by_ps[(pid, s)]
                    if rec.get("png_path") and (eval_artifacts_dir / rec["png_path"]).exists():
                        ax.imshow(Image.open(eval_artifacts_dir / rec["png_path"]))
                    else:
                        ax.text(0.5, 0.5, (rec.get("render_error") or "no image")[:60], ha="center", va="center", fontsize=8, wrap=True)
                    ev_s = rec.get("eval_score")
                    ax.set_title(
                        f"{label} | eval={ev_s:.2f}\n{rec['prompt'][:42]}" if ev_s is not None else f"{label}\n{rec['prompt'][:42]}",
                        fontsize=8,
                    )
                    ax.axis("off")
            fig.savefig(run_dir / "before_after.png", dpi=150)
            plt.close(fig)
            print(f"Saved {run_dir / 'before_after.png'}")

    build_gallery_and_progression(artifact_dir, "train", artifact_dir / "gallery_train.html")
    build_gallery_and_progression(eval_artifacts_dir, "test", eval_artifacts_dir / "gallery_test.html")


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize VeriPaint-RL run results")
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    visualize(args.run_dir)


if __name__ == "__main__":
    main()
