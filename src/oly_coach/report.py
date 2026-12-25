"""Write the analysis as Markdown (for people) and JSON (for tools or an LLM coach)."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from .analysis import Result

ICON = {"fault": "✗", "warn": "!", "info": "·", "good": "✓"}
ORDER = {"fault": 0, "warn": 1, "info": 2, "good": 3}


def to_dict(res: Result) -> dict:
    d = asdict(res.analysis)
    d["stature_m"] = res.stature_m
    return d


def to_markdown(res: Result, title: str = "") -> str:
    an = res.analysis
    lines = [f"# {title or 'Lift analysis'}", "", f"**Lift:** {an.lift.replace('_', ' ')}  ",
             f"**Reps found:** {len(an.reps)}  ", f"**Scale:** {an.m_per_px * 1000:.2f} mm per pixel (from the 450 mm plate)"]
    if res.stature_m:
        lines.append(f"  \n**Lifter height implied by that scale:** {res.stature_m:.2f} m")
    lines.append("")
    for note in an.notes:
        lines.append(f"> {note}")
    for r in an.reps:
        lines += ["", f"## Rep {r.index}", ""]
        for f in sorted(r.findings, key=lambda f: ORDER[f.severity]):
            ref = f" _(reference: {f.threshold}; {f.source})_" if f.threshold or f.source else ""
            lines.append(f"- {ICON[f.severity]} **{f.severity}** — {f.message}{ref}")
        lines += ["", "| metric | value |", "|---|---|"]
        for name, v in r.metrics.items():
            lines.append(f"| {name} | {v:.3f} |")
    return "\n".join(lines) + "\n"


def write(res: Result, out_dir: Path, title: str = "") -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    md, js = out_dir / "report.md", out_dir / "analysis.json"
    md.write_text(to_markdown(res, title), encoding="utf-8")
    js.write_text(json.dumps(to_dict(res), indent=2, default=float), encoding="utf-8")
    return md, js
