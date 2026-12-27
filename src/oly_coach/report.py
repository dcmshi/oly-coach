"""Write the analysis as Markdown (for people) and JSON (for tools or an LLM coach)."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from .analysis import Result
from .types import RepAnalysis

ICON = {"fault": "✗", "warn": "!", "info": "·", "good": "✓"}
ORDER = {"fault": 0, "warn": 1, "info": 2, "good": 3}


def to_dict(res: Result) -> dict:
    d = asdict(res.analysis)
    d["stature_m"] = res.stature_m
    d["stature_source"] = ("given" if res.stature_given else "plate") if res.stature_m else None
    d["scale_source"] = "height" if res.plate_m_per_px else "plate"
    d["plate_m_per_px"] = res.plate_m_per_px
    d["filter"] = {"type": "butterworth", "order": 4, "zero_lag": True, "cutoff_hz": res.bar.cutoff_hz,
                   "residual_analysis_cutoff_hz": res.bar.residual_cutoff_hz}
    return d


def to_markdown(res: Result, title: str = "") -> str:
    an = res.analysis
    lines = [f"# {title or 'Lift analysis'}", "", f"**Lift:** {an.lift.replace('_', ' ')}  ",
             f"**Reps found:** {sum(not r.failed for r in an.reps)}"
             + (f" (and {sum(r.failed for r in an.reps)} failed attempt{'s' if sum(r.failed for r in an.reps) > 1 else ''})  "
                if any(r.failed for r in an.reps) else "  "), f"**Scale:** {an.m_per_px * 1000:.2f} mm per pixel "
             + (f"(from the lifter's height; the 450 mm plate alone gives {res.plate_m_per_px * 1000:.2f})"
                if res.plate_m_per_px else "(from the 450 mm plate)")]
    if res.stature_m and res.stature_given:
        lines.append(f"  \n**Lifter height as given:** {res.stature_m:.2f} m ({'bar and body' if res.plate_m_per_px else 'body'} measurements "
                     "are scaled to it, not to the plate)")
    elif res.stature_m:
        lines.append(f"  \n**Lifter height implied by that scale:** {res.stature_m:.2f} m")
    lines.append(f"  \n**Filter:** 4th-order zero-lag Butterworth low-pass at {res.bar.cutoff_hz:g} Hz on the bar path "
                 f"({an.fps:g} fps video)")
    lines.append("")
    lines.extend(f"> {note}" for note in an.notes)
    for r in an.reps:
        lines += ["", *rep_lines(r)]
    return "\n".join(lines) + "\n"


def rep_lines(r: RepAnalysis, metrics: bool = True) -> list[str]:
    """One rep's section of the report: its findings, most serious first, then its metrics."""
    lines = [f"## Rep {r.index}" + (" (failed attempt)" if r.failed else ""), ""]
    for f in sorted(r.findings, key=lambda f: ORDER[f.severity]):
        ref = f" _(reference: {'; '.join(filter(None, (f.threshold, f.source)))})_" if f.threshold or f.source else ""
        lines.append(f"- {ICON[f.severity]} **{f.severity}** — {f.message}{ref}")
    if metrics:
        lines += ["", "| metric | value |", "|---|---|"]
        for name, v in r.metrics.items():
            lines.append(f"| {name} | {v:.3f} |")
    return lines


def write(res: Result, out_dir: Path, title: str = "") -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    md, js = out_dir / "report.md", out_dir / "analysis.json"
    md.write_text(to_markdown(res, title), encoding="utf-8")
    js.write_text(json.dumps(to_dict(res), indent=2, default=float), encoding="utf-8")
    return md, js
