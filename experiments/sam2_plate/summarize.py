"""Print the results table from out/*/metrics_*.json, and how far two model sizes' centroids
are apart on the same clip (a cross-check where there is no detector to compare with).

Usage: python summarize.py
"""

from __future__ import annotations

import json

import numpy as np

from common import OUT, SCALE

rows = []
for f in sorted(OUT.glob("*/metrics_*.json")):
    m = json.loads(f.read_text())
    a, p = m["agreement_seen"], m["perf"]
    o, oin = a["centroid_minus_median_offset"], a["centroid_minus_median_offset_in_reps"]
    ma, mr, wf = m["missed_all"], m["missed_in_reps"], m["wrist_fallback_in_reps"]
    rows.append((m["key"], m["run"], m["frames"], f'{m["detector_seen_frac"]:.2f}', f'{m["detector_seen_frac_in_reps"]:.2f}',
                 f'{o["median_px"]}/{o["p90_px"]}', f'{o["median_r"]}/{o["p90_r"]}',
                 f'{oin["median_r"]}/{oin["p90_r"]}' if oin else "-",
                 f'{ma["n"]}: {ma["plausible"]:.3f}/{ma["odd"]:.3f}/{ma["none"]:.3f}',
                 f'{mr["n"]}: {mr["plausible"]:.3f}/{mr["odd"]:.3f}/{mr["none"]:.3f}' if mr["n"] else "0",
                 f'{wf["n"]}' if wf["n"] else "0",
                 p["fps"], p["load_s"], p["peak_vram_alloc_gb"], p["peak_rss_gb"]))
head = ("clip", "model", "frames", "det seen", "det seen in reps", "agree px med/p90", "agree r med/p90", "agree in reps r",
        "missed n: plaus/odd/none", "missed in reps", "wrist-only in reps", "fps", "load s", "VRAM GB", "RSS GB")
print("| " + " | ".join(head) + " |")
print("|" + "---|" * len(head))
for r in rows:
    print("| " + " | ".join(str(v) for v in r) + " |")



def core_centres(f):
    """Plate-disc centroid per frame (sleeve removed by opening), cached next to the SAM file."""
    import evaluate as ev

    cache = f.with_name("core_" + f.stem[4:] + ".npy")
    if cache.exists():
        return np.load(cache)
    sam = np.load(f)
    st = sam["stats"]
    p = int(sam["prompt"]) - int(sam["start"])
    masks = np.unpackbits(sam["packed"], axis=-1)[:, :, : int(sam["shape"][2])].astype(bool)
    core = ev.core_stats(masks, int(0.3 * min(st[p, 5], st[p, 6])) | 1)
    np.save(cache, core)
    return core


print("\ncross-model distance between plate-disc centroids (full-res px), frames where both have a mask:")
for d in sorted(p for p in OUT.iterdir() if p.is_dir()):
    runs = {f.stem[4:]: core_centres(f) for f in sorted(d.glob("sam_*.npz")) if "far" not in f.stem}
    names = list(runs)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = runs[names[i]], runs[names[j]]
            dist = np.hypot(a[:, 1] - b[:, 1], a[:, 2] - b[:, 2]) / SCALE
            ok = np.isfinite(dist)
            print(f"  {d.name}: {names[i]} vs {names[j]}: median {np.median(dist[ok]):.1f}, p99 {np.percentile(dist[ok], 99):.1f}, "
                  f"max {dist[ok].max():.1f}, frames >50px: {int((dist[ok] > 50).sum())}, one-sided empty: {int((~ok).sum())}")
