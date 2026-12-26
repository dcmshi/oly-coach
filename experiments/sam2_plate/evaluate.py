"""Stage 3: compare a SAM 2 run with the detector and the fused (wrist-fallback) track.

Usage: python evaluate.py <key> <model>[_tag] [--sheet-frames a,b,c]
Writes out/<key>/metrics_<name>.json, sheet_<name>.jpg (detector-missed frames) and height_<name>.png.
All distances are in full-resolution pixels.
"""

from __future__ import annotations

import argparse
import json

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import OUT, SCALE

COLS = ("area", "cx", "cy", "bx", "by", "bw", "bh", "ex", "ey", "ea", "eb", "solidity", "ncomp", "largest")


def interp_nan(x: np.ndarray) -> np.ndarray:
    out = x.copy()
    for j in range(x.shape[1]):
        ok = np.isfinite(x[:, j])
        if ok.sum() >= 2:
            out[:, j] = np.interp(np.arange(len(x)), np.flatnonzero(ok), x[ok, j])
    return out


def load(key: str, name: str, det_file: str = "det.npz"):
    out = OUT / key
    det = np.load(out / det_file)
    sam = np.load(out / f"sam_{name}.npz")
    st = {c: sam["stats"][:, i] for i, c in enumerate(COLS)}
    start = int(sam["start"])
    n = len(sam["stats"])
    sl = slice(start, start + n)
    d = {k: det[k][sl] for k in ("plate_xy", "plate_r", "plate_conf", "bar_xy", "bar_conf", "grip")}
    d["reps"] = det["reps"] - start
    d["bg_plates"] = det["bg_plates"]
    return out, det, sam, st, d, start, n


def core_stats(masks: np.ndarray, k: int) -> np.ndarray:
    """Per frame (area, cx, cy, solidity, ellipse_fill) of the mask after a morphological opening.

    SAM 2 segments the plate together with the bar sleeve sticking out of it; opening with a
    disc about a third of the plate's width removes the sleeve and leaves the plate's disc.
    """
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    out = np.full((len(masks), 5), np.nan)
    for i, m in enumerate(masks):
        filled = np.zeros(m.shape, np.uint8)  # fill holes (the hub, specular spots) first
        cv2.drawContours(filled, cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, 1, -1)
        c = cv2.morphologyEx(filled, cv2.MORPH_OPEN, ker)
        n, lab, st, cen = cv2.connectedComponentsWithStats(c, connectivity=8)
        if n < 2:
            out[i, 0] = 0
            continue
        big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        area = float(st[big, cv2.CC_STAT_AREA])
        cnts, _ = cv2.findContours((lab == big).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cn = max(cnts, key=len)
        sol = area / max(cv2.contourArea(cv2.convexHull(cn)), 1.0)
        fill = np.nan
        if len(cn) >= 5:
            (_, _), (w, h), _ = cv2.fitEllipse(cn)
            fill = area / max(np.pi * w * h / 4, 1.0)
        out[i] = (area, cen[big][0], cen[big][1], sol, fill)
    return out


def classify(core: np.ndarray, prompt_local: int):
    """Per-frame label of the SAM mask: 'none', 'plausible' (area within +-40% of the prompt
    frame's and close to a filled ellipse) or 'odd'."""
    a0 = float(np.nanmedian(core[max(0, prompt_local - 15): prompt_local + 16, 0]))  # around the prompt frame
    ratio = core[:, 0] / a0
    none = ~(core[:, 0] > 0.05 * a0)
    plausible = ~none & (ratio > 0.6) & (ratio < 1.4) & (core[:, 3] > 0.93) & (np.abs(core[:, 4] - 1) < 0.1)
    lab = np.where(none, "none", np.where(plausible, "plausible", "odd"))
    return lab, ratio


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("key")
    ap.add_argument("name")
    ap.add_argument("--sheet-frames", default="")
    ap.add_argument("--det", default="det.npz")
    args = ap.parse_args()
    out, det, sam, st, d, start, n = load(args.key, args.name, args.det)
    prompt = int(sam["prompt"]) - start
    seen = d["plate_conf"] > 0.5
    r = float(np.nanmedian(d["plate_r"][seen]))
    masks = np.unpackbits(sam["packed"], axis=-1)[:, :, : int(sam["shape"][2])].astype(bool)
    k = int(0.3 * min(st["bw"][prompt], st["bh"][prompt])) | 1
    core = core_stats(masks, k)
    lab, ratio = classify(core, prompt)
    raw_cen = np.stack([st["cx"], st["cy"]], 1) / SCALE  # centroid of the raw mask (plate + sleeve)
    cen = core[:, 1:3] / SCALE  # centroid of the opened mask: the plate disc
    box = np.stack([st["bx"], st["by"]], 1) / SCALE  # mask bounding-box centre
    ell = np.stack([st["ex"], st["ey"]], 1) / SCALE  # fitted-ellipse centre
    in_rep = np.zeros(n, bool)
    for a, b in d["reps"]:
        in_rep[max(0, a): max(0, b) + 1] = True
    # where the plate "should" be according to the current pipeline: fused bar centre plus the
    # plate-minus-bar offset interpolated between detections (wrist fallback in the gaps)
    off = np.where(seen[:, None], d["plate_xy"] - d["bar_xy"], np.nan)
    expect = d["bar_xy"] + interp_nan(off)

    def dist(a, b):
        return np.linalg.norm(a - b, axis=1)

    def summ(x):
        x = x[np.isfinite(x)]
        if not len(x):
            return None
        return {"n": int(len(x)), "median_px": round(float(np.median(x)), 1), "p90_px": round(float(np.percentile(x, 90)), 1),
                "median_r": round(float(np.median(x)) / r, 3), "p90_r": round(float(np.percentile(x, 90)) / r, 3),
                "frac_gt_0.5r": round(float((x > 0.5 * r).mean()), 3)}

    def missed_block(mask):
        k = int(mask.sum())
        if not k:
            return {"n": 0}
        pl = mask & (lab == "plausible")
        dd = dist(cen, expect)
        return {"n": k, "plausible": round(float(pl.sum() / k), 3), "odd": round(float((mask & (lab == "odd")).sum() / k), 3),
                "none": round(float((mask & (lab == "none")).sum() / k), 3),
                "plausible_and_within_1r_of_fallback": round(float((pl & (dd < r)).sum() / k), 3),
                "plausible_but_gt_1r_from_fallback": round(float((pl & (dd >= r)).sum() / k), 3),
                "sam_vs_fallback_when_plausible": summ(dd[pl])}

    has = lab != "none"
    # The detector's centre is the hub; the mask centroid is the middle of the plate's visible
    # silhouette (face + thickness), a near-constant offset at this camera angle. The pipeline
    # already removes slow plate-to-grip offsets, so what matters is the scatter around it.
    shift = np.nanmedian((cen - d["plate_xy"])[seen & has], axis=0)
    m = {
        "key": args.key, "run": args.name, "perf": json.loads(str(sam["perf"])), "plate_radius_px": round(r, 1),
        "frames": n, "detector_seen_frac": round(float(seen.mean()), 3),
        "detector_seen_frac_in_reps": round(float(seen[in_rep].mean()), 3) if in_rep.any() else None,
        "agreement_seen": {
            "sam_has_mask_frac": round(float(has[seen].mean()), 3),
            "labels": {k: round(float((lab[seen] == k).mean()), 3) for k in ("plausible", "odd", "none")},
            "centroid": summ(dist(cen, d["plate_xy"])[seen & has]),
            "centroid_minus_median_offset": summ(dist(cen - shift, d["plate_xy"])[seen & has]),
            "centroid_minus_median_offset_in_reps": summ(dist(cen - shift, d["plate_xy"])[seen & has & in_rep]),
            "median_offset_px": [round(float(v), 1) for v in shift],
            "raw_mask_centroid": summ(dist(raw_cen, d["plate_xy"])[seen & has]),
            "bbox_centre": summ(dist(box, d["plate_xy"])[seen & has]),
            "ellipse_centre": summ(dist(ell, d["plate_xy"])[seen & has]),
            "centroid_when_plausible": summ(dist(cen, d["plate_xy"])[seen & (lab == "plausible")]),
            "centroid_in_reps": summ(dist(cen, d["plate_xy"])[seen & has & in_rep]),
        },
        "missed_all": missed_block(~seen),
        "missed_in_reps": missed_block(~seen & in_rep),
        # frames where the pipeline had NO plate at all (neither side) and followed the wrists
        "wrist_fallback_all": missed_block(~(d["bar_conf"] > 0.5)),
        "wrist_fallback_in_reps": missed_block(~(d["bar_conf"] > 0.5) & in_rep),
        "object_score_logit_min": round(float(np.nanmin(sam["obj_score"])), 2),
        "odd_or_none_frames": [int(v) + start for v in np.flatnonzero(lab != "plausible")][:400],
        "area_ratio_pcts_5_50_95": [round(float(v), 2) for v in np.nanpercentile(ratio, [5, 50, 95])],
    }
    (out / f"metrics_{args.name}.json").write_text(json.dumps(m, indent=1))
    print(json.dumps({k_: v for k_, v in m.items() if k_ != "odd_or_none_frames"}, indent=1))
    print("odd/none frames:", m["odd_or_none_frames"])

    # ---- contact sheet: 16 detector-missed frames, in-rep ones first
    if args.sheet_frames:
        pick = [int(v) - start for v in args.sheet_frames.split(",")]
    else:
        near_rep = np.zeros(n, bool)
        for a, b in d["reps"]:
            near_rep[max(0, a - 20): max(0, b) + 21] = True
        a_ = np.flatnonzero(~seen & near_rep)
        b_ = np.flatnonzero(~seen & ~near_rep)
        k = min(16, len(a_))
        pick = list(a_[np.linspace(0, len(a_) - 1, k).astype(int)]) if k else []
        if len(pick) < 16 and len(b_):
            pick += list(b_[np.linspace(0, len(b_) - 1, 16 - len(pick)).astype(int)])
        pick = sorted(set(pick))
    frames = sorted((out / "frames").glob("*.jpg"))
    tiles = []
    for f in pick:
        img = cv2.imread(str(frames[start + f]))
        cn, _ = cv2.findContours(masks[f].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, cn, -1, (0, 255, 0), 2)
        if np.isfinite(cen[f]).all():
            cv2.circle(img, tuple(int(v) for v in cen[f] * SCALE), 6, (0, 255, 0), -1)
            cv2.circle(img, tuple(int(v) for v in cen[f] * SCALE), 6, (0, 0, 0), 1)
        if np.isfinite(d["bar_xy"][f]).all():  # fused bar centre (wrist fallback on these frames): magenta cross
            cv2.drawMarker(img, tuple(int(v) for v in d["bar_xy"][f] * SCALE), (255, 0, 255), cv2.MARKER_CROSS, 26, 3)
        if np.isfinite(expect[f]).all():  # where the fallback implies the plate centre is: magenta ring
            cv2.circle(img, tuple(int(v) for v in expect[f] * SCALE), 10, (255, 0, 255), 2)
        txt = f"f{start + f} {lab[f]} a={ratio[f]:.2f}" + (" REP" if in_rep[f] else "")
        cv2.rectangle(img, (0, 0), (img.shape[1], 34), (0, 0, 0), -1)
        cv2.putText(img, txt, (6, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
        tiles.append(cv2.resize(img, None, fx=0.75, fy=0.75, interpolation=cv2.INTER_AREA))
    if tiles:
        while len(tiles) % 8:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[i: i + 8]) for i in range(0, len(tiles), 8)])
        cv2.imwrite(str(out / f"sheet_{args.name}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])

    # ---- plate-centre height over time
    t = (np.arange(n) + start) / 30.0
    fig, ax = plt.subplots(figsize=(14, 5.5))
    for a, b in d["reps"]:
        ax.axvspan((a + start) / 30, (b + start) / 30, color="0.9", zorder=0)
    ax.plot(t, expect[:, 1], color="#c2410c", lw=1.2, label="current fused track (bar centre + plate offset; wrists in gaps)")
    y_ok = np.where(lab == "plausible", cen[:, 1], np.nan)
    y_odd = np.where(lab == "odd", cen[:, 1], np.nan)
    ax.plot(t, y_ok, color="#1d4ed8", lw=1.6, label="SAM 2 mask centroid (plausible mask)")
    ax.plot(t, y_odd, color="#1d4ed8", lw=0, marker="x", ms=4, alpha=0.6, label="SAM 2 centroid (odd mask)")
    ax.plot(t[seen], d["plate_xy"][seen, 1], lw=0, marker="o", ms=2.5, color="#111827", label="detector plate centre")
    ax.axvline((prompt + start) / 30, color="#15803d", lw=1, ls="--", label="prompt frame")
    ax.invert_yaxis()
    ax.set_xlabel("time (s)   grey = reps")
    ax.set_ylabel("image y of plate centre (px, up = higher)")
    ax.set_title(f"{args.key} - SAM 2.1 {args.name}")
    ax.legend(loc="best", fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / f"height_{args.name}.png", dpi=110)


if __name__ == "__main__":
    main()
