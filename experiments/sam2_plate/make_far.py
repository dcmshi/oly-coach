"""Write out/<key>/det_far.npz: same as det.npz but with the FAR-side plate track as the
plate to follow (smaller, more often hidden behind the lifter). Usage: python make_far.py <key>"""

import sys

import numpy as np

from common import OUT

key = sys.argv[1]
d = dict(np.load(OUT / key / "det.npz"))
raw = np.load(OUT / key / "raw_dets.npy", allow_pickle=True)
near = int(np.argmin([np.nanmean(np.abs(xy - d["plate_xy"])) for xy in d["all_xy"]]))
far = 1 - near
xy, conf = d["all_xy"][far], d["all_conf"][far]
n = len(xy)
wh, score, r = np.full((n, 2), np.nan), np.zeros(n), np.full(n, np.nan)
for t in np.flatnonzero(conf > 0.5):
    j = int(np.argmin(np.hypot(raw[t][:, 0] - xy[t, 0], raw[t][:, 1] - xy[t, 1])))
    wh[t], score[t], r[t] = raw[t][j, 2:4], raw[t][j, 4], max(raw[t][j, 2:4]) / 2
d.update(plate_xy=xy, plate_conf=conf, plate_wh=wh, plate_score=score, plate_r=r)
np.savez(OUT / key / "det_far.npz", **d)
print(key, "far plate seen", round(float((conf > 0.5).mean()), 3), "median r", np.nanmedian(r))
