// The tracking, drawn over the video frame it belongs to.

import { BY, UNKNOWN } from "./api.js";

// On footage these are brighter than in the charts, but they are the same three answers.
const LOCATED = { plate: "#5cff9a", shaft: "#2b7bff", hands: "#ff9ef2" };
const HIDDEN = new Set([1, 2, 3, 4]); // eyes and ears: clutter at this size
const SEEN = 0.3 * 255;

export const thickness = (speed, thin = 1.5, thick = 7) => thin + (thick - thin) * Math.min(1, Math.max(0, speed) / 2.5);

export class Overlay {
  constructor(canvas, tracks) {
    this.canvas = canvas;
    this.t = tracks;
    this.layers = { skeleton: true, bar: true, barbell: true, path: true };
  }

  // `size` is the video's own size in pixels, which is what the tracks are measured in.
  draw(frame, rep, size) {
    const { canvas, t } = this;
    const ratio = devicePixelRatio || 1, width = canvas.clientWidth, height = canvas.clientHeight;
    if (!width || !height || !size) return;
    if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
      canvas.width = Math.round(width * ratio);
      canvas.height = Math.round(height * ratio);
    }
    const c = canvas.getContext("2d");
    c.setTransform(ratio, 0, 0, ratio, 0, 0);
    c.clearRect(0, 0, width, height);
    if (frame < 0 || frame >= t.n) return;
    const sx = t.px_unit * width / size[0], sy = t.px_unit * height / size[1];
    const at = (array, i) => (array[i] === UNKNOWN || array[i + 1] === UNKNOWN ? null : [array[i] * sx, array[i + 1] * sy]);
    c.lineCap = c.lineJoin = "round";
    if (this.layers.path && rep) this.path(c, at, frame, rep);
    if (this.layers.skeleton && t.pose) this.skeleton(c, at, frame);
    this.bar(c, at, frame);
  }

  skeleton(c, at, frame) {
    const { pose, pose_conf: conf, bones, keypoints } = this.t;
    const k = keypoints.length, first = frame * k;
    const point = (i) => (conf[first + i] > SEEN ? at(pose, 2 * (first + i)) : null);
    c.beginPath();
    for (const [a, b] of bones) {
      const p = point(a), q = point(b);
      if (p && q) { c.moveTo(...p); c.lineTo(...q); }
    }
    c.strokeStyle = "rgb(0 0 0 / .5)";
    c.lineWidth = 3.5;
    c.stroke();
    c.strokeStyle = "rgb(255 255 255 / .92)";
    c.lineWidth = 1.5;
    c.stroke();
    c.beginPath();
    for (let i = 0; i < k; i++) {
      const p = HIDDEN.has(i) ? null : point(i);
      if (p) { c.moveTo(p[0] + 2.4, p[1]); c.arc(...p, 2.4, 0, 7); }
    }
    c.fillStyle = "#fff";
    c.fill();
  }

  // The rep's path so far, thicker where the bar was faster, and the rest of it as a hairline.
  path(c, at, frame, rep) {
    const { path, speed } = this.t;
    const now = Math.min(Math.max(frame, rep.start), rep.end);
    const line = (from, to) => {
      c.beginPath();
      for (let i = from; i <= to; i++) { const p = at(path, 2 * i); if (p) c.lineTo(...p); }
    };
    line(now, rep.end);
    c.strokeStyle = "rgb(0 0 0 / .45)"; c.lineWidth = 3; c.stroke();
    c.strokeStyle = "rgb(255 255 255 / .75)"; c.lineWidth = 1.25; c.stroke();
    for (const [colour, more] of [["rgb(10 16 14 / .75)", 3], ["#fff", 0]]) {
      c.strokeStyle = colour;
      for (let i = rep.start + 1; i <= now; i++) {
        const p = at(path, 2 * i - 2), q = at(path, 2 * i);
        if (!p || !q) continue;
        c.beginPath(); c.moveTo(...p); c.lineTo(...q);
        c.lineWidth = thickness(speed[i]) + more;
        c.stroke();
      }
    }
  }

  bar(c, at, frame) {
    const { bar, bar_by: by, ends } = this.t;
    const how = BY[by[frame]], middle = at(bar, 2 * frame);
    if (how === "lost" || !middle) return;
    const twice = (draw, width) => {
      c.strokeStyle = "rgb(0 0 0 / .6)"; c.lineWidth = width + 2.5; draw(); c.stroke();
      c.strokeStyle = LOCATED[how]; c.lineWidth = width; draw(); c.stroke();
    };
    const a = ends && at(ends, 4 * frame), b = ends && at(ends, 4 * frame + 2);
    if (this.layers.barbell && a && b) {
      if (how === "hands") c.setLineDash([6, 6]);
      twice(() => { c.beginPath(); c.moveTo(...a); c.lineTo(...b); }, 2);
      c.setLineDash([]);
    }
    if (!this.layers.bar) return;
    // Told apart by shape as well as colour: a disc, a ring, a broken ring.
    const ring = () => { c.beginPath(); c.arc(...middle, 7, 0, 7); };
    if (how === "plate") {
      ring(); c.fillStyle = "rgb(0 0 0 / .6)"; c.fill();
      c.beginPath(); c.arc(...middle, 5.5, 0, 7); c.fillStyle = LOCATED.plate; c.fill();
    } else {
      if (how === "hands") c.setLineDash([5.5, 5.5]);
      twice(ring, 2.5);
      c.setLineDash([]);
    }
  }
}
