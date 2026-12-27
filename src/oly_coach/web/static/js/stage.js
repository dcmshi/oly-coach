// The panel beside the film. It shows one of:
//   body    the 3D body model's joints, where the run has them
//   path    the bar's path from the side, to scale (path.js)
//   flat    the 2D tracking stood upright: real in height and width, with no depth at all. In place of a body model
//   cloud   points from a run's viewer recording
// The figures are drawn by a small renderer on a 2D canvas: some twenty limbs need no more, and it works without a GPU.

import { BY, UNKNOWN } from "./api.js";
import { button, h, themeColours } from "./dom.js";
import { openAnalyse } from "./newclip.js";
import { thickness } from "./overlay.js";
import { PathView, hasPath } from "./path.js";

const SIZE = { shoulder: 0.05, elbow: 0.038, wrist: 0.028, hip: 0.075, knee: 0.054, ankle: 0.036, toe: 0.026 }; // limb radii, metres
const LIMBS = [["shoulder", "elbow"], ["elbow", "wrist"], ["hip", "knee"], ["knee", "ankle"], ["ankle", "toe"]];
const VIEW = Math.tan((26 / 2) * Math.PI / 180);
const PLATE = 0.225, SLEEVE = 0.66, HALF_BAR = 1.1;

const add = (a, b, k = 1) => [a[0] + k * b[0], a[1] + k * b[1], a[2] + k * b[2]];
const mid = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = (a) => { const l = Math.hypot(...a) || 1; return a.map((v) => v / l); };
const ok = (p) => p && p.every(Number.isFinite);

let picked = null, large = false; // the tab last pressed, and whether the charts made way: kept while going through the clips of a session

export class Stage {
  constructor(tracks, clip, player, reps) {
    Object.assign(this, { t: tracks, clip, reps, frame: 0, zoom: 1 });
    this.path = new PathView(clip, player, reps);
    this.modes = [tracks.body && ["body", "Body model"], clip.reps.length && ["path", "Bar path"], !tracks.body && (tracks.pose || tracks.bar) && ["flat", "Flat sketch"],
      clip.cloud && ["cloud", "Point cloud"]].filter(Boolean);
    if (tracks.body) {
      this.row = new Int32Array(tracks.n).fill(-1);
      tracks.body_frames.forEach((f, i) => { if (f < tracks.n) this.row[f] = i; });
      this.joint = Object.fromEntries(tracks.body.names.map((n, i) => [n, i]));
    }
    // Room for the highest the bar goes in a rep, or for the lifter standing under it.
    const rise = Math.max(0, ...clip.reps.map((r) => r.metrics.peak_height_m ?? 0));
    const overhead = clip.lift === "snatch" || clip.reps.some((r) => r.events.jerk_dip_start !== undefined);
    this.tall = overhead ? 2.3 : Math.max(1.95, Math.min(2.3, rise + 0.7));
    this.build();
    player.on("hover", (f) => { if (this.mode === "path") this.path.mark(f); });
    const has = (mode) => this.modes.some(([k]) => k === mode);
    this.setMode(has(picked) ? picked : has("body") ? "body" : has("path") && (hasPath(clip) || !has("flat")) ? "path" : this.modes.at(-1)?.[0] ?? "flat");
  }

  build() {
    this.canvas = h("canvas", { role: "img" });
    this.tabs = h("div", { class: "tabs", role: "group", "aria-label": "What to show" },
      this.modes.map(([k, name]) => button(name, { text: name, title: null, "data-mode": k, onclick: () => { picked = k; this.setMode(k); } })));
    this.views = h("div", { class: "views" });
    this.about = h("p", { class: "about" });
    this.grow = button("Larger", { icon: "larger", title: "Larger, without the charts (B)", class: "button icon larger", "aria-pressed": String(large), onclick: () => this.enlarge() });
    this.empty = h("div", { class: "empty", hidden: true });
    this.node = h("section", { class: "stage", "aria-label": "Bar path and 3D view" }, this.canvas, this.path.node, h("div", { class: "over" }, this.tabs, this.views, this.path.side, this.grow), this.empty, this.about);
    this.watch = new ResizeObserver(() => this.draw());
    this.watch.observe(this.node);
    this.onTheme = () => { this.colours = themeColours(); this.draw(); };
    addEventListener("themechange", this.onTheme);
    this.colours = themeColours();
    this.canvas.addEventListener("pointerdown", (e) => {
      this.canvas.setPointerCapture(e.pointerId);
      let [x, y] = [e.clientX, e.clientY];
      const move = (m) => {
        this.az -= (m.clientX - x) * 0.008;
        this.el = Math.max(-0.05, Math.min(1.5, this.el + (m.clientY - y) * 0.006));
        [x, y] = [m.clientX, m.clientY];
        this.mark(null);
        this.draw();
      };
      const end = () => { this.canvas.removeEventListener("pointermove", move); };
      this.canvas.addEventListener("pointermove", move);
      this.canvas.addEventListener("pointerup", end, { once: true });
      this.canvas.addEventListener("pointercancel", end, { once: true });
    });
    this.canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      this.zoom = Math.max(0.5, Math.min(4, this.zoom * Math.exp(-e.deltaY * 0.0012)));
      this.draw();
    }, { passive: false });
    this.canvas.addEventListener("dblclick", () => { this.zoom = 1; this.look(this.presets()[0][0]); });
  }

  enlarge(on = !large) { // null: as it was left
    large = on ?? large;
    this.grow.setAttribute("aria-pressed", String(large));
    this.node.parentElement?.classList.toggle("tall", large);
  }

  // Angles are the camera's: az 0 looks from where the clip was filmed.
  presets() {
    if (this.mode === "path") return [];
    if (this.mode === "cloud") return [["Turned", -0.45, 0.16], ["As filmed", 0, 0.03], ["Above", 0, 1.2]];
    if (this.mode === "flat") return [["Turned", -0.55, 0.16], ["As filmed", 0, 0.03]];
    const front = this.facing(this.reps.of(this.frame));
    const side = Math.cos(front + Math.PI / 2) >= 0 ? front + Math.PI / 2 : front - Math.PI / 2; // the side nearer the camera
    return [["Side", side, 0.08], ["Front", front, 0.08], ["As filmed", 0, 0.08], ["Above", front, 1.45]];
  }
  // Where the lifter faces, as an angle: square to the bar, which is what "side-on" means for a lift.
  facing(rep) {
    const { t } = this, [fx, , fz] = t.body.forward;
    let x = 0, z = 0;
    for (let f = rep?.start ?? 0; f <= (rep?.end ?? t.n - 1); f++) {
      if (this.row[f] < 0) continue;
      const [ax, , az] = add(this.bodyJoint(this.row[f], "r_wrist"), this.bodyJoint(this.row[f], "l_wrist"), -1), long = Math.hypot(ax, az);
      if (long > 0.15) { x += az / long; z -= ax / long; }
    }
    if (Math.hypot(x, z) < 1) [x, z] = [fx, fz];
    return x * fx + z * fz < 0 ? Math.atan2(-x, -z) : Math.atan2(x, z);
  }
  look(name) {
    [, this.az, this.el] = this.presets().find(([n]) => n === name) ?? [name, 0, 0];
    this.mark(name);
    this.draw();
  }
  mark(name) { this.view = name; for (const b of this.views.children) b.setAttribute("aria-pressed", String(b.textContent === name)); }

  async setMode(mode) {
    this.mode = mode;
    for (const b of this.tabs.children) b.setAttribute("aria-pressed", String(b.dataset.mode === mode));
    this.tabs.hidden = this.modes.length < 2;
    this.node.classList.remove("beside");
    const path = mode === "path", { quality, why, old } = this.clip.forward;
    this.canvas.hidden = path;
    this.path.node.hidden = this.path.side.hidden = !path;
    this.emptyFor = null;
    this.views.replaceChildren(...this.presets().map(([name]) => button(`View: ${name}`, { text: name, title: null, onclick: () => this.look(name) })));
    this.about.replaceChildren(...{
      body: [h("b", null, "3D body model."), " Estimated from the one camera, inside lifts only. The bar is drawn through the wrists; it was not measured in 3D."],
      path: path && hasPath(this.clip) ? this.path.caption() : [],
      flat: [h("b", null, "Flat sketch, not a 3D reconstruction."), " The 2D tracking stood upright, with the bar as the camera saw it",
        quality === "left_out" && !old ? `. How far forward or back it went cannot be told in this clip: ${why}.` : ".",
        " For a real 3D figure, analyse the clip with ", h("code", null, "--body3d"), "."],
      cloud: [h("b", null, "Point cloud."), " Depth guessed from single frames. It shows the scene; do not measure from it."],
    }[mode]);
    this.about.hidden = !this.about.childNodes.length;
    this.canvas.setAttribute("aria-label", this.about.textContent);
    this.look(this.presets()[0]?.[0]);
    if (mode !== "cloud" || this.points || this.loading) return;
    this.loading = "Reading the point cloud. The first time takes a few seconds.";
    this.draw();
    try { this.points = await this.clip.loadCloud(); } catch (e) { this.trouble = `The point cloud could not be read: ${e.message}`; }
    this.loading = null;
    this.draw();
  }

  show(frame) { this.frame = frame; this.draw(); }

  // --------------------------------------------------------------------- drawing

  draw() {
    const { canvas } = this, ratio = devicePixelRatio || 1, rep = this.reps.of(this.frame);
    const width = this.node.clientWidth, height = this.node.clientHeight;
    if (!width || !height || this.az === undefined) return;
    if (this.mode === "path") { this.drawPath(width, height, rep); return; }
    if (rep !== this.lookedAt && this.view && this.mode === "body") [, this.az, this.el] = this.presets().find(([n]) => n === this.view); // each rep may face elsewhere
    this.lookedAt = rep;
    if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
      canvas.width = Math.round(width * ratio);
      canvas.height = Math.round(height * ratio);
    }
    const c = canvas.getContext("2d");
    c.setTransform(ratio, 0, 0, ratio, 0, 0);
    c.clearRect(0, 0, width, height);
    c.lineCap = c.lineJoin = "round";
    const top = 40, foot = 46; // room for the buttons and the caption
    const usable = Math.max(120, height - top - foot);
    if (this.mode === "flat") this.sheet(rep);
    const tall = this.mode === "flat" ? this.sheetTall : this.tall;
    const target = [0, tall / 2 - 0.03, 0];
    const away = (tall / 2 + 0.06) / VIEW * Math.max(1, usable / width) / this.zoom;
    const from = add(target, [Math.sin(this.az) * Math.cos(this.el), Math.sin(this.el), Math.cos(this.az) * Math.cos(this.el)], away);
    const ahead = unit(add(target, from, -1)), right = unit(cross(ahead, [0, 1, 0])), up = cross(right, ahead);
    const focal = usable / 2 / VIEW;
    this.p = (q) => {
      const v = add(q, from, -1), z = dot(v, ahead);
      return z < 0.1 ? null : [width / 2 + dot(v, right) / z * focal, top + usable / 2 - dot(v, up) / z * focal, z, focal / z];
    };
    this.camera = { from, ahead, right, up, focal, cx: width / 2, cy: top + usable / 2 };
    if (this.mode !== "cloud") this.floor(c);
    const drawn = this.mode === "body" ? this.body(c) : this.mode === "cloud" ? this.cloud(c, ratio) : this.flat(c, rep);
    const why = drawn ? "" : `${this.mode}${rep?.index}${this.loading ?? this.trouble}`;
    if (this.emptyFor !== why) {
      this.emptyFor = why;
      this.empty.hidden = drawn;
      if (!drawn) this.empty.replaceChildren(...(this.mode === "body"
        ? [h("p", null, "The body model was run inside lifts only."), rep && button(`Go to rep ${rep.index}`, { text: `Go to rep ${rep.index}`, class: "button main", onclick: () => this.reps.go(rep) })]
        : [h("p", null, this.mode === "cloud" ? this.loading ?? this.trouble : "The lifter was not tracked in this frame.")]).filter(Boolean));
    }
  }

  drawPath(width, height, rep) {
    const usable = hasPath(this.clip), plan = this.path.plan(width, height, rep, this.frame);
    this.node.classList.toggle("beside", usable && plan.beside);
    this.node.classList.toggle("low", height < 270);
    const foot = this.about.offsetHeight, head = this.tabs.offsetWidth > 190 ? 32 : 0; // more tabs than fit over the caption
    const key = [width, height, foot, head, plan.key].join();
    if (usable && this.pathFor !== key) { this.pathFor = key; this.pathDrawn = this.path.draw(width, height, foot, head, rep, plan); }
    if (usable) this.path.show(this.frame);
    const drawn = usable && this.pathDrawn, why = drawn ? "" : `path${rep?.index}`;
    if (this.emptyFor === why) return;
    this.emptyFor = why;
    this.empty.hidden = drawn;
    if (!drawn) this.empty.replaceChildren(...this.noPath(usable));
  }
  noPath(others) {
    const { clip } = this, { quality, why, old } = clip.forward;
    if (others) return [h("p", null, "This rep's path was not followed.")];
    if (quality === "left_out" && !old) {
      return [h("h3", null, "No bar path for this clip"), h("p", null, `How far forward or back the bar went cannot be told, because ${why}. Its height and speed can: see the charts.`),
        h("p", { class: "quiet" }, "Film from directly side-on, at hip height, with both plates in view.")];
    }
    return [h("h3", null, "No bar path yet"), h("p", null, "This clip was analysed before bar paths were kept. Analysing it again adds one, if the camera's angle allows it."),
      clip.video && button("Analyse again", { text: "Analyse again", class: "button main", title: null, onclick: () => openAnalyse({ again: clip }) })].filter(Boolean);
  }

  line(c, a, b) {
    const p = this.p(a), q = this.p(b);
    if (p && q) { c.moveTo(p[0], p[1]); c.lineTo(q[0], q[1]); }
  }
  floor(c) {
    const far = 1.5;
    c.strokeStyle = this.colours.stageLine;
    c.lineWidth = 1;
    c.beginPath();
    for (let i = -far; i <= far; i += 0.5) { this.line(c, [i, 0, -far], [i, 0, far]); this.line(c, [-far, 0, i], [far, 0, i]); }
    c.stroke();
  }

  tone(depth) { // the nearer, the darker the ink
    const { near, far, colours } = this;
    const k = Math.max(0, Math.min(1, (depth - near) / (far - near || 1)));
    const [a, b] = [colours.ink, colours.stage].map((hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16)));
    return `rgb(${a.map((v, i) => Math.round(v + (b[i] - v) * 0.6 * k)).join(" ")})`;
  }

  // A tapered limb with an edge in the background's colour, so that crossing limbs stay apart.
  limb(c, a, ra, b, rb, fill) {
    const p = this.p(a), q = this.p(b);
    if (!p || !q) return;
    const r1 = Math.max(1, ra * p[3]), r2 = Math.max(1, rb * q[3]);
    const angle = Math.atan2(q[1] - p[1], q[0] - p[0]), long = Math.hypot(q[0] - p[0], q[1] - p[1]);
    const lean = Math.acos(Math.max(-1, Math.min(1, long ? (r1 - r2) / long : 0)));
    c.beginPath();
    c.arc(p[0], p[1], r1, angle + lean, angle - lean + 2 * Math.PI);
    c.arc(q[0], q[1], r2, angle - lean, angle + lean);
    c.closePath();
    c.strokeStyle = this.colours.stage; c.lineWidth = 3; c.stroke();
    c.fillStyle = fill; c.fill();
  }

  trunk(c, corners, fill) {
    const seen = corners.map((q) => this.p(q));
    if (!seen.every(Boolean)) return;
    const wide = 0.125 * seen[0][3];
    for (const [colour, more] of [[this.colours.stage, 3], [fill, 0]]) {
      c.beginPath();
      for (const q of seen) c.lineTo(q[0], q[1]);
      c.closePath();
      c.strokeStyle = c.fillStyle = colour; c.lineWidth = wide + more;
      c.stroke(); c.fill();
    }
  }

  disc(c, centre, axis, radius, fill, stroke, width) {
    const u = unit(cross(axis, Math.abs(axis[1]) > 0.9 ? [1, 0, 0] : [0, 1, 0])), v = cross(axis, u);
    c.beginPath();
    for (let i = 0; i <= 40; i++) {
      const q = this.p(add(add(centre, u, radius * Math.cos(i * Math.PI / 20)), v, radius * Math.sin(i * Math.PI / 20)));
      if (q) c.lineTo(q[0], q[1]);
    }
    if (fill) { c.fillStyle = fill; c.fill(); }
    if (stroke) { c.strokeStyle = stroke; c.lineWidth = width; c.stroke(); }
  }

  ribbon(c, points, speeds, upto) { // the bar's path: thicker where it was faster, a hairline where it has yet to go
    const seen = points.map((q) => (ok(q) ? this.p(q) : null));
    const run = (from, to, colour, wide) => {
      for (let i = from; i <= to; i++) {
        const a = seen[i - 1], b = seen[i];
        if (!a || !b) continue;
        c.beginPath(); c.moveTo(a[0], a[1]); c.lineTo(b[0], b[1]);
        c.strokeStyle = colour; c.lineWidth = wide(i); c.stroke();
      }
    };
    run(upto + 1, points.length - 1, this.colours.lineStrong, () => 1.25);
    run(1, upto, this.colours.stage, (i) => thickness(speeds[i], 1.5, 6) + 3);
    run(1, upto, this.colours.accent, (i) => thickness(speeds[i], 1.5, 6));
  }

  // A figure from named joints: limbs, trunk, head and feet, far ones first, over their shadow.
  figure(c, at) {
    const items = [];
    const limb = (a, b, ra, rb) => { if (ok(a) && ok(b)) items.push([mid(a, b), (fill) => this.limb(c, a, ra, b, rb, fill), a, b]); };
    for (const side of ["l_", "r_"]) {
      for (const [a, b] of LIMBS) limb(at[side + a], at[side + b], SIZE[a], SIZE[b]);
    }
    const [ls, rs, lh, rh] = [at.l_shoulder, at.r_shoulder, at.l_hip, at.r_hip];
    if ([ls, rs, lh, rh].every(ok)) {
      items.push([mid(mid(ls, rs), mid(lh, rh)), (fill) => this.trunk(c, [ls, rs, rh, lh], fill), mid(ls, rs), mid(lh, rh)]);
      if (ok(at.head)) limb(mid(ls, rs), at.head, 0.045, 0.045);
    }
    if (ok(at.head)) limb(at.head, add(at.head, [0, 0.03, 0]), 0.092, 0.085);
    if (!items.length) return false;
    c.globalAlpha = 0.4; // a shadow on the floor says where the feet are
    for (const [, , a, b] of items) {
      const p = this.p([a[0], 0, a[2]]), q = this.p([b[0], 0, b[2]]);
      if (p && q) { c.beginPath(); c.moveTo(p[0], p[1]); c.lineTo(q[0], q[1]); c.strokeStyle = this.colours.stageLine; c.lineWidth = 0.09 * p[3]; c.stroke(); }
    }
    c.globalAlpha = 1;
    const depths = items.map(([m]) => this.p(m)?.[2] ?? 0);
    [this.near, this.far] = [Math.min(...depths), Math.max(...depths, Math.min(...depths) + 0.35)];
    items.map((item, i) => [depths[i], item]).sort((a, b) => b[0] - a[0]).forEach(([d, item]) => item[1](this.tone(d)));
    return true;
  }

  barbell(c, middle, axis, half, front) {
    const { colours } = this, ends = [add(middle, axis, -half), add(middle, axis, half)].map((e) => this.p(e));
    const plates = [-1, 1].map((k) => add(middle, axis, k * SLEEVE)).filter((q) => (this.p(q)?.[2] < this.p(middle)?.[2]) === front);
    if (!front && ends.every(Boolean)) {
      for (const [colour, wide] of [[colours.stage, 6], [colours.ink2, 3]]) {
        c.beginPath(); c.moveTo(ends[0][0], ends[0][1]); c.lineTo(ends[1][0], ends[1][1]);
        c.strokeStyle = colour; c.lineWidth = wide; c.stroke();
      }
    }
    for (const q of plates) {
      c.globalAlpha = 0.42;
      this.disc(c, q, axis, PLATE, colours.lineStrong);
      c.globalAlpha = 1;
      this.disc(c, q, axis, PLATE, null, colours.ink2, 1.75);
      this.disc(c, q, axis, 0.04, colours.ink2);
    }
  }

  // ------------------------------------------------------------- what is standing there

  bodyJoint(row, name) {
    const i = 3 * (row * this.t.body.names.length + this.joint[name]), j = this.t.body_joints;
    return [j[i], j[i + 1], j[i + 2]];
  }
  body(c) {
    const row = this.row[this.frame];
    if (row < 0) return false;
    const at = Object.fromEntries(this.t.body.names.map((n) => [n, this.bodyJoint(row, n)]));
    const grip = ok(at.l_wrist) && ok(at.r_wrist) && Math.hypot(...add(at.l_wrist, at.r_wrist, -1)) > 0.15;
    const middle = grip && mid(at.l_wrist, at.r_wrist), axis = grip && unit(add(at.r_wrist, at.l_wrist, -1));
    if (grip) this.barbell(c, middle, axis, HALF_BAR, false);
    const drawn = this.figure(c, at);
    if (grip) this.barbell(c, middle, axis, HALF_BAR, true);
    return drawn;
  }

  // Pixels to metres on an upright sheet: the feet of the current rep are at the origin.
  sheet(rep) {
    if (this.sheetFor === rep) return this.sheetAt;
    const { t } = this, k = t.keypoints.length, xs = [], ys = [];
    const [from, to] = rep ? [rep.start, rep.end] : [0, t.n - 1];
    const feet = ["l_ankle", "r_ankle", "l_heel", "r_heel", "l_big_toe", "r_big_toe"].map((n) => t.keypoints.indexOf(n));
    for (let f = from; f <= to; f += 3) {
      if (t.pose) for (const i of feet) if (t.pose_conf[f * k + i] > 76) { xs.push(t.pose[2 * (f * k + i)]); ys.push(t.pose[2 * (f * k + i) + 1]); }
    }
    const mpp = t.m_per_px * t.px_unit;
    if (!xs.length) for (let f = from; f <= to; f += 3) if (t.path[2 * f] !== UNKNOWN) { xs.push(t.path[2 * f]); ys.push(t.path[2 * f + 1] + 0.225 / mpp); }
    xs.sort((a, b) => a - b); ys.sort((a, b) => a - b);
    const x0 = xs[xs.length >> 1] ?? 0, y0 = ys[Math.floor(ys.length * 0.95)] ?? 0;
    this.sheetFor = rep;
    // As tall as what is drawn on it, whatever the scale makes of the lifter: a doubtful scale should not push the figure out of view.
    let top = Infinity;
    const head = t.keypoints.indexOf("head");
    for (let f = from; f <= to; f += 3) {
      if (t.pose && t.pose_conf[f * k + head] > 76) top = Math.min(top, t.pose[2 * (f * k + head) + 1]);
      if (rep && t.path[2 * f + 1] !== UNKNOWN) top = Math.min(top, t.path[2 * f + 1]);
    }
    this.sheetTall = Number.isFinite(top) ? Math.max(0.6, (y0 - top) * mpp * 1.08 + 0.05) : 2.3;
    this.sheetAt = (array, i, z = 0) => (array[i] === UNKNOWN || array[i + 1] === UNKNOWN ? null : [(array[i] - x0) * mpp, (y0 - array[i + 1]) * mpp, z]);
    return this.sheetAt;
  }
  pane(c) { // the sheet the sketch is on, so that nobody takes it for depth
    const high = this.sheetTall, half = high * 0.45;
    const corners = [[-half, 0, 0], [half, 0, 0], [half, high, 0], [-half, high, 0]].map((q) => this.p(q));
    if (!corners.every(Boolean)) return;
    c.beginPath();
    for (const q of corners) c.lineTo(q[0], q[1]);
    c.closePath();
    c.globalAlpha = 0.5; c.fillStyle = this.colours.raised; c.fill(); c.globalAlpha = 1;
    c.strokeStyle = this.colours.lineStrong; c.lineWidth = 1; c.stroke();
  }
  flat(c, rep) {
    const { t, frame } = this, k = t.keypoints.length, at = this.sheet(rep), how = BY[t.bar_by[frame]];
    this.pane(c);
    const seen = (i) => (t.pose && t.pose_conf[frame * k + i] > 76 ? at(t.pose, 2 * (frame * k + i)) : null);
    let drawn = false;
    c.beginPath();
    for (const [i, j] of t.bones) { const p = seen(i), q = seen(j); if (p && q) { this.line(c, p, q); drawn = true; } }
    c.strokeStyle = this.colours.ink; c.lineWidth = 2.5; c.stroke();
    for (let i = 5; i < k; i++) { const q = seen(i), p = q && this.p(q); if (p) { c.beginPath(); c.arc(p[0], p[1], 3.5, 0, 7); c.fillStyle = this.colours.ink; c.fill(); } }
    const colour = { plate: this.colours.byPlate, shaft: this.colours.byShaft, hands: this.colours.byHands }[how];
    const middle = at(t.bar, 2 * frame);
    if (rep && frame >= rep.start) {
      const points = [];
      for (let f = rep.start; f <= rep.end; f++) points.push(at(t.path, 2 * f));
      this.ribbon(c, points, t.speed.subarray(rep.start, rep.end + 1), Math.min(frame, rep.end) - rep.start);
    }
    if (middle && colour) {
      const a = t.ends && at(t.ends, 4 * frame), b = t.ends && at(t.ends, 4 * frame + 2), p = this.p(middle);
      if (a && b) for (const [tint, wide] of [[this.colours.stage, 6], [colour, 3]]) { c.beginPath(); this.line(c, a, b); c.strokeStyle = tint; c.lineWidth = wide; c.stroke(); }
      c.beginPath(); c.arc(p[0], p[1], 6, 0, 7); c.strokeStyle = this.colours.stage; c.lineWidth = 3; c.stroke(); c.fillStyle = colour; c.fill();
    }
    return drawn || Boolean(middle && colour);
  }

  // Points painted straight into the picture, nearest wins. The recording holds
  // every second frame or so, so the last one before the cursor is shown.
  cloud(c, ratio) {
    const { points } = this;
    if (!points) return false;
    const w = this.canvas.width, h = this.canvas.height;
    if (this.image?.width !== w || this.image?.height !== h) {
      this.image = c.createImageData(w, h);
      this.pixels = new Uint32Array(this.image.data.buffer);
      this.depth = new Float32Array(w * h);
    }
    this.pixels.fill(0);
    this.depth.fill(Infinity);
    const { from, ahead, right, up, focal, cx, cy } = this.camera;
    const paint = (xyz, rgb, first, last, size) => {
      const { pixels, depth } = this, f = focal * ratio, x0 = cx * ratio, y0 = cy * ratio;
      for (let i = first; i < last; i++) {
        const x = xyz[3 * i] / 1000 - from[0], y = xyz[3 * i + 1] / 1000 - from[1], z = xyz[3 * i + 2] / 1000 - from[2];
        const d = x * ahead[0] + y * ahead[1] + z * ahead[2];
        if (d < 0.4) continue;
        const u = x0 + (x * right[0] + y * right[1] + z * right[2]) / d * f, v = y0 - (x * up[0] + y * up[1] + z * up[2]) / d * f;
        const half = Math.max(1, size * f / d) / 2;
        const left = Math.max(0, Math.round(u - half)), end = Math.min(w, Math.round(u + half)), foot = Math.min(h, Math.round(v + half));
        for (let row = Math.max(0, Math.round(v - half)); row < foot; row++) {
          for (let at = row * w + left, stop = row * w + end; at < stop; at++) if (d < depth[at]) { depth[at] = d; pixels[at] = rgb[i]; }
        }
      }
    };
    paint(points.room, points.room_rgb, 0, points.room_rgb.length, 0.022);
    let k = 0;
    for (let low = 0, high = points.frames.length - 1; low <= high;) { const m = (low + high) >> 1; if (points.frames[m] <= this.frame) { k = m; low = m + 1; } else high = m - 1; }
    paint(points.lifter, points.lifter_rgb, points.first[k], points.first[k + 1], 0.02);
    c.putImageData(this.image, 0, 0);
    if (document.documentElement.dataset.theme === "dark") { // dark clothes and plates need something lighter behind them
      c.globalCompositeOperation = "destination-over";
      c.fillStyle = this.colours.lineStrong;
      c.fillRect(0, 0, this.canvas.clientWidth, this.canvas.clientHeight);
      c.globalCompositeOperation = "source-over";
    }
    return true;
  }

  leave() { this.watch.disconnect(); removeEventListener("themechange", this.onTheme); }
}
