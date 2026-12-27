// The bar's path seen from the side, to scale: how far forward or back it went, against its height. In a clean
// and jerk each of the two lifts has the vertical line through its own start. They stand beside each other where
// there is the height for it, and otherwise take turns.

import { button, h, hideTip, s, showTip, ticks } from "./dom.js";
import { clock, cms, event, margins } from "./labels.js";

// What the bar was doing on the way to an event, which is how that stretch of the path is drawn.
const TO = {
  peak_velocity: "drive", jerk_peak_velocity: "drive", ascent_end: "drive", peak_height: "float", jerk_peak_height: "float",
  catch: "down", jerk_catch: "down", jerk_dip_bottom: "down", bottom: "down", recovery_end: "stand", jerk_end: "stand",
};
const DOING = [["drive", "Driven up"], ["float", "Still rising"], ["down", "Coming down"], ["stand", "Standing up with it"]];
const RECEIVED = ["catch", "jerk_catch", "bottom"]; // where the bar was caught, or turned in a squat
const PRESSED = ["jerk_end"]; // a push press is not caught: it goes to the top and ends there
const SIDE = 96, LINE = 15; // room beside each path for names, and how far apart they are kept
const AXIS = 34, BESIDE = 158; // room for the heights, and for the caption where it stands beside the drawing
const BOTH = [560, 480]; // how wide and high the panel must be for a clean and its jerk to share it

export const hasPath = (clip) => clip.forward.quality !== "left_out" && clip.reps.some((r) => r.path?.forward_m?.length > 1);
const way = (metres) => (Math.round(100 * metres) ? `${cms(metres)} cm ${metres > 0 ? "forward" : "back"}` : "on the line");

// A rep's path as points that know their frame. Within a phase they are evenly spaced in time.
export class Track {
  constructor(rep) {
    const { phases, points_per_phase: n, forward_m: x, height_m: y } = rep.path;
    Object.assign(this, { rep, phases, n, x, y, at: phases.map((name) => rep.events[name]) });
    const cut = phases.indexOf("jerk_dip_start");
    this.parts = (cut > 1 ? [[0, cut - 1], [cut, phases.length - 1]] : [[0, phases.length - 1]]).map(([a, b]) => ({ name: phases[a], a, b, from: a * n, to: b * n }));
  }
  frameOf(i) {
    const k = Math.min(this.at.length - 2, Math.floor(i / this.n));
    return Math.round(this.at[k] + (i / this.n - k) * (this.at[k + 1] - this.at[k]));
  }
  indexAt(frame) {
    const { at, n } = this;
    if (frame < at[0] || frame > at.at(-1)) return null;
    const k = Math.min(at.length - 2, Math.max(0, at.findLastIndex((f) => f <= frame)));
    return n * (k + (at[k + 1] > at[k] ? (frame - at[k]) / (at[k + 1] - at[k]) : 0));
  }
  point(i) {
    const k = Math.min(this.x.length - 2, Math.floor(i)), part = i - k;
    return [this.x[k] + part * (this.x[k + 1] - this.x[k]), this.y[k] + part * (this.y[k + 1] - this.y[k])];
  }
  partOf(i) { return this.parts.find((p) => i >= p.from && i <= p.to); } // none between a clean and its jerk

  // The furthest forward and back up to the catch, from the start of this part. The report's own numbers where it has them.
  extremes(part) {
    const m = this.rep.metrics, x0 = this.x[part.from];
    if (part.a === 0 && m.path_max_forward_m !== undefined) return [[m.path_max_forward_m, m.path_max_forward_height_m], [-m.path_max_backward_m, m.path_max_backward_height_m]];
    const stop = this.phases.findIndex((p, k) => k > part.a && p.endsWith("catch"));
    let fore = part.from, back = part.from;
    for (let i = part.from; i <= (stop < 0 ? part.to : stop * this.n); i++) { if (this.x[i] > this.x[fore]) fore = i; if (this.x[i] < this.x[back]) back = i; }
    return [fore, back].map((i) => [this.x[i] - x0, this.y[i]]);
  }
}

export class PathView {
  constructor(clip, player, reps) {
    Object.assign(this, { clip, player, reps });
    this.received = clip.lift === "push_press" ? PRESSED : RECEIVED;
    this.tracks = new Map(clip.reps.filter((r) => r.path?.forward_m?.length > 1).map((r) => [r, new Track(r)]));
    this.svg = s("svg", { role: "img" });
    this.now = h("output", { class: "num" });
    this.turns = [0, 1].map((k) => button(["Clean", "Jerk"][k], { text: ["Clean", "Jerk"][k], title: null, onclick: () => player.seek(this.track.at[this.track.parts[k].a]) }));
    this.choice = h("span", { class: "turns", role: "group", "aria-label": "Which lift" }, this.turns);
    this.choice.hidden = true;
    this.side = h("div", { class: "path-now" }, this.choice, this.now);
    this.node = h("div", { class: "path-view" }, this.svg);
    this.drag();
  }

  caption() {
    const near = margins(this.clip.forward);
    const used = new Set([...this.tracks.values()].flatMap((t) => t.phases.filter((_, k) => k && t.at[k] > t.at[k - 1]).map((p) => TO[p])));
    return [h("span", { class: "path-key" }, DOING.filter(([k]) => used.has(k)).map(([k, name]) => h("span", null, s("svg", { viewBox: "0 0 22 8", "aria-hidden": "true" }, s("path", { class: k, d: "M2 4h18" })), name))),
      h("span", null, near ? `Good to about ${near} (shaded).` : "", this.tracks.size > 1 ? " Other reps in grey." : "")];
  }

  // ------------------------------------------------------------------------ drawing

  // Which parts of a rep to draw in a panel this size with the cursor at `frame`. A path is tall and narrow, so
  // where one stands alone the caption goes beside it, if there is room, and it gets the full height.
  plan(width, high, rep, frame) {
    const track = this.tracks.get(rep);
    if (!track) return { parts: [], beside: false, key: "" };
    const last = Math.max(0, track.parts.findLastIndex((p) => frame >= track.at[p.a]));
    const parts = width >= BOTH[0] && high >= BOTH[1] ? track.parts : [track.parts[last]];
    return { parts, beside: width >= 470 && parts.length === 1, key: [rep.index, parts.length, last * (parts.length === 1)].join() };
  }

  draw(width, high, foot, head, rep, { parts, beside }) { // `foot` and `head`: how much of the height the caption and the tabs take
    const track = this.tracks.get(rep);
    this.track = track;
    this.choice.hidden = !track || track.parts.length === parts.length;
    this.turns.forEach((b, k) => b.setAttribute("aria-pressed", String(track?.parts[k] === parts[0])));
    this.columns = [];
    this.svg.replaceChildren();
    if (!track) return false;
    this.svg.setAttribute("viewBox", `0 0 ${width} ${high}`);
    const top = beside ? head + 16 : parts.length > 1 ? 66 : 50, base = high - (beside ? 6 : foot) - 26, left = AXIS + (beside ? BESIDE : 0);
    const columns = parts.map((part) => ({ part, others: this.behind(track, part), low: 0, far: 0 }));
    let [floor, roof] = [Infinity, -Infinity];
    for (const c of columns) {
      const x0 = track.x[c.part.from];
      for (const { t, from, to, dx, dy } of [{ t: track, from: c.part.from, to: c.part.to, dx: x0, dy: 0 }, ...c.others]) {
        for (let i = from; i <= to; i++) {
          const x = t.x[i] - dx, y = t.y[i] - dy, wide = t === track ? this.margin(y - track.y[c.part.from]) : 0;
          c.low = Math.min(c.low, x - wide); c.far = Math.max(c.far, x + wide);
          floor = Math.min(floor, y); roof = Math.max(roof, y);
        }
      }
      c.low = Math.min(-0.1, c.low); c.far = Math.max(0.1, c.far);
    }
    const each = (width - left - 10) / columns.length;
    const scale = Math.max(40, Math.min((base - top) / (roof - floor), ...columns.map((c) => (each - 2 * SIDE) / (c.far - c.low)), 700)); // pixels per metre, the same both ways
    const middle = (top + base) / 2 + scale * (roof + floor) / 2, y = (v) => middle - scale * v;
    const sign = this.clip.facing < 0 ? -1 : 1; // forward is the way the lifter faces on the film beside it
    const reach = [y(roof), y(floor)];
    const step = [0.1, 0.2, 0.5].find((v) => v * scale >= 26) ?? 0.5;
    columns.forEach((c, k) => {
      const span = scale * (c.far - c.low), from = left + each * k + (each - span) / 2;
      const x = (v) => (sign > 0 ? from + scale * (v - c.low) : from + scale * (c.far - v));
      this.columns.push({ ...c, x, y, x0: track.x[c.part.from] });
      this.column(this.columns[k], { from, span, reach, step, floor, roof, sign, titled: columns.length > 1 });
    });
    const scaleAt = left + (each - scale * (columns[0].far - columns[0].low)) / 2 - SIDE - 12;
    for (const v of ticks(floor, roof, (roof - floor) / step)) this.svg.append(s("text", { class: "axis", x: scaleAt, y: y(v) + 4, "text-anchor": "end" }, String(Math.round(100 * v)).replace("-", "−")));
    this.svg.append(s("text", { class: "axis", x: scaleAt, y: reach[1] + 20, "text-anchor": "end" }, "cm"));
    this.ghost = s("circle", { class: "ghost", r: 4, visibility: "hidden" });
    this.head = s("circle", { class: "head", r: 5.5, visibility: "hidden" });
    this.svg.append(this.ghost, this.head);
    this.svg.setAttribute("aria-label", this.words(track));
    return true;
  }

  // The same stretch of the other reps, moved to start where this rep's does.
  behind(track, part) {
    return [...this.tracks.values()].filter((t) => t !== track).flatMap((t) => {
      const p = t.parts.find((q) => q.name === part.name);
      return p ? [{ t, from: p.from, to: p.to, dx: t.x[p.from], dy: t.y[p.from] - track.y[part.from] }] : [];
    });
  }

  // The stated margins are those after half a metre and at the catch overhead.
  margin(travel) {
    const { margin_low_m: low, margin_overhead_m: high } = this.clip.forward;
    if (!Number.isFinite(low) || !Number.isFinite(high)) return 0;
    return low + (high - low) * Math.max(0, Math.min(1, (Math.abs(travel) - 0.5) / 0.6));
  }

  column(c, { from, span, reach, step, floor, roof, sign, titled }) {
    const { track } = this, { x, y, part, x0 } = c, [top, base] = reach, svg = s("g");
    const line = (v0, v1, w0, w1, cls) => s("line", { class: cls, x1: v0, y1: v1, x2: w0, y2: w1 });
    for (const v of ticks(floor, roof, (roof - floor) / step)) svg.append(line(from, y(v), from + span, y(v), "grid"));
    for (const v of ticks(c.low, c.far, (c.far - c.low) / 0.1).filter((v) => v)) svg.append(line(x(v), top, x(v), base, "grid"));
    svg.append(line(x(0), top - 6, x(0), base + 6, "plumb"));

    // Every step of the path swept sideways by the margin. All wound the same way, so that they add up to one shape.
    let band = "";
    for (let i = part.from; i < part.to; i++) {
      const [a, b] = [i, i + 1].sort((p, q) => track.y[p] - track.y[q]).map((p) => ({ x: track.x[p] - x0, y: y(track.y[p]), m: this.margin(track.y[p] - track.y[part.from]) }));
      const edge = (p, m) => `${x(p.x + sign * m).toFixed(1)} ${p.y.toFixed(1)}`;
      band += `M${edge(a, -a.m)}L${edge(a, a.m)}L${edge(b, b.m)}L${edge(b, -b.m)}Z`;
    }
    svg.append(s("path", { class: "margin", d: band }));
    const trace = (t, a, b, dx, dy) => { let d = ""; for (let i = a; i <= b; i++) d += `${d ? "L" : "M"}${x(t.x[i] - dx).toFixed(1)} ${y(t.y[i] - dy).toFixed(1)}`; return d; };
    for (const o of c.others) svg.append(s("path", { class: "other", d: trace(o.t, o.from, o.to, o.dx, o.dy) }));
    for (let k = part.a; k < part.b; k++) svg.append(s("path", { class: TO[track.phases[k + 1]] ?? "float", d: trace(track, k * track.n, (k + 1) * track.n, x0, 0) }));

    // Names, on the side of the path that is nearer, and kept from running into each other.
    const names = [], centre = from + span / 2;
    for (const [v, at] of track.extremes(part)) {
      if (!Math.round(100 * v)) continue;
      svg.append(line(x(0), y(at), x(v), y(at), "reach"));
      names.push({ x: x(v), y: y(at), right: x(v) > x(0), text: `Furthest ${v > 0 ? "forward" : "back"}`, more: `${cms(v)} cm`, cls: "far" });
    }
    for (let k = part.a; k <= part.b; k++) {
      const i = k * track.n, name = track.phases[k], v = track.x[i] - x0, got = this.received.includes(name);
      const [px, py] = [x(v), y(track.y[i])];
      if (this.received === PRESSED && (name === "jerk_catch" || (name === "jerk_peak_height" && track.at[k] === track.at[part.b]))) continue;
      svg.append(s("circle", { class: got ? "event got" : "event", cx: px, cy: py, r: got ? 4.5 : 3 }));
      names.push({ x: px, y: py, right: px > centre, text: event(name), more: got ? way(v) : "", cls: got ? "got" : "" });
    }
    for (const right of [false, true]) {
      const side = names.filter((n) => n.right === right).sort((a, b) => a.y - b.y);
      const tall = (n) => (n.more ? 2 * LINE - 1 : LINE);
      let free = -Infinity, end = base + 12;
      for (const n of side) { n.at = Math.max(n.y, free); free = n.at + tall(n); }
      for (const n of side.toReversed()) { n.at = Math.min(n.at, end - tall(n)); end = n.at; }
      for (const n of side) {
        const edge = right ? from + span + 6 : from - 6, anchor = right ? "start" : "end", tx = edge + (right ? 4 : -4);
        svg.append(s("path", { class: "leader", d: `M${n.x} ${n.y}L${edge} ${n.at}` }), s("text", { class: `name ${n.cls}`, x: tx, y: n.at + 4, "text-anchor": anchor }, n.text));
        if (n.more) svg.append(s("text", { class: "more", x: tx, y: n.at + 4 + LINE - 2, "text-anchor": anchor }, n.more));
      }
    }
    const ends = sign > 0 ? ["← back", "forward →"] : ["← forward", "back →"];
    svg.append(s("text", { class: "axis", x: x(0), y: base + 20, "text-anchor": "middle" }, "0"),
      s("text", { class: "axis", x: x(0) - 14, y: base + 20, "text-anchor": "end" }, ends[0]), s("text", { class: "axis", x: x(0) + 14, y: base + 20 }, ends[1]));
    if (titled) svg.append(s("text", { class: "title", x: x(0), y: top - 14, "text-anchor": "middle" }, part.a ? "Jerk" : "Clean"));
    this.svg.append(svg);
  }

  words(track) {
    return track.parts.map((part) => {
      const [[fore], [back]] = track.extremes(part), k = track.phases.findIndex((p, i) => i >= part.a && i <= part.b && this.received.includes(p));
      return `Bar path of rep ${track.rep.index}${track.parts.length > 1 ? (part.a ? ", jerk" : ", clean") : ""}, from the side: at most ${cms(fore)} cm forward and ${cms(back)} cm back`
        + `${k < 0 ? "" : `, ${way(track.x[k * track.n] - track.x[part.from])} at the ${{ bottom: "bottom", jerk_end: "top" }[track.phases[k]] ?? "catch"}`}.`;
    }).join(" ");
  }

  // ---------------------------------------------------------------- the current point

  place(node, frame) {
    const i = frame === null || !this.track ? null : this.track.indexAt(frame);
    node?.setAttribute("visibility", i === null ? "hidden" : "visible");
    if (i === null) return null;
    const part = this.track.partOf(i), c = this.columns.find((k) => k.part === part), [x, y] = this.track.point(i);
    if (!c) { node.setAttribute("visibility", "hidden"); return null; } // on a part that is not drawn
    node.setAttribute("cx", c.x(x - c.x0).toFixed(1));
    node.setAttribute("cy", c.y(y).toFixed(1));
    return [x - c.x0, y];
  }
  show(frame) {
    const at = this.place(this.head, frame);
    const between = !at && this.track && this.track.indexAt(frame) !== null;
    this.now.textContent = at ? this.says(at) : between ? "between the lifts" : "";
  }
  mark(frame) { this.place(this.ghost, frame); } // what the pointer is on, here or in the charts
  says([x, y]) { return !Math.round(100 * x) && !Math.round(100 * y) ? "at the start" : `${way(x)}, ${cms(y)} cm ${y < -0.005 ? "down" : "up"}`; }

  // The point of the path nearest the pointer. Where the path crosses itself, the one nearer in time to `by`.
  nearest(e, by = null) {
    const box = this.svg.getBoundingClientRect(), px = e.clientX - box.left, py = e.clientY - box.top;
    let best = null, least = Infinity;
    this.columns.forEach((c) => {
      for (let i = c.part.from; i <= c.part.to; i++) {
        const far = Math.hypot(c.x(this.track.x[i] - c.x0) - px, c.y(this.track.y[i]) - py), cost = far + (by === null ? 0 : 0.6 * Math.abs(i - by));
        if (cost < least) { least = cost; best = { i, far }; }
      }
    });
    return best;
  }

  // Pressing the path goes there; dragging along it scrubs.
  drag() {
    const { svg, player } = this;
    let held = null;
    svg.addEventListener("pointerdown", (e) => {
      const near = !e.button && this.track && this.nearest(e);
      if (!near || near.far > 60) return;
      svg.setPointerCapture(e.pointerId);
      held = near.i;
      player.tell("hover", null);
      if (player.playing) player.pause();
      player.seek(this.track.frameOf(held));
    });
    svg.addEventListener("pointermove", (e) => {
      if (!this.track) return;
      const near = this.nearest(e, held);
      if (held !== null) { held = near.i; hideTip(); player.seek(this.track.frameOf(held)); return; }
      const on = near.far < 60, frame = this.track.frameOf(near.i);
      svg.classList.toggle("on-path", on);
      player.tell("hover", on ? frame : null);
      if (!on) { hideTip(); return; }
      const c = this.columns.find((k) => k.part === this.track.partOf(near.i)), [x, y] = this.track.point(near.i);
      showTip(e.clientX, e.clientY, h("b", null, this.says([x - c.x0, y])), `${clock(player.timeOf(frame))}, frame ${frame}`);
    });
    const end = () => { held = null; };
    svg.addEventListener("pointerup", end);
    svg.addEventListener("pointercancel", end);
    svg.addEventListener("pointerleave", () => { hideTip(); player.tell("hover", null); });
  }
}
