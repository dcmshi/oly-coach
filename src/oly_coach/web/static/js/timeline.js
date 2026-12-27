// Transport, a strip of the whole clip with its reps, and the charts of bar height and speed, on one time axis.

import { BY } from "./api.js";
import { button, h, hideTip, icon, s, showTip, ticks } from "./dom.js";
import { clock, event } from "./labels.js";
import { RATES } from "./player.js";

const LEFT = 38, RIGHT = 8;
const ruler = document.createElement("canvas").getContext("2d");
const HOW = { plate: "Plate seen", shaft: "On the shaft", hands: "By the hands" };

export class Timeline {
  // `reps.of(frame)` is the rep to talk about at a frame; `go(rep)` moves to one.
  constructor(tracks, clip, player, reps) {
    Object.assign(this, { t: tracks, clip, player, reps, whole: !clip.reps.length, width: 0 });
    this.build();
    player.on("frame", () => this.cursor()).on("state", () => this.controls()).on("hover", (f) => this.hair(f));
  }

  build() {
    const { player } = this;
    this.playButton = button("Play", { icon: "play", class: "button icon main", onclick: () => player.toggle() });
    this.rates = RATES.map((r) => button(`${r} times speed`, { text: r === 1 ? "1×" : String(r), title: null, onclick: () => player.setRate(r) }));
    this.loopButton = button("Repeat this rep", { icon: "loop", title: "Repeat this rep (L)", onclick: () => this.toggleLoop() });
    this.clockNode = h("output", { class: "num clock", "aria-label": "Time and frame" });
    this.strip = h("div", { class: "strip", role: "slider", tabindex: "0", "aria-label": "Position in the clip", "aria-valuemin": "0", "aria-valuemax": String(this.t.n - 1) });
    this.zoom = button("Whole clip", { text: "Whole clip", title: "Charts: whole clip or this rep (Z)", onclick: () => this.toggleZoom() });
    this.charts = h("div", { class: "charts" });
    const has = this.clip.reps.length > 0;
    this.key = h("div", { class: "located", "aria-label": "How the bar was located" },
      Object.entries(HOW).map(([k, text]) => h("span", { class: `by ${k}` }, h("i"), text)), h("span", { class: "gap" }), has && this.zoom);
    this.node = h("section", { class: "time", "aria-label": "Timeline" },
      h("div", { class: "transport" },
        has && button("Previous rep", { icon: "previous", title: "Previous rep (P)", onclick: () => this.reps.by(-1) }),
        button("Back one frame", { icon: "back", title: "Back one frame (←)", onclick: () => player.step(-1) }),
        this.playButton,
        button("Forward one frame", { icon: "forward", title: "Forward one frame (→)", onclick: () => player.step(1) }),
        has && button("Next rep", { icon: "next", title: "Next rep (N)", onclick: () => this.reps.by(1) }),
        this.clockNode, h("span", { class: "gap" }),
        h("span", { class: "rates", role: "group", "aria-label": "Speed" }, this.rates),
        has && this.loopButton),
      this.strip, this.charts, this.key);
    this.drag(this.strip, (x) => (x - this.sx0) / (this.sx1 - this.sx0) * (this.t.n - 1));
    this.drag(this.charts, (x) => this.from + (x - LEFT) / (this.width - LEFT - RIGHT) * (this.to - this.from));
    this.charts.addEventListener("pointermove", (e) => this.hover(e));
    this.charts.addEventListener("pointerleave", () => this.unhover());
    this.watch = new ResizeObserver(([e]) => {
      const now = Math.round(e.contentRect.width);
      if (now && now !== this.width) { this.width = now; this.drawStrip(); this.drawCharts(); this.cursor(true); }
    });
    this.watch.observe(this.charts);
    this.controls();
  }

  // Pressing goes there; dragging scrubs, and a clip that was playing carries on afterwards.
  drag(node, frameAt) {
    let resume = false;
    const move = (e) => this.player.seek(frameAt(e.clientX - node.getBoundingClientRect().left));
    node.addEventListener("pointerdown", (e) => {
      if (e.button || e.target.closest("button")) return;
      node.setPointerCapture(e.pointerId);
      resume = this.player.playing;
      if (resume) this.player.pause();
      move(e);
      node.addEventListener("pointermove", move);
    });
    const end = () => { node.removeEventListener("pointermove", move); if (resume) this.player.play(); resume = false; };
    node.addEventListener("pointerup", end);
    node.addEventListener("pointercancel", end);
  }

  toggleZoom() { if (!this.clip.reps.length) return; this.whole = !this.whole; this.drawCharts(); this.cursor(true); this.controls(); }
  toggleLoop() { this.player.setLoop(this.player.loop ? null : this.reps.span(this.reps.of(this.player.frame))); }

  controls() {
    const { player } = this;
    this.playButton.replaceChildren(icon(player.playing ? "pause" : "play"));
    const label = player.playing ? "Pause" : "Play";
    this.playButton.setAttribute("aria-label", label);
    this.playButton.title = `${label} (Space)`;
    RATES.forEach((r, i) => this.rates[i].setAttribute("aria-pressed", String(r === player.rate)));
    this.loopButton.setAttribute("aria-pressed", String(Boolean(player.loop)));
    this.zoom.setAttribute("aria-pressed", String(this.whole));
  }

  // ---------------------------------------------------------------- the whole clip

  drawStrip() {
    const { t, width } = this, high = 44;
    this.sx0 = 0; this.sx1 = width;
    const x = (f) => f / (t.n - 1) * width;
    let low = Infinity, top = -Infinity;
    for (const v of t.height) if (Number.isFinite(v)) { low = Math.min(low, v); top = Math.max(top, v); }
    const y = (v) => high - 5 - (v - low) / (top - low || 1) * (high - 12);
    const every = Math.max(1, Math.floor(t.n / width));
    let d = "";
    for (let i = 0; i < t.n; i += every) if (Number.isFinite(t.height[i])) d += `${d ? "L" : "M"}${x(i).toFixed(1)} ${y(t.height[i]).toFixed(1)}`;
    this.stripReps = this.clip.reps.map((r) => {
      const wide = Math.max(4, x(r.end) - x(r.start));
      const g = s("g", { class: `span${r.failed ? " failed" : ""}` },
        s("rect", { x: x(r.start), y: 0, width: wide, height: high }), s("rect", { class: "foot", x: x(r.start), y: high - 3, width: wide, height: 3 }),
        wide > 12 && s("text", { x: x(r.start) + 4, y: 13 }, String(r.index)));
      return g;
    });
    this.stripHead = s("line", { class: "head", x1: 0, x2: 0, y1: 0, y2: high });
    this.stripX = x;
    this.strip.replaceChildren(s("svg", { width, height: high, viewBox: `0 0 ${width} ${high}`, "aria-hidden": "true" },
      this.stripReps, s("path", { class: "trace", d }), this.stripHead));
  }

  // -------------------------------------------------------------------- the charts

  drawCharts() {
    const { t, clip, width } = this;
    if (!width) return;
    const rep = this.reps.of(this.player.frame);
    this.shownRep = rep;
    const pad = Math.round(0.6 * t.fps);
    [this.from, this.to] = this.whole || !rep ? [0, t.n - 1] : [Math.max(0, rep.start - pad), Math.min(t.n - 1, rep.end + Math.round(1.1 * t.fps))];
    const span = this.to - this.from, x = (f) => LEFT + (f - this.from) / span * (width - LEFT - RIGHT);
    this.x = x;
    const reps = this.whole ? clip.reps : clip.reps.filter((r) => r.end > this.from && r.start < this.to);
    const zero = rep && !this.whole ? rep : clip.reps[0];
    this.base = zero ? t.height[zero.start] : 0;
    const flags = this.whole || !rep ? [] : this.flags(rep, x);
    const lanes = flags.length ? Math.max(...flags.map((f) => f.lane)) + 1 : 0;

    const seconds = (f) => this.player.timeOf(f);
    const marks = ticks(seconds(this.from), seconds(this.to), Math.max(3, Math.floor(width / 90)));
    const step = marks.length > 1 ? marks[1] - marks[0] : 1;
    const toFrame = (time) => this.from + (time - seconds(this.from)) / (seconds(this.to) - seconds(this.from)) * span;
    const times = marks.map((m) => [x(toFrame(m)), `${Math.floor(m / 60)}:${(m % 60).toFixed(step < 1 ? 1 : 0).padStart(step < 1 ? 4 : 2, "0")}`]);

    const room = innerHeight < 860 ? 74 : 98;
    const height = this.chart({ title: zero ? `Bar height above the start of rep ${zero.index}` : "Bar height", unit: "cm", of: (f) => (t.height[f] - this.base) * 100,
      reps, x, times: null, located: true, room });
    const speed = this.chart({ title: "Vertical bar speed", unit: "m/s", of: (f) => t.vy[f], reps, x, times, zero: true, room,
      peaks: rep && !this.whole ? [rep.events.peak_velocity, rep.events.jerk_peak_velocity] : [] });
    for (const f of flags) for (const c of [height, speed]) c.under.append(s("line", { class: "event", x1: f.x, x2: f.x, y1: 0, y2: c.high }));
    const lane = 17;
    this.charts.replaceChildren(
      lanes ? h("div", { class: "flags", style: { height: `${lanes * lane + 2}px` } }, flags.map((f) => [
        h("i", { style: { left: `${f.x}px`, top: `${(lanes - 1 - f.lane) * lane + 2}px` } }),
        h("button", { type: "button", class: f.left ? "left" : null, title: `Go to ${event(f.name).toLowerCase()} (frame ${f.frame})`, style: { left: `${f.x}px`, top: `${(lanes - 1 - f.lane) * lane}px` },
          onclick: () => { this.player.pause(); this.player.seek(f.frame); } }, event(f.name)),
      ])) : "",
      height.node, speed.node);
    this.readouts = [height, speed];
  }

  // Event names as flags on poles. Where names would run into each other they are stacked: the first half of the
  // bunch hangs left of its poles, going up, the second half right, going down. No pole then crosses a name.
  flags(rep, x) {
    ruler.font = `600 12px ${getComputedStyle(document.documentElement).getPropertyValue("--f-text")}`;
    const events = Object.entries(rep.events).filter(([name]) => name !== "jerk_catch" || this.clip.lift !== "push_press").map(([name, frame]) => ({ name, frame, x: x(frame) })).sort((a, b) => a.x - b.x || a.frame - b.frame);
    for (const e of events) e.wide = ruler.measureText(event(e.name)).width + 11;
    let taken = 0; // how far right the names placed so far reach
    for (let i = 0; i < events.length;) {
      let end = i + 1, reach = events[i].x + events[i].wide;
      while (end < events.length && events[end].x < reach) { reach = Math.max(reach, events[end].x + events[end].wide); end++; }
      const bunch = events.slice(i, end);
      let left = Math.floor(bunch.length / 2);
      while (left && Math.min(...bunch.slice(0, left).map((e) => e.x - e.wide)) < taken) left--;
      bunch.forEach((e, k) => { e.left = k < left; e.lane = e.left ? k : bunch.length - 1 - k; });
      taken = Math.max(...bunch.map((e) => (e.left ? e.x : e.x + e.wide)));
      i = end;
    }
    return events;
  }

  chart({ title, unit, of, reps, x, times, zero, located, room, peaks = [] }) {
    const { t, width, from, to } = this;
    // The scale is that of the reps. Racking or dropping the bar is faster than any lift, and may run off the edge.
    let low = zero ? 0 : Infinity, top = -Infinity;
    const lead = Math.round(0.25 * t.fps);
    for (const [a, b] of reps.length ? reps.map((r) => [Math.max(from, r.start - lead), Math.min(to, r.end + lead)]) : [[from, to]]) {
      for (let f = a; f <= b; f++) { const v = of(f); if (Number.isFinite(v)) { low = Math.min(low, v); top = Math.max(top, v); } }
    }
    if (!Number.isFinite(low) || top === low) [low, top] = [low - 1 || -1, low + 1 || 1];
    const marks = ticks(low, top, room / 20);
    const pad = (top - low) * 0.08;
    [low, top] = [low - pad, top + (peaks.length ? 0.24 * (top - low) : pad)]; // the peak's number goes above it
    const high = room, y = (v) => (top - v) / (top - low) * high;
    const under = s("g"), svg = s("svg", { width, height: high + (times ? 20 : 4), viewBox: `0 0 ${width} ${high + (times ? 20 : 4)}`, "aria-hidden": "true" });
    svg.append(s("g", null, reps.map((r) => {
      const left = Math.max(LEFT, x(r.start));
      return s("rect", { class: `band${r.failed ? " failed" : ""}`, x: left, y: 0, width: Math.max(1, Math.min(width - RIGHT, x(r.end)) - left), height: high });
    })));
    for (const v of marks) {
      svg.append(s("line", { class: v === 0 ? "grid zero" : "grid", x1: LEFT, x2: width - RIGHT, y1: y(v), y2: y(v) }),
        s("text", { x: LEFT - 6, y: Math.min(high - 1, Math.max(9, y(v) + 4)), "text-anchor": "end" }, String(+v.toFixed(2)).replace("-", "−")));
    }
    svg.append(under);
    const every = Math.max(1, Math.floor((to - from) / (width - LEFT) / 1.5));
    let d = "", how = null;
    const lines = s("svg", { x: 0, y: 0, width, height: high, class: "lines" }); // an inner svg clips what is drawn in it
    svg.append(lines);
    const flush = () => { if (d.includes("L")) lines.append(s("path", { class: `line ${how ?? ""}`, d })); };
    for (let f = from; f <= to; f += every) {
      const v = of(f), point = `${x(f).toFixed(1)} ${y(v).toFixed(1)}`;
      if (!Number.isFinite(v)) { flush(); d = ""; continue; }
      const now = located ? BY[t.bar_by[f]] : null;
      if (d && now !== how) { flush(); d = `M${d.slice(d.lastIndexOf("L") + 1).replace("M", "")}`; }
      how = now;
      d += `${d ? "L" : "M"}${point}`;
    }
    flush();
    if (this.whole) for (const r of reps) if (x(r.end) - x(r.start) > 10) svg.append(s("text", { class: "rep", x: x(r.start) + 4, y: 11 }, String(r.index)));
    for (const f of peaks) {
      if (f === undefined || f < from || f > to) continue;
      svg.append(s("circle", { class: "peak", cx: x(f), cy: y(of(f)), r: 4 }),
        s("text", { class: "peak", x: x(f), y: y(of(f)) - 8, "text-anchor": "middle" }, of(f).toFixed(2)));
    }
    if (times) for (const [at, text] of times) svg.append(s("text", { x: at, y: high + 15, "text-anchor": at > width - 24 ? "end" : "middle" }, text));
    const hair = s("line", { class: "hair", y1: 0, y2: high, visibility: "hidden" });
    const head = s("g", { class: "head" }, s("line", { x1: 0, x2: 0, y1: 0, y2: high }), s("circle", { r: 4 }));
    svg.append(hair, head);
    const now = h("output", { class: "num" });
    const digits = unit === "cm" ? 0 : 2;
    const move = (f) => {
      const v = of(f), inside = f >= from && f <= to && Number.isFinite(v), shown = v >= low && v <= top;
      head.setAttribute("visibility", inside ? "visible" : "hidden");
      if (inside) { head.setAttribute("transform", `translate(${x(f).toFixed(1)} 0)`); head.lastChild.setAttribute("cy", y(v)); head.lastChild.setAttribute("visibility", shown ? "inherit" : "hidden"); }
      now.textContent = Number.isFinite(v) ? `${v.toFixed(digits).replace(/^-(0(\.0+)?)$/, "$1").replace("-", "−")} ${unit}` : "";
    };
    return { node: h("figure", null, h("figcaption", null, title, now), svg), under, high, of, move, hair };
  }

  hover(e) {
    if (e.buttons || !this.readouts || e.target.closest("button")) { this.unhover(); return; }
    const box = this.charts.getBoundingClientRect();
    const f = Math.round(this.from + (e.clientX - box.left - LEFT) / (this.width - LEFT - RIGHT) * (this.to - this.from));
    if (f < this.from || f > this.to) { this.unhover(); return; }
    const [height, speed] = this.readouts;
    this.player.tell("hover", f);
    showTip(e.clientX, e.clientY, h("b", null, `${height.of(f).toFixed(0)} cm, ${speed.of(f).toFixed(2)} m/s`.replaceAll("-", "−")),
      `${clock(this.player.timeOf(f))}, frame ${f}`);
  }

  unhover() {
    hideTip();
    this.player.tell("hover", null);
  }
  hair(f) {
    const inside = f !== null && f >= this.from && f <= this.to;
    for (const { hair } of this.readouts ?? []) {
      if (inside) { hair.setAttribute("x1", this.x(f)); hair.setAttribute("x2", this.x(f)); }
      hair.setAttribute("visibility", inside ? "visible" : "hidden");
    }
  }

  cursor(force = false) {
    const f = this.player.frame;
    if (!this.width) return;
    const rep = this.reps.of(f);
    if (rep !== this.shownRep && !this.whole) this.drawCharts();
    if (rep !== this.markedRep || force) {
      this.stripReps?.forEach((g, i) => g.classList.toggle("on", this.clip.reps[i] === rep));
      this.markedRep = rep;
    }
    this.stripHead?.setAttribute("transform", `translate(${this.stripX(f).toFixed(1)} 0)`);
    this.readouts?.forEach((c) => c.move(f));
    this.clockNode.replaceChildren(clock(this.player.timeOf(f)), h("small", null, `frame ${f}`));
    this.strip.setAttribute("aria-valuenow", String(f));
    this.strip.setAttribute("aria-valuetext", `${clock(this.player.timeOf(f))}${rep ? `, rep ${rep.index}` : ""}`);
    const how = BY[this.t.bar_by[f]];
    if (how !== this.how) { for (const n of this.key.querySelectorAll(".by")) n.classList.toggle("on", n.classList.contains(how)); this.how = how; }
  }

  leave() { this.watch.disconnect(); }
}
