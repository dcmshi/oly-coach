// The coaching column: what not to trust, the reps, what to fix in this one, and its numbers beside the others'.

import { fileUrl } from "./api.js";
import { light } from "./board.js";
import { h } from "./dom.js";
import { openAnalyse } from "./newclip.js";
import { FORWARD, LIFTS, METRIC_GROUPS, SEVERITY, SPEED_KEYS, metric, note, sentence, tidy, value } from "./labels.js";

const FILE_NAMES = { "keyframes.jpg": "Key frames", "bar_path.png": "Bar path plot", "overlay.mp4": "Annotated video", "report.md": "Report", "review.md": "Vision check" };

// Where metres come from in this clip.
function scale({ scale: s }) {
  const mm = (v) => `${v.toFixed(2)} mm per pixel`;
  if (s.from !== "plate") {
    const off = s.plate_mm_per_px ? Math.round(100 * (s.plate_mm_per_px / s.mm_per_px - 1)) : 0;
    const moved = s.standing_mm_per_px ? 100 * (s.mm_per_px / s.standing_mm_per_px - 1) : 0;
    return `Distances and speeds are scaled from the height given, ${s.stature_m.toFixed(2)} m: ${mm(s.mm_per_px)}`
      + (s.from === "height_at_lift" ? " where the lifts are done" + (Math.abs(moved) >= 0.5 ? `, ${Math.abs(moved).toFixed(0)}% ${moved < 0 ? "less" : "more"} than where the height was read.` : ", the same as where the height was read.")
        : ` where the lifter stands${s.why ? `. It was not moved to where the lifts are done, because ${s.why}` : ""}.`)
      + (s.plate_mm_per_px ? ` The 450 mm plate alone would give ${mm(s.plate_mm_per_px)}, ${off ? `so ${Math.abs(off)}% ${off < 0 ? "shorter and slower" : "longer and faster"}` : "the same"}.` : "");
  }
  return `Distances and speeds are scaled from the 450 mm plate: ${mm(s.mm_per_px)}.`
    + (s.stature_from === "given" ? " The height given is used for body measurements only, because the bar was followed at one plate's distance."
      : s.stature_m ? ` By that scale the lifter is ${s.stature_m.toFixed(2)} m tall; if that is wrong, so are the distances. Giving the height when analysing fixes it when both plates are followed.` : "");
}

function notes(clip) {
  const all = clip.notes.map((text) => ({ ...note(text), whole: text })).filter((n) => n.level < 3);
  const loud = all.filter((n) => n.level < 2).sort((a, b) => a.level - b.level || Boolean(a.calm) - Boolean(b.calm)), quiet = all.filter((n) => n.level === 2);
  const doubted = loud.find((n) => n.whole.startsWith("Scale check"));
  const one = (n) => (n.title
    ? h("details", { class: `note level-${n.level}${n.calm ? " calm" : ""}`, open: n.level === 0 }, h("summary", null, n.title), h("p", null, n.text), n === doubted ? h("p", null, scale(clip)) : null)
    : h("p", { class: "note" }, n.text));
  if (!doubted) quiet.unshift({ level: 2, title: clip.scale.from !== "plate" ? "Scaled from the lifter's height" : "Scaled from the plate's size", text: scale(clip) });
  return [loud.length ? h("section", { class: "trust", "aria-label": "What not to trust" }, loud.map(one)) : null,
    quiet.length ? h("section", { class: "about-clip" }, h("h3", null, "About this clip"), quiet.map(one)) : null];
}

// What the camera's angle leaves open is said first, so that nobody reads it as something to fix.
const UNSURE = /, which is too close to call\.$/;
function says(f) {
  if (UNSURE.test(f.message)) return [h("b", null, "Too close to call. "), f.message.replace(UNSURE, ".")];
  return [f.severity === "info" ? null : h("b", null, `${SEVERITY[f.severity]?.name ?? tidy(f.severity)}. `), f.message];
}
function finding(f) {
  const fix = f.severity === "fault" || f.severity === "warn";
  return h("li", { class: `finding ${f.severity}` },
    h("span", { class: `light ${fix ? f.severity : ""}`, "aria-hidden": "true" }),
    h("div", null,
      h("p", { class: "says" }, says(f)),
      f.threshold || f.source ? h("p", { class: "reference" }, f.threshold ? h("span", null, sentence(f.threshold)) : null, f.source ? h("cite", null, sentence(f.source)) : null) : null));
}

function metricsTable(clip) {
  const present = new Set(clip.reps.flatMap((r) => Object.keys(r.metrics)));
  if (!present.size) return null;
  const listed = new Set(METRIC_GROUPS.flatMap(([, keys]) => keys));
  const groups = [...METRIC_GROUPS, ["Other", [...present].filter((k) => !listed.has(k))]].map(([title, keys]) => [title, keys.filter((k) => present.has(k))]).filter(([, keys]) => keys.length);
  const line = (k) => {
    const m = metric(k, clip.lift);
    return h("tr", null, h("th", { scope: "row", title: m.about || null }, m.label, m.unit && h("small", null, m.unit)),
      clip.reps.map((r) => h("td", { class: "num", "data-rep": r.index }, value(m, r.metrics[k]))));
  };
  const { quality, why } = clip.forward;
  const rows = (title, keys) => (title === FORWARD && quality === "left_out" ? h("tr", null, h("td", { class: "left-out", colspan: clip.reps.length + 1 }, `Left out: ${why}.`)) : keys.map(line));
  return h("section", { class: "numbers" }, h("h3", null, "Every rep's numbers"),
    h("table", null, groups.map(([title, keys], i) => h("tbody", null,
      h("tr", { class: "group" }, h("th", { scope: "rowgroup" }, title), clip.reps.map((r) => h("th", { scope: "col", "data-rep": i ? null : r.index, class: "rep-no" }, i ? "" : String(r.index)))),
      rows(title, keys)))));
}

// How alike the reps' paths are. It takes three of a kind. In a clean and jerk it is of the cleans or of the jerks.
function alike({ consistency: c, lift }) {
  const given = ["path_spread_m", "catch_spread_m"].filter((k) => Number.isFinite(c[k]));
  if (!given.length) return null;
  const say = (k) => value(metric(k), c[k], true), up = Math.round(100 * c.path_spread_max_height_m);
  return h("div", { class: "alike" }, h("h3", null, `Bar path across ${Math.round(c.reps)} ${c.of ?? "reps"}`),
    h("p", null, given.map((k) => h("span", null, h("b", { class: "num" }, `±${say(k)}`), k === "path_spread_m" ? " at the same height" : lift.endsWith("squat") ? " at the bottom" : lift === "push_press" ? " at the top" : " at the catch"))),
    h("p", { class: "quiet" }, "Standard deviation, forward and back.", Number.isFinite(c.path_spread_max_m) ? ` Widest ${Math.abs(up)} cm ${lift.endsWith("squat") ? "below" : "above"} the start, ±${say("path_spread_max_m")}.` : "",
      " About 1 cm of it is the measurement; there is no published norm."));
}

function review(clip) {
  if (!clip.review) return null;
  const { problems, verdict, model } = clip.review;
  const reps = (verdict.reps ?? []).filter((r) => r.comment);
  return h("section", { class: "review" }, h("h3", null, "Vision model's check"),
    h("p", null, h("b", null, problems.length ? `It disagrees: ${problems.join("; ")}. ` : "It agrees with the reps and events. "), verdict.summary),
    reps.length ? h("ul", null, reps.map((r) => h("li", null, `Rep ${r.index}: ${r.comment}`))) : null,
    verdict.concerns?.length ? h("ul", null, verdict.concerns.map((c) => h("li", null, c))) : null,
    h("p", { class: "quiet" }, `By ${model || "a vision model"}, from the key frames. It can be wrong and changes no numbers.${clip.review.old ? " It was made for an earlier analysis of this clip." : ""}`));
}

export class Coach {
  constructor(clip, reps) {
    this.clip = clip;
    this.reps = reps;
    const [trust, about] = notes(clip);
    const unjudged = clip.notes.some((n) => n.startsWith("UNRELIABLE"));
    this.tabs = clip.reps.map((r) => {
      const speed = SPEED_KEYS.map((k) => r.metrics[k]).find((v) => v !== undefined && v !== null);
      const flags = r.findings.filter((f) => SEVERITY[f.severity]?.order < 2);
      const worst = flags.some((f) => f.severity === "fault") ? "fault" : flags.length ? "warn" : "";
      return h("button", { type: "button", class: "rep", onclick: () => reps.go(r), "aria-label": `Rep ${r.index}${r.failed ? ", failed attempt" : ""}` },
        h("b", null, String(r.index)), light({ failed: r.failed, worst, unjudged }), h("small", { class: "num" }, speed ? speed.toFixed(2) : "–"));
    });
    this.body = h("div", { class: "says-now", "aria-live": "off" });
    this.table = metricsTable(clip);
    const done = clip.reps.filter((r) => !r.failed).length, failed = clip.reps.length - done;
    this.corrected = h("section", { class: "corrected", "aria-label": "The lift was corrected" });
    this.lift();
    this.node = h("aside", { class: "coach", "aria-label": "Coaching" }, this.corrected, trust,
      clip.reps.length
        ? h("section", { class: "reps" },
          h("h2", null, `${done} ${done === 1 ? "rep" : "reps"} completed${failed ? `, ${failed} failed` : ""}`),
          h("div", { class: "rep-tabs" }, this.tabs), h("p", { class: "quiet" }, unjudged ? "The bar was hardly seen, so these reps were not judged." : "Below each number: its light and peak bar speed in m/s."), alike(clip), this.body)
        : h("section", { class: "reps" }, h("h2", null, "No reps to coach"),
          h("p", null, `The clip was read as a ${(LIFTS[clip.lift] ?? tidy(clip.lift)).toLowerCase()}. If that is wrong, analyse it again with the right lift:`),
          h("p", null, h("code", null, "oly-coach analyze <video> --lift <lift>"))),
      this.table, review(clip), about,
      h("section", { class: "files" }, h("h3", null, "Files from the analysis"),
        h("ul", null, clip.files.map((n) => h("li", null, h("a", { href: fileUrl(clip.id, n), target: "_blank", rel: "noopener" }, FILE_NAMES[n] ?? n), clip.old_files.includes(n) ? h("small", null, " from an earlier analysis") : null)))));
  }

  // The numbers belong to the lift the clip was analysed as. If someone has since said it is another, they need to know.
  lift() {
    const { clip } = this, name = (k) => (LIFTS[k] ?? tidy(k)).toLowerCase();
    this.corrected.hidden = clip.lift === clip.analysed_as;
    if (this.corrected.hidden) { this.corrected.replaceChildren(); return; }
    this.corrected.replaceChildren(h("h3", null, `Worked out for a ${name(clip.analysed_as)}`),
      h("p", null, `You have called this a ${name(clip.lift)} since. The reps, findings and numbers below are still those of a ${name(clip.analysed_as)}.`),
      clip.video ? h("button", { type: "button", class: "button main", onclick: () => openAnalyse({ again: clip }) }, `Analyse again as a ${name(clip.lift)}`) : h("p", null, "To analyse it again, start the server with the folder its video is in."));
  }

  show(frame) {
    const rep = this.reps.of(frame);
    if (!rep || rep === this.rep) return;
    this.rep = rep;
    this.tabs.forEach((t, i) => t.setAttribute("aria-current", String(this.clip.reps[i] === rep)));
    const found = [...rep.findings].sort((a, b) => (SEVERITY[a.severity]?.order ?? 2) - (SEVERITY[b.severity]?.order ?? 2));
    this.body.replaceChildren(
      h("h3", null, `Rep ${rep.index}`, rep.failed ? h("span", { class: "failed" }, h("span", { class: "light failed" }), "Failed attempt") : null),
      found.length ? h("ul", null, found.map(finding)) : h("p", { class: "quiet" }, "No findings for this rep."));
    this.table?.querySelectorAll("[data-rep]").forEach((n) => n.classList.toggle("on", n.dataset.rep === String(rep.index)));
  }
}
