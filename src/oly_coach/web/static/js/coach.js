// The coaching column: what not to trust, the reps, what to fix in this one, and its numbers beside the others'.

import { fileUrl } from "./api.js";
import { light } from "./board.js";
import { h } from "./dom.js";
import { LIFTS, METRIC_ORDER, SEVERITY, SPEED_KEYS, metric, note, tidy, value } from "./labels.js";

const FILE_NAMES = { "keyframes.jpg": "Key frames", "bar_path.png": "Bar path plot", "overlay.mp4": "Annotated video", "report.md": "Report", "review.md": "Vision check" };

function notes(clip) {
  const all = clip.notes.map((text) => ({ ...note(text), whole: text })).filter((n) => n.level < 3);
  const loud = all.filter((n) => n.level < 2).sort((a, b) => a.level - b.level), quiet = all.filter((n) => n.level === 2);
  const one = (n) => (n.title
    ? h("details", { class: `note level-${n.level}`, open: n.level === 0 }, h("summary", null, n.title), h("p", null, n.text))
    : h("p", { class: "note" }, n.text));
  return [loud.length ? h("section", { class: "trust", "aria-label": "What not to trust" }, loud.map(one)) : null,
    quiet.length ? h("section", { class: "about-clip" }, h("h3", null, "About this clip"), quiet.map(one)) : null];
}

function finding(f) {
  const reference = [f.threshold && `Reference: ${f.threshold}.`, f.source && `Source: ${f.source}.`].filter(Boolean).join(" ");
  return h("li", { class: `finding ${f.severity}` },
    h("span", { class: `light ${{ warn: "warn", fault: "fault" }[f.severity] ?? ""}`, "aria-hidden": "true" }),
    h("div", null,
      h("p", { class: "says" }, f.severity === "info" ? null : h("b", null, `${SEVERITY[f.severity]?.name ?? tidy(f.severity)}. `), f.message),
      reference && h("p", { class: "reference" }, reference)));
}

function metricsTable(clip) {
  const present = new Set(clip.reps.flatMap((r) => Object.keys(r.metrics)));
  const keys = [...METRIC_ORDER.filter((k) => present.has(k)), ...[...present].filter((k) => !METRIC_ORDER.includes(k))];
  if (!keys.length) return null;
  const head = clip.reps.map((r) => h("th", { scope: "col", "data-rep": r.index }, String(r.index)));
  return h("section", { class: "numbers" }, h("h3", null, "Every rep's numbers"),
    h("table", null,
      h("thead", null, h("tr", null, h("th", { scope: "col" }, h("span", { class: "sr" }, "Measurement")), head, h("th", null, h("span", { class: "sr" }, "Unit")))),
      h("tbody", null, keys.map((k) => {
        const m = metric(k, clip.lift);
        return h("tr", null, h("th", { scope: "row", title: m.about || null }, m.label),
          clip.reps.map((r) => h("td", { class: "num", "data-rep": r.index }, value(m, r.metrics[k]))), h("td", { class: "unit" }, m.unit));
      }))));
}

function review(clip) {
  if (!clip.review) return null;
  const { problems, verdict, model } = clip.review;
  const reps = (verdict.reps ?? []).filter((r) => r.comment);
  return h("section", { class: "review" }, h("h3", null, "Vision model's check"),
    h("p", null, h("b", null, problems.length ? `It disagrees: ${problems.join("; ")}. ` : "It agrees with the reps and events. "), verdict.summary),
    reps.length ? h("ul", null, reps.map((r) => h("li", null, `Rep ${r.index}: ${r.comment}`))) : null,
    verdict.concerns?.length ? h("ul", null, verdict.concerns.map((c) => h("li", null, c))) : null,
    h("p", { class: "quiet" }, `By ${model || "a vision model"}, from the key frames. It can be wrong and changes no numbers.`));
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
    this.node = h("aside", { class: "coach", "aria-label": "Coaching" }, trust,
      clip.reps.length
        ? h("section", { class: "reps" },
          h("h2", null, `${done} ${done === 1 ? "rep" : "reps"} completed${failed ? `, ${failed} failed` : ""}`),
          h("div", { class: "rep-tabs" }, this.tabs), h("p", { class: "quiet" }, unjudged ? "The bar was hardly seen, so these reps were not judged." : "Below each number: its light and peak bar speed in m/s."), this.body)
        : h("section", { class: "reps" }, h("h2", null, "No reps to coach"),
          h("p", null, `The clip was read as a ${(LIFTS[clip.lift] ?? tidy(clip.lift)).toLowerCase()}. If that is wrong, analyse it again with the right lift:`),
          h("p", null, h("code", null, "oly-coach analyze <video> --lift <lift>"))),
      this.table, review(clip), about,
      h("section", { class: "files" }, h("h3", null, "Files from the analysis"),
        h("ul", null, clip.files.map((n) => h("li", null, h("a", { href: fileUrl(clip.id, n), target: "_blank", rel: "noopener" }, FILE_NAMES[n] ?? n))))));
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
