// What the analysis's keys are called on screen. Unknown keys still show, with their name tidied up.

export const LIFTS = {
  snatch: "Snatch", clean: "Clean", clean_and_jerk: "Clean and jerk", jerk: "Jerk", push_press: "Push press",
  back_squat: "Back squat", front_squat: "Front squat",
};
export const LIFT_ORDER = Object.keys(LIFTS);
export const SPEED_KEYS = ["peak_velocity_mps", "peak_concentric_velocity_mps", "jerk_peak_velocity_mps"];

const cm = { unit: "cm", scale: 100, digits: 0 };
const mm = { ...cm, digits: 1 }; // centimetres to the millimetre
const deg = { unit: "°", scale: 1, digits: 0 };
const mps = { unit: "m/s", scale: 1, digits: 2 };
const sec = { unit: "s", scale: 1, digits: 2 };
const pct = { unit: "%", scale: 1, digits: 0 };

const METRICS = {
  peak_velocity_mps: ["Peak bar speed", mps, "Fastest vertical bar speed in the pull"],
  peak_height_m: ["Peak bar height", cm, "Bar height at the top of the pull, above lift-off"],
  drop_to_catch_m: ["Drop to catch", cm, "From the top of the pull down to the catch"],
  catch_over_peak_pct: ["Catch height, of peak", pct, "Catch height as a share of peak height, both from the platform"],
  pull_time_s: ["Pull time", sec, "Lift-off to peak speed"],
  turnover_time_s: ["Turnover time", sec, "Peak speed to catch"],
  path_max_forward_m: ["Furthest forward", cm, "How far the bar went in front of the vertical line through its start, up to the catch"],
  path_max_forward_height_m: ["Furthest forward, at height", cm, "How far above its start the bar was at that point; negative is below"],
  path_max_backward_m: ["Furthest back", cm, "How far the bar went behind the vertical line through its start, up to the catch"],
  path_max_backward_height_m: ["Furthest back, at height", cm, "How far above its start the bar was at that point; negative is below"],
  rearward_sweep_m: ["Sweep toward you", cm, "Furthest the bar came toward the lifter before peak speed"],
  forward_excursion_m: ["Swing forward", cm, "From that point, how far the bar then went forward"],
  loop_to_catch_m: ["Loop back to catch", cm, "From its most forward point, how far the bar came back by the catch"],
  net_horizontal_m: ["Catch, ahead of start", cm, "Where the bar was caught, relative to lift-off; positive is in front"],
  trajectory_type: ["Bar path type", { unit: "", scale: 1, digits: 0 }, "Type 1, 2 or 3, from Cunanan et al. 2020"],
  bar_turn_deg: ["Bar turned", deg, "About the vertical, since the start; positive is the right hand ahead of the left. Good to about 2°"],
  arm_bend_before_peak_deg: ["Arm bend in the pull", deg, "How much the elbows bent before peak speed"],
  torso_tip_first_pull_deg: ["Trunk tip off the floor", deg, "How much the trunk tipped forward before the bar passed the knee"],
  foot_displacement_m: ["Foot movement", cm, "Heel after the catch, relative to lift-off; positive is forward"],
  foot_sideways_m: ["Foot movement to the right", cm, "Feet after the catch, relative to lift-off; negative is to the lifter's left"],
  elbow_extension_after_catch_deg: ["Press-out", deg, "How much the elbows straightened after the catch"],
  lockout_elbow_deg: ["Elbow at lockout", deg, "The straighter elbow of a failed attempt; 180° is a straight arm"],
  jerk_peak_velocity_mps: ["Jerk drive speed", mps, "Fastest vertical bar speed in the drive"],
  jerk_drive_height_m: ["Drive height", cm, "Top of the drive, above the start of the dip"],
  jerk_drop_to_catch_m: ["Jerk drop to catch", cm, "From the top of the drive down to the catch"],
  jerk_dip_depth_m: ["Dip depth", cm, "Start of the dip down to its bottom"],
  jerk_dip_depth_pct_stature: ["Dip depth, of height", pct, "Dip depth as a share of the lifter's height"],
  jerk_dip_time_s: ["Dip time", sec, "Start of the dip to its bottom"],
  jerk_braking_time_s: ["Braking time", sec, "Fastest point of the dip to its bottom"],
  jerk_dip_forward_m: ["Dip drift forward", cm, "Furthest forward the bar went in the dip and drive"],
  peak_concentric_velocity_mps: ["Peak speed up", mps, "Fastest vertical bar speed on the way up"],
  mean_concentric_velocity_mps: ["Mean speed up", mps, "Average vertical bar speed on the way up"],
  depth_bar_travel_m: ["Bar travel down", cm, "Start of the descent to the bottom"],
  eccentric_time_s: ["Time down", sec, "Start of the descent to the bottom"],
  concentric_time_s: ["Time up", sec, "Bottom to the end of the ascent"],
  sticking_velocity_mps: ["Sticking point speed", mps, "Lowest bar speed in the sticking region"],
  sticking_height_m: ["Sticking point height", cm, "Height above the bottom where the bar was slowest"],
  hip_below_knee_m: ["Hip below knee", cm, "At the bottom; positive means the hip is lower"],
  knee_angle_bottom_deg: ["Knee angle, bottom", deg, "180° is a straight leg"],
  torso_lean_bottom_deg: ["Trunk lean, bottom", deg, "From vertical, forward positive"],
  shin_lean_bottom_deg: ["Shin lean, bottom", deg, "From vertical, forward positive"],
  torso_minus_shin_deg: ["Trunk minus shin lean", deg, "Trunk lean less shin lean, at the bottom"],
  torso_tip_out_of_hole_deg: ["Trunk tip out of the hole", deg, "How much the trunk tipped forward early in the ascent"],
  bar_horizontal_range_m: ["Bar drift", cm, "From the furthest back to the furthest forward the bar was in the rep"],
  bar_forward_at_bottom_m: ["Bar forward at bottom", cm, "Relative to the start of the descent; positive is forward"],
  bar_ahead_of_midfoot_top_m: ["Bar ahead of mid-foot, standing", cm, "Before the descent, from halfway between heel and big toe. Good to about 5 cm by itself"],
  bar_ahead_of_midfoot_bottom_m: ["Bar ahead of mid-foot, bottom", cm, "At the bottom, from halfway between heel and big toe. Good to about 5 cm by itself"],
  path_spread_m: ["Spread between reps", mm, "How much the reps' bar paths differ at the same height, as a standard deviation"],
  catch_spread_m: ["Spread at the catch", mm, "How much the reps differ in where the bar was caught, as a standard deviation"],
};
export const SET_KEYS = ["path_spread_m", "catch_spread_m"]; // one number for a whole set, from `consistency`
export const METRIC_ORDER = Object.keys(METRICS);
// The same, in the groups they are read in. Those of the bar path need a camera near enough to side-on.
export const FORWARD = "Bar path and feet";
export const METRIC_GROUPS = [
  ["Speed and height", ["peak_velocity_mps", "peak_height_m", "drop_to_catch_m", "catch_over_peak_pct", "jerk_peak_velocity_mps", "jerk_drive_height_m", "jerk_drop_to_catch_m",
    "jerk_dip_depth_m", "jerk_dip_depth_pct_stature", "peak_concentric_velocity_mps", "mean_concentric_velocity_mps", "depth_bar_travel_m", "sticking_velocity_mps", "sticking_height_m"]],
  ["Timing", ["pull_time_s", "turnover_time_s", "jerk_dip_time_s", "jerk_braking_time_s", "eccentric_time_s", "concentric_time_s"]],
  [FORWARD, ["path_max_forward_m", "path_max_forward_height_m", "path_max_backward_m", "path_max_backward_height_m", "rearward_sweep_m", "forward_excursion_m", "loop_to_catch_m", "net_horizontal_m", "trajectory_type", "jerk_dip_forward_m", "bar_horizontal_range_m", "bar_forward_at_bottom_m",
    "bar_ahead_of_midfoot_top_m", "bar_ahead_of_midfoot_bottom_m", "bar_turn_deg", "foot_displacement_m", "foot_sideways_m"]],
  ["Body", ["hip_below_knee_m", "knee_angle_bottom_deg", "torso_lean_bottom_deg", "shin_lean_bottom_deg", "torso_minus_shin_deg", "torso_tip_out_of_hole_deg", "arm_bend_before_peak_deg", "torso_tip_first_pull_deg",
    "elbow_extension_after_catch_deg", "lockout_elbow_deg"]],
  ["The whole set", SET_KEYS],
];

export const tidy = (key) => { const t = key.replaceAll("_", " ").trim(); return t.charAt(0).toUpperCase() + t.slice(1); };

export function metric(key, lift) {
  if (METRICS[key]) {
    const [label, how, about] = METRICS[key];
    if (lift === "push_press") { // measured like a jerk, but it is not one, and nothing is caught
      return { key, label: tidy(label.replace(/^Jerk /, "").replace("at the catch", "at the top")), about: about.replace("to the catch", "to the top").replace("was caught", "ended"), ...how };
    }
    if (lift?.endsWith("squat")) return { key, label: label.replace("at the catch", "at the bottom"), about: about.replace("up to the catch", "over the rep").replace("was caught", "turned"), ...how };
    return { key, label, about, ...how };
  }
  const tail = { _mps: mps, _m: cm, _s: sec, _deg: deg, _pct: pct };
  const end = Object.keys(tail).find((e) => key.endsWith(e));
  return { key, label: tidy(end ? key.slice(0, -end.length) : key), about: "", ...(end ? tail[end] : { unit: "", scale: 1, digits: 2 }) };
}
export function value(m, v, withUnit = false) {
  if (v === null || v === undefined) return "–";
  const text = (v * m.scale).toFixed(m.digits).replace(/^-(0(\.0+)?)$/, "$1").replace("-", "−");
  return withUnit && m.unit ? `${text}${m.unit === "°" || m.unit === "%" ? "" : " "}${m.unit}` : text;
}

const FLAGS = {
  bar_away_off_floor: "Away off floor", bar_loop_forward: "Forward loop", caught_forward: "Caught forward", small_loop: "Small loop",
  slow_pull: "Slow pull", large_drop: "Large drop", early_arm_bend: "Early arm bend", hips_rise_early: "Hips rise early", jump_forward: "Feet forward",
  press_out: "Press-out", missed_lockout: "Missed lockout", jerk_dip_deep: "Deep dip", jerk_dip_forward: "Dip forward", jerk_slow_reversal: "Slow dip turn", jerk_weak_drive: "Weak drive",
  sticking_point: "Sticking point", bar_path_drift: "Bar drift", depth_high: "High squat", hips_shoot_up: "Hips shoot up",
  // These are remarks, never warnings, so far
  path_deviation: "Bar path", bar_over_foot: "Bar over the foot", bar_turn: "Bar turned", bar_sweep: "Sweep toward you", bar_path: "Bar path", trajectory_type: "Bar path type",
  jump_back: "Feet back", pull_speed: "Pull speed", drop: "Drop to the catch", jerk_dip_shallow: "Shallow dip", jerk_drive: "Drive", press_dip: "Dip", press_dip_forward: "Dip forward",
  press_reversal: "Turn of the dip", press_drive: "Drive", depth: "Depth", depth_borderline: "Close to parallel", torso_forward: "Trunk forward",
};
export const flag = (code) => FLAGS[code] ?? tidy(code);

const EVENTS = {
  liftoff: "Lift-off", peak_velocity: "Peak speed", peak_height: "Top", catch: "Catch", recovery_end: "Stood up",
  descent_start: "Down", bottom: "Bottom", ascent_end: "Up",
  jerk_dip_start: "Dip", jerk_dip_bottom: "Dip bottom", jerk_peak_velocity: "Drive speed", jerk_peak_height: "Drive top", jerk_catch: "Jerk catch", jerk_end: "Finish",
};
export const event = (name) => EVENTS[name] ?? tidy(name);

export const SEVERITY = {
  fault: { order: 0, name: "Fault" }, warn: { order: 1, name: "Warning" }, info: { order: 2, name: "Noted" }, good: { order: 3, name: "Good" },
};

// The notes above a report, sorted by what they mean for the reader. `level` 0 is the loudest.
export function note(text) {
  const rest = (re) => text.replace(re, "").trim();
  if (text.startsWith("UNRELIABLE")) return { level: 0, title: "Do not trust this clip's numbers", text: sentence(rest(/^UNRELIABLE:\s*/)) };
  if (text.startsWith("Scale check")) return { level: 1, title: "Distances and speeds may be off", text: sentence(rest(/^Scale check:\s*/)) };
  if (text.startsWith("The bar reached the top edge")) return { level: 1, title: "The bar left the picture overhead", text };
  if (text.startsWith("No complete rep")) return { level: 1, title: "No complete rep was found", text: "Check the lift type, and check on the video that the bar was followed." };
  if (text.startsWith("The pose classifier reads this as")) return { level: 1, title: "Another exercise, by the look of it", text };
  const angle = text.match(/^Camera is about (\d+)/);
  if (angle) return { level: 1, calm: true, title: `Filmed ${angle[1]}° off side-on: bar path left out`, text };
  const near = text.match(/^Filmed about (\d+)°.*? good to about (\d+) cm low in the lift and (\d+) cm overhead/);
  if (near) return { level: 1, calm: true, title: `Filmed ${near[1]}° off side-on: bar path ±${near[2] === near[3] ? "" : `${near[2]} to `}${near[3]} cm`, text };
  const across = text.match(/^Bar path across the \d+ (\w+)/);
  if (across) return { level: 3, title: `Spread between the ${across[1]}`, text }; // shown with the reps, from the numbers themselves
  const seen = text.match(/^A plate was visible in (\d+%)/);
  if (seen) return { level: 1, title: `Plate seen in ${seen[1]} of the lift; the hands fill in the rest`, text };
  if (text.startsWith("Ignored")) return { level: 2, title: "Some movement was not counted as a lift", text };
  if (text.startsWith("Velocity loss")) return { level: 2, title: text.split(" (")[0].replace(/\.$/, ""), text };
  if (text.startsWith("From the file name")) return { level: 3, title: "", text };
  if (/^(Lift type from the pose classifier|Detected lift|The classifier does not tell|The pose classifier read)/.test(text)) return { level: 2, title: "How the lift type was chosen", text };
  if (text.startsWith("Knee, hip, ankle, trunk and shin angles")) return { level: 2, title: "Leg and trunk angles come from the 3D body model", text };
  if (text.startsWith("Plate gap filling")) return { level: 2, title: "Some missed plates were filled in", text };
  if (text.startsWith("No pose available")) return { level: 1, title: "The lifter was not tracked", text };
  return { level: 2, title: "", text };
}

export const cms = (metres) => String(Math.abs(Math.round(100 * metres)));
// How far the forward and backward distances of a clip can be off, from `horizontal` in its analysis.
export function margins({ margin_low_m: low, margin_overhead_m: high }) {
  if (!Number.isFinite(low) || !Number.isFinite(high)) return "";
  return cms(low) === cms(high) ? `±${cms(low)} cm` : `±${cms(low)} to ${cms(high)} cm`; // low in the lift, and overhead
}

export const sentence = (t) => (t ? t.charAt(0).toUpperCase() + t.slice(1) : t);
export const plural = (n, one, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;
export function clock(seconds) {
  const t = Math.max(0, seconds);
  return `${Math.floor(t / 60)}:${(t % 60).toFixed(2).padStart(5, "0")}`;
}
