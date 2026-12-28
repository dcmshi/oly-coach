// Talking to the local server.

const query = (id, more = {}) => `?${new URLSearchParams({ id, ...more })}`;

async function ask(path, options) {
  let answer;
  try {
    answer = await fetch(path, options);
  } catch {
    throw new Error("The server is not answering. Start it again with oly-coach serve, then reload this page.");
  }
  if (answer.ok) return answer;
  const { error } = await answer.json().catch(() => ({ error: `the server answered ${answer.status}` }));
  throw new Error(error);
}

const API = 4; // what this page needs the server to be able to do
const old = (given) => {
  if (given.api === API || given.said) return given;
  throw new Error("The program has been updated since it was started. Stop it with Ctrl+C where it runs, start it again, then reload this page.");
};

let kept; // the overview is also what gives a clip its neighbours, so it is asked for once per visit to the board
export function overview(fresh = false) {
  if (fresh || !kept) {
    kept = ask("/api/overview").then((a) => a.json()).then(old);
    kept.catch(() => { kept = undefined; });
  }
  return kept;
}
export const clip = (id) => ask(`/api/clip${query(id)}`).then((a) => a.json()).then(old);
const post = (path, value) => ask(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(value) }).then((a) => a.json());
export const change = (clips, note) => post("/api/about", { clips, note }).finally(() => { kept = undefined; });
export const renameTag = (from, to, note) => post("/api/tags/rename", { from, to, note }).finally(() => { kept = undefined; });
export const undo = () => ask("/api/undo", { method: "POST" }).then((a) => a.json()).finally(() => { kept = undefined; });
export const videoInfo = (id) => ask(`/api/video${query(id)}`).then((a) => a.json());
export const previewStatus = (id) => ask(`/api/preview${query(id)}`).then((a) => a.json());
export const startPreview = (id) => ask(`/api/preview${query(id)}`, { method: "POST" }).then((a) => a.json());
export const named = (name) => ask(`/api/named?${new URLSearchParams({ name })}`).then((a) => a.json());
export const jobs = () => ask("/api/jobs").then((a) => a.json());
export const startJob = (clip, options, about = {}) => post("/api/jobs", { clip, options, about });
export const endJob = (what, job) => ask(`/api/jobs/${what}?${new URLSearchParams({ job })}`, { method: "POST" }).then((a) => a.json());

// With XMLHttpRequest, because fetch cannot say how much of a file has been sent.
export const upload = (file, progress) => new Promise((resolve, reject) => {
  const x = new XMLHttpRequest();
  x.open("POST", `/api/upload?${new URLSearchParams({ name: file.name, modified: file.lastModified })}`);
  x.responseType = "json";
  x.upload.onprogress = (e) => { if (e.lengthComputable) progress(e.loaded / e.total); };
  x.onload = () => (x.status === 200 ? resolve(x.response) : reject(new Error(x.response?.error ?? `the server answered ${x.status}`)));
  x.onerror = () => reject(new Error("The file could not be sent. Check that the server is still running and that there is room on the disk."));
  x.send(file);
});

export const videoUrl = (id) => `/media/video${query(id)}`;
export const previewUrl = (id) => `/media/preview${query(id)}`;
export const fileUrl = (id, name) => `/media/file${query(id, { name })}`;

const TYPES = { float32: Float32Array, int32: Int32Array, uint32: Uint32Array, int16: Int16Array, uint16: Uint16Array, uint8: Uint8Array };

// The binary format is described in tracks.py: a length, a JSON header, then arrays viewed in place.
function unpack(buffer) {
  const size = new DataView(buffer).getUint32(0, true);
  const head = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, size)));
  for (const a of head.arrays) {
    head[a.name] = new TYPES[a.type](buffer, 4 + size + a.offset, a.shape.reduce((x, y) => x * y, 1));
  }
  return head;
}
export const tracks = (id) => ask(`/api/frames${query(id)}`).then((a) => a.arrayBuffer()).then(unpack);
export const cloud = (id) => ask(`/media/cloud${query(id)}`).then((a) => a.arrayBuffer()).then(unpack);

export const UNKNOWN = -32768;
export const BY = ["lost", "hands", "shaft", "plate"];
