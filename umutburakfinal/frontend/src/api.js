// Dev: frontend on :5173, backend on :8010. In production the backend serves the
// built frontend, so requests are same-origin.
export const API_BASE = import.meta.env.DEV ? "http://127.0.0.1:8010" : "";

async function check(res) {
  if (res.ok) return res;
  const body = await res.json().catch(() => ({}));
  const detail = typeof body.detail === "string" ? body.detail : `Sunucu hatası: ${res.status}`;
  throw new Error(detail);
}

async function send(path, options) {
  let res;
  try {
    res = await fetch(`${API_BASE}${path}`, options);
  } catch (err) {
    if (err.name === "AbortError") throw err;
    throw new Error("Sunucuya ulaşılamadı. Backend çalışıyor mu?");
  }
  return check(res);
}

const json = (body, extra = {}) => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
  ...extra,
});

export const getJson = (path) => send(path).then((r) => r.json());
export const postJson = (path, body) => send(path, json(body)).then((r) => r.json());
export const postForm = (path, body) => send(path, { method: "POST", body }).then((r) => r.json());
export const postBlob = (path, body) => send(path, json(body)).then((r) => r.blob());

// Reads an NDJSON stream and calls onEvent for every line.
export async function postStream(path, body, onEvent, signal) {
  const res = await send(path, json(body, { signal }));
  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += value;
    const lines = buffer.split("\n");
    buffer = lines.pop();
    lines.filter(Boolean).forEach((line) => onEvent(JSON.parse(line)));
  }
}
