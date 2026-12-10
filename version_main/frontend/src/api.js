// Every call to the FastAPI backend lives here. Owner: E.
// Set VITE_USE_MOCK=1 (npm run mock) to build the UI against the stub before the API is ready.
import mockAnalysis from "./mock/analysis.json";

const BASE = import.meta.env.VITE_API_URL || "http://localhost:8000";
const USE_MOCK = import.meta.env.VITE_USE_MOCK === "1";

async function request(path, options = {}) {
  const res = await fetch(`${BASE}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* not JSON */
    }
    throw new Error(`${res.status} ${detail}`);
  }
  const type = res.headers.get("content-type") || "";
  return type.includes("application/json") ? res.json() : res.text();
}

const qs = (params) => {
  const p = new URLSearchParams();
  Object.entries(params).forEach(([k, v]) => {
    if (v !== undefined && v !== null && v !== "") p.set(k, v);
  });
  const s = p.toString();
  return s ? `?${s}` : "";
};

export const api = {
  baseUrl: BASE,
  isMock: USE_MOCK,

  health: () =>
    USE_MOCK
      ? Promise.resolve({ status: "mock", llm_available: false, model_versions: mockAnalysis.model_versions })
      : request("/health"),

  analyze: (ticket) =>
    USE_MOCK
      ? new Promise((r) => setTimeout(() => r({ ...mockAnalysis, analysis_id: crypto.randomUUID() }), 400))
      : request("/analyze", { method: "POST", body: JSON.stringify(ticket) }),

  feedback: (payload) =>
    USE_MOCK
      ? Promise.resolve({ ok: true, feedback_id: 0 })
      : request("/feedback", { method: "POST", body: JSON.stringify(payload) }),

  resolve: (analysisId) =>
    USE_MOCK
      ? Promise.resolve({ ok: true, resolved_at: new Date().toISOString() })
      : request(`/analyses/${analysisId}/resolve`, { method: "POST" }),

  queue: () => (USE_MOCK ? Promise.resolve([]) : request("/queue?limit=500")),

  tickets: (filters) =>
    USE_MOCK ? Promise.resolve({ count: 0, results: [], facets: {} }) : request(`/tickets${qs(filters)}`),

  ticket: (id, role) => request(`/tickets/${id}${qs({ role })}`),

  kb: (id) => request(`/kb/${id}`),

  mttr: () => (USE_MOCK ? Promise.resolve(null) : request("/mttr")),

  evalSummary: () => (USE_MOCK ? Promise.resolve(null) : request("/eval/summary").catch(() => null)),

  analyses: () => (USE_MOCK ? Promise.resolve([]) : request("/analyses?limit=15")),

  auditExportUrl: () => `${BASE}/audit/export`,
};
