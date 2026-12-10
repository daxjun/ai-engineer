import { useEffect, useState } from "react";
import { api } from "./api";
import ClassificationCard from "./components/ClassificationCard";
import Filters from "./components/Filters";
import MttrChart from "./components/MttrChart";
import Recommendation from "./components/Recommendation";
import SimilarTickets from "./components/SimilarTickets";
import SummaryPanel from "./components/SummaryPanel";
import TicketForm from "./components/TicketForm";
import TicketQueue from "./components/TicketQueue";
import { Chip, PriorityBadge, SourceLink, SourceModal, fmtDate } from "./components/ui";

const TABS = ["Queue", "Analyze", "Search", "MTTR"];

function SearchTab({ role, onOpen }) {
  const [filters, setFilters] = useState({});
  const [data, setData] = useState(null);
  const [err, setErr] = useState(null);
  useEffect(() => {
    const t = setTimeout(() => {
      api.tickets({ ...filters, role, limit: 50 }).then(setData).catch((e) => setErr(e.message));
    }, 250);
    return () => clearTimeout(t);
  }, [filters, role]);
  return (
    <div className="space-y-3">
      <Filters value={filters} facets={data?.facets} onChange={setFilters} />
      {err && <p className="text-sm text-red-600">{err}</p>}
      <div className="card overflow-hidden">
        <div className="border-b border-slate-200 px-4 py-2 text-xs text-slate-500">
          {data ? `${data.count} historical tickets${filters.q ? " ranked by the hybrid retriever" : ", newest first"}` : "Loading…"}
        </div>
        <table className="w-full text-sm">
          <tbody>
            {data?.results.map((t) => (
              <tr key={t.id} className="border-t border-slate-100 align-top hover:bg-slate-50">
                <td className="px-4 py-2">
                  <SourceLink id={t.id} onOpen={onOpen} />
                </td>
                <td className="px-2 py-2">
                  <PriorityBadge p={t.priority} />
                </td>
                <td className="px-2 py-2">
                  <div className="font-medium">{t.title}</div>
                  <div className="text-xs text-slate-500">{t.short_summary}</div>
                  {t.match_reason && <div className="text-xs text-blue-700">{t.match_reason}</div>}
                </td>
                <td className="px-2 py-2">
                  <Chip>{t.category}</Chip>
                </td>
                <td className="px-2 py-2 text-xs text-slate-500">{t.application}</td>
                <td className="px-2 py-2 text-xs text-slate-500">{t.status}</td>
                <td className="px-4 py-2 text-xs whitespace-nowrap text-slate-500">{fmtDate(t.created_at)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function AnalysisMeta({ a, onResolved }) {
  const [resolved, setResolved] = useState(null);
  return (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-slate-500">
      <span className="mono">{a.ticket_id}</span>
      <span>
        Redacted: {a.redactions.length ? a.redactions.map((r) => <Chip key={r} className="mr-1">{r}</Chip>) : "nothing"}
      </span>
      <span>Latency {a.latency_ms} ms</span>
      <span title={JSON.stringify(a.model_versions, null, 1)}>
        Models: {a.model_versions.dense_encoder} · {a.model_versions.reranker} · LLM {a.model_versions.recommendation === "llm" ? "on" : "fallback"}
      </span>
      <button
        className="ml-auto text-blue-700 underline disabled:text-slate-400 disabled:no-underline"
        disabled={!!resolved}
        onClick={() =>
          api.resolve(a.analysis_id).then((r) => {
            setResolved(r.resolved_at);
            onResolved?.();
          })
        }
      >
        {resolved ? "Marked resolved" : "Mark ticket resolved"}
      </button>
    </div>
  );
}

export default function App() {
  const [tab, setTab] = useState("Queue");
  const [role, setRole] = useState("analyst");
  const [health, setHealth] = useState(null);
  const [draft, setDraft] = useState(null);
  const [analysis, setAnalysis] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [source, setSource] = useState(null);

  useEffect(() => {
    api.health().then(setHealth).catch(() => setHealth({ status: "down" }));
  }, []);

  const run = async (ticket) => {
    setLoading(true);
    setError(null);
    try {
      setAnalysis(await api.analyze({ ...ticket, role }));
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  const fromQueue = (t) => {
    setDraft(t);
    setTab("Analyze");
    run({ title: t.title, description: t.description, ticket_id: t.ticket_id });
  };

  const apiOk = health && health.status !== "down";

  return (
    <div className="min-h-screen">
      <header className="sticky top-0 z-40 border-b border-slate-200 bg-white/90 backdrop-blur">
        <div className="mx-auto flex max-w-7xl items-center gap-6 px-6 py-3">
          <div>
            <h1 className="text-[15px] font-semibold tracking-tight">IT Ticket Assistant</h1>
            <p className="text-[11px] text-slate-500">Classify · find similar · recommend with citations</p>
          </div>
          <nav className="flex gap-1">
            {TABS.map((t) => (
              <button
                key={t}
                onClick={() => setTab(t)}
                className={`rounded-lg px-3 py-1.5 text-sm font-medium ${tab === t ? "bg-slate-900 text-white" : "text-slate-600 hover:bg-slate-100"}`}
              >
                {t}
              </button>
            ))}
          </nav>
          <div className="ml-auto flex items-center gap-4 text-xs">
            <span className="flex items-center gap-1.5 text-slate-600" title={health ? JSON.stringify(health.model_versions || {}, null, 1) : ""}>
              <span className={`h-2 w-2 rounded-full ${apiOk ? "bg-green-500" : "bg-red-500"}`} />
              {api.isMock ? "Mock API" : apiOk ? `API ok · LLM ${health.llm_available ? "on" : "off (fallbacks)"}` : "API unreachable"}
            </span>
            <label className="flex items-center gap-1.5 text-slate-600">
              Role
              <select className="rounded-md border border-slate-300 px-1.5 py-1" value={role} onChange={(e) => setRole(e.target.value)}>
                <option value="analyst">Analyst</option>
                <option value="privileged">Privileged</option>
              </select>
            </label>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-6 py-5">
        {tab === "Queue" && <TicketQueue onAnalyze={fromQueue} />}

        {tab === "Analyze" && (
          <div className="grid gap-4 lg:grid-cols-[360px_1fr]">
            <div className="lg:sticky lg:top-20 lg:self-start">
              <TicketForm initial={draft} onSubmit={run} loading={loading} />
            </div>
            <div className="space-y-4">
              {error && <p className="card border-red-200 bg-red-50 p-3 text-sm text-red-700">Analysis failed: {error}</p>}
              {!analysis && !loading && !error && (
                <div className="card p-8 text-center text-sm text-slate-500">
                  Submit a ticket, load an example, or pick one from the Queue.
                </div>
              )}
              {loading && <div className="card animate-pulse p-8 text-center text-sm text-slate-500">Analyzing…</div>}
              {analysis && !loading && (
                <>
                  <AnalysisMeta key={analysis.analysis_id} a={analysis} />
                  <Recommendation key={`r-${analysis.analysis_id}`} analysis={analysis} onOpen={setSource} />
                  <div className="grid gap-4 xl:grid-cols-2">
                    <SummaryPanel summary={analysis.summary} />
                    <ClassificationCard classification={analysis.classification} />
                  </div>
                  <SimilarTickets analysis={analysis} onOpen={setSource} />
                </>
              )}
            </div>
          </div>
        )}

        {tab === "Search" && <SearchTab role={role} onOpen={setSource} />}
        {tab === "MTTR" && <MttrChart />}
      </main>
      <SourceModal id={source} role={role} onClose={() => setSource(null)} />
    </div>
  );
}
