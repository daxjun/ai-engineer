import { useEffect, useState } from "react";
import { api } from "../api";

const PRIORITY_STYLE = {
  P1: "bg-red-50 text-red-700 ring-red-200",
  P2: "bg-orange-50 text-orange-700 ring-orange-200",
  P3: "bg-amber-50 text-amber-800 ring-amber-200",
  P4: "bg-slate-100 text-slate-600 ring-slate-200",
};

export function PriorityBadge({ p }) {
  return (
    <span className={`inline-flex items-center rounded-md px-1.5 py-0.5 text-xs font-semibold ring-1 ring-inset ${PRIORITY_STYLE[p] || PRIORITY_STYLE.P4}`}>
      {p}
    </span>
  );
}

// Status colours always travel with an icon and a word, never colour alone.
const CONF = {
  High: { color: "var(--color-good)", icon: "●", text: "High confidence", tone: "text-green-800 bg-green-50 ring-green-200" },
  Medium: { color: "var(--color-warning)", icon: "◐", text: "Medium confidence", tone: "text-amber-900 bg-amber-50 ring-amber-200" },
  Low: { color: "var(--color-serious)", icon: "○", text: "Low confidence", tone: "text-orange-900 bg-orange-50 ring-orange-200" },
};

export function ConfidenceBadge({ level, size = "md" }) {
  const c = CONF[level] || CONF.Low;
  return (
    <span className={`inline-flex items-center gap-1.5 rounded-full font-semibold ring-1 ring-inset ${c.tone} ${size === "sm" ? "px-2 py-0.5 text-xs" : "px-3 py-1 text-sm"}`}>
      <span style={{ color: c.color }} aria-hidden>
        {c.icon}
      </span>
      {c.text}
    </span>
  );
}

export function ProbBar({ value, color = "var(--color-series-1)" }) {
  const pct = Math.round((value || 0) * 100);
  return (
    <div className="flex items-center gap-2" title={`${pct}%`}>
      <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-100">
        <div className="h-full rounded-full" style={{ width: `${pct}%`, background: color }} />
      </div>
      <span className="mono w-9 shrink-0 text-right text-xs text-slate-600">{pct}%</span>
    </div>
  );
}

export function Section({ title, right, children, className = "" }) {
  return (
    <section className={`card p-4 ${className}`}>
      <div className="mb-3 flex items-center justify-between gap-2">
        <h3 className="label">{title}</h3>
        {right}
      </div>
      {children}
    </section>
  );
}

export function Chip({ children, className = "" }) {
  return <span className={`inline-flex items-center rounded-md bg-slate-100 px-1.5 py-0.5 text-xs text-slate-700 ${className}`}>{children}</span>;
}

const VERDICTS = [
  { key: "useful", label: "Useful", icon: "✓" },
  { key: "incorrect", label: "Incorrect", icon: "✕" },
  { key: "unresolved", label: "Didn't resolve", icon: "…" },
];

export function FeedbackButtons({ analysisId, targetType, targetId, compact = false }) {
  const [sent, setSent] = useState(null);
  const [err, setErr] = useState(null);
  const send = async (verdict) => {
    try {
      await api.feedback({ analysis_id: analysisId, target_type: targetType, target_id: targetId, verdict });
      setSent(verdict);
      setErr(null);
    } catch (e) {
      setErr(e.message);
    }
  };
  if (sent) {
    return <span className="text-xs text-slate-500">Feedback saved: {VERDICTS.find((v) => v.key === sent)?.label}</span>;
  }
  return (
    <div className="flex items-center gap-1" title={err || ""}>
      {VERDICTS.map((v) => (
        <button
          key={v.key}
          onClick={() => send(v.key)}
          className="rounded-md border border-slate-200 px-2 py-0.5 text-xs text-slate-600 hover:border-slate-400 hover:bg-slate-50"
        >
          <span aria-hidden>{v.icon}</span>
          {compact ? "" : ` ${v.label}`}
        </button>
      ))}
      {err && <span className="text-xs text-red-600">failed</span>}
    </div>
  );
}

export function SourceLink({ id, onOpen }) {
  const isKb = id?.startsWith("KB-");
  return (
    <button
      onClick={() => onOpen?.(id)}
      className={`mono rounded px-1.5 py-0.5 text-xs font-medium ring-1 ring-inset hover:underline ${
        isKb ? "bg-violet-50 text-violet-700 ring-violet-200" : "bg-blue-50 text-blue-700 ring-blue-200"
      }`}
    >
      {id}
    </button>
  );
}

export function SourceModal({ id, role, onClose }) {
  const [data, setData] = useState(null);
  const [err, setErr] = useState(null);
  useEffect(() => {
    if (!id) return;
    setData(null);
    setErr(null);
    (id.startsWith("KB-") ? api.kb(id) : api.ticket(id, role)).then(setData).catch((e) => setErr(e.message));
  }, [id, role]);
  if (!id) return null;
  return (
    <div className="fixed inset-0 z-50 flex items-start justify-center bg-slate-900/30 p-6 pt-20" onClick={onClose}>
      <div className="card max-h-[75vh] w-full max-w-2xl overflow-auto p-5 shadow-xl" onClick={(e) => e.stopPropagation()}>
        <div className="mb-3 flex items-center justify-between">
          <span className="mono text-sm font-semibold">{id}</span>
          <button className="btn-ghost py-1" onClick={onClose}>
            Close
          </button>
        </div>
        {err && <p className="text-sm text-red-600">{err}</p>}
        {!data && !err && <p className="text-sm text-slate-500">Loading…</p>}
        {data && id.startsWith("KB-") && (
          <div className="space-y-3 text-sm">
            <h4 className="text-base font-semibold">{data.title}</h4>
            <p className="text-slate-600">
              <span className="label mr-2">Cause</span>
              {data.cause}
            </p>
            <ol className="list-decimal space-y-1 pl-5">
              {data.steps.map((s) => (
                <li key={s}>{s}</li>
              ))}
            </ol>
          </div>
        )}
        {data && !id.startsWith("KB-") && (
          <div className="space-y-3 text-sm">
            <div className="flex flex-wrap items-center gap-2">
              <PriorityBadge p={data.priority} />
              <Chip>{data.category}</Chip>
              <Chip>{data.subcategory}</Chip>
              <Chip>{data.status}</Chip>
              {data.restricted && <Chip className="bg-slate-800 text-white">restricted</Chip>}
            </div>
            <h4 className="text-base font-semibold">{data.title}</h4>
            <p className="whitespace-pre-line text-slate-700">{data.description}</p>
            <div>
              <div className="label mb-1">Resolution notes</div>
              <p className="text-slate-800">{data.resolution_notes || "—"}</p>
            </div>
            <p className="text-xs text-slate-500">
              {data.affected_service} · {data.application} · {data.environment} · {data.assignment_group} · created{" "}
              {fmtDate(data.created_at)}
            </p>
          </div>
        )}
      </div>
    </div>
  );
}

export function fmtDate(iso) {
  if (!iso) return "—";
  const d = new Date(iso);
  return d.toLocaleDateString(undefined, { day: "2-digit", month: "short", year: "numeric" });
}

export function fmtDateTime(iso) {
  if (!iso) return "—";
  const d = new Date(iso);
  return d.toLocaleString(undefined, { day: "2-digit", month: "short", hour: "2-digit", minute: "2-digit" });
}
