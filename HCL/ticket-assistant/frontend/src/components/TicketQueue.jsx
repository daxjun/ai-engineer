import { useEffect, useState } from "react";
import { api } from "../api";
import { Chip, PriorityBadge, fmtDateTime } from "./ui";

// Incoming tickets, sorted by predicted priority, then age (oldest first).
export default function TicketQueue({ onAnalyze }) {
  const [rows, setRows] = useState(null);
  const [err, setErr] = useState(null);

  useEffect(() => {
    api.queue().then(setRows).catch((e) => setErr(e.message));
  }, []);

  if (err) return <p className="card p-4 text-sm text-red-600">Could not load the queue: {err}</p>;
  if (!rows) return <p className="p-4 text-sm text-slate-500">Loading queue…</p>;
  if (!rows.length) return <p className="card p-4 text-sm text-slate-500">The queue is empty (mock mode has no queue).</p>;

  const counts = rows.reduce((a, r) => ({ ...a, [r.predicted_priority]: (a[r.predicted_priority] || 0) + 1 }), {});

  return (
    <div className="card overflow-hidden">
      <div className="flex items-center justify-between border-b border-slate-200 px-4 py-3">
        <div>
          <h2 className="font-semibold">Analyst queue</h2>
          <p className="text-xs text-slate-500">
            Incoming tickets (held-out test split), sorted by predicted priority, then age. P1 always needs human review.
          </p>
        </div>
        <div className="flex gap-2">
          {["P1", "P2", "P3", "P4"].map((p) => (
            <span key={p} className="flex items-center gap-1 text-xs text-slate-600">
              <PriorityBadge p={p} /> {counts[p] || 0}
            </span>
          ))}
        </div>
      </div>
      <table className="w-full text-sm">
        <thead className="bg-slate-50 text-left">
          <tr>
            <th className="label px-4 py-2">Priority</th>
            <th className="label px-2 py-2">Ticket</th>
            <th className="label px-2 py-2">Predicted category</th>
            <th className="label px-2 py-2">Received</th>
            <th className="px-4 py-2" />
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.ticket_id} className="border-t border-slate-100 hover:bg-slate-50">
              <td className="px-4 py-2.5 align-top">
                <PriorityBadge p={r.predicted_priority} />
                <div className="mono mt-1 text-[10px] text-slate-400">{Math.round(r.priority_confidence * 100)}%</div>
              </td>
              <td className="px-2 py-2.5 align-top">
                <div className="flex items-center gap-2">
                  <span className="mono text-xs text-slate-500">{r.ticket_id}</span>
                  <span className="font-medium">{r.title}</span>
                </div>
                <p className="mt-0.5 line-clamp-1 text-xs text-slate-500">{r.description.replace(/\n/g, " ")}</p>
              </td>
              <td className="px-2 py-2.5 align-top">
                <Chip>{r.predicted_category}</Chip>
              </td>
              <td className="px-2 py-2.5 align-top text-xs whitespace-nowrap text-slate-500">{fmtDateTime(r.created_at)}</td>
              <td className="px-4 py-2.5 text-right align-top">
                <button className="btn-ghost py-1" onClick={() => onAnalyze(r)}>
                  Analyze
                </button>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
