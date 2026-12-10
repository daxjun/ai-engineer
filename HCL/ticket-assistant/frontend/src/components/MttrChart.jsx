import { useEffect, useState } from "react";
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../api";
import { ConfidenceBadge, Section, fmtDateTime } from "./ui";

const BLUE = "#257de0"; // categorical slot 1: baseline
const ORANGE = "#f47230"; // categorical slot 2: assisted (projected)
const STATUS = { High: "#0aac23", Medium: "#fbb315", Low: "#f18a59" };
const AXIS = { fontSize: 11, fill: "#666666" };
// Legend text stays in the text colour; the swatch carries the series identity.
const legendText = (value) => <span style={{ color: "#191919" }}>{value}</span>;

function Tile({ label, value, sub }) {
  return (
    <div className="card p-4">
      <div className="label">{label}</div>
      <div className="mt-1 text-2xl font-semibold tracking-tight">{value}</div>
      {sub && <div className="mt-0.5 text-xs text-slate-500">{sub}</div>}
    </div>
  );
}

function TooltipBox({ active, payload, label, unit = "h" }) {
  if (!active || !payload?.length) return null;
  return (
    <div className="rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs shadow-md">
      <div className="mb-1 font-semibold">{label}</div>
      {payload.map((p) => (
        <div key={p.dataKey} className="flex items-center gap-2">
          <span className="inline-block h-2 w-2 rounded-sm" style={{ background: p.color }} />
          <span className="text-slate-600">{p.name}</span>
          <span className="mono ml-auto pl-3 font-medium">
            {typeof p.value === "number" ? p.value.toFixed(unit === "%" ? 0 : 1) : p.value}
            {unit}
          </span>
        </div>
      ))}
    </div>
  );
}

export default function MttrChart() {
  const [data, setData] = useState(null);
  const [evalSum, setEvalSum] = useState(null);
  const [recent, setRecent] = useState([]);
  const [reduction, setReduction] = useState(50);
  const [table, setTable] = useState(false);
  const [err, setErr] = useState(null);

  useEffect(() => {
    api.mttr().then(setData).catch((e) => setErr(e.message));
    api.evalSummary().then(setEvalSum);
    api.analyses().then(setRecent).catch(() => {});
  }, []);

  if (err) return <p className="card p-4 text-sm text-red-600">Could not load MTTR: {err}</p>;
  if (!data) return <p className="p-4 text-sm text-slate-500">Loading MTTR…</p>;

  const proj = data.projection;
  const cats = proj ? Object.entries(proj.by_category).filter(([c]) => c !== "_all") : [];
  const rows = cats.map(([cat, v]) => ({
    category: cat.replace("General / Service request", "General / Service req."),
    baseline: v.baseline_mean_h,
    assisted: v[`assisted_mean_h_${reduction}`],
    n: v.n,
    eligible: v.eligible,
  }));
  const all = proj?.by_category?._all;
  const base = data.baseline._all;

  const confRows = evalSum?.confidence_by_type
    ? Object.entries(evalSum.confidence_by_type).map(([type, c]) => {
        const n = (c.High || 0) + (c.Medium || 0) + (c.Low || 0) || 1;
        return {
          type,
          High: (100 * (c.High || 0)) / n,
          Medium: (100 * (c.Medium || 0)) / n,
          Low: (100 * (c.Low || 0)) / n,
          n,
        };
      })
    : null;

  return (
    <div className="space-y-4">
      <div className="grid gap-3 md:grid-cols-4">
        <Tile label="Baseline MTTR (history)" value={`${base.mean_h.toFixed(1)} h`} sub={`${base.n} resolved tickets · SLA breach ${(base.sla_breach_rate * 100).toFixed(1)}%`} />
        <Tile
          label="Projected assisted MTTR (test)"
          value={all ? `${all.assisted_mean_h_70.toFixed(1)}–${all.assisted_mean_h_30.toFixed(1)} h` : "run run.py eval"}
          sub={all ? `vs ${all.baseline_mean_h.toFixed(1)} h baseline on the same ${all.n} tickets` : ""}
        />
        <Tile
          label="Projected reduction range"
          value={all ? `${all.reduction_pct_30}–${all.reduction_pct_70}%` : "—"}
          sub={all ? `${all.eligible} of ${all.n} tickets eligible (true duplicate, High/Medium)` : ""}
        />
        <Tile
          label="Time to recommendation (measured)"
          value={data.live?.median_latency_ms !== undefined ? `${data.live.median_latency_ms} ms` : evalSum?.latency_ms_median ? `${evalSum.latency_ms_median} ms` : "—"}
          sub={data.live?.analyses ? `median over ${data.live.analyses} live analyses` : "median on the test split"}
        />
      </div>

      <Section
        title="MTTR by category: baseline vs projected assisted"
        right={
          <div className="flex items-center gap-2">
            <span className="text-xs text-slate-500">Diagnosis-time reduction</span>
            {[30, 50, 70].map((r) => (
              <button
                key={r}
                onClick={() => setReduction(r)}
                className={`rounded-md px-2 py-0.5 text-xs font-medium ${reduction === r ? "bg-slate-900 text-white" : "bg-slate-100 text-slate-700"}`}
              >
                {r}%
              </button>
            ))}
            <button className="ml-2 text-xs text-blue-700 underline" onClick={() => setTable((t) => !t)}>
              {table ? "Chart" : "Table"}
            </button>
          </div>
        }
      >
        {!proj ? (
          <p className="text-sm text-slate-500">{data.projection_note}</p>
        ) : table ? (
          <table className="w-full text-sm">
            <thead>
              <tr className="text-left">
                <th className="label py-1">Category</th>
                <th className="label py-1 text-right">Tickets</th>
                <th className="label py-1 text-right">Eligible</th>
                <th className="label py-1 text-right">Baseline (h)</th>
                <th className="label py-1 text-right">Assisted @ {reduction}% (h)</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.category} className="border-t border-slate-100">
                  <td className="py-1.5">{r.category}</td>
                  <td className="mono py-1.5 text-right">{r.n}</td>
                  <td className="mono py-1.5 text-right">{r.eligible}</td>
                  <td className="mono py-1.5 text-right">{r.baseline.toFixed(1)}</td>
                  <td className="mono py-1.5 text-right">{r.assisted.toFixed(1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : (
          <div className="h-80">
            <ResponsiveContainer>
              <BarChart data={rows} layout="vertical" margin={{ left: 8, right: 24, top: 4, bottom: 4 }} barGap={2} barCategoryGap="28%">
                <CartesianGrid horizontal={false} stroke="#eef0f3" />
                <XAxis type="number" tick={AXIS} axisLine={false} tickLine={false} unit=" h" />
                <YAxis type="category" dataKey="category" width={150} tick={AXIS} axisLine={false} tickLine={false} />
                <Tooltip content={<TooltipBox />} cursor={{ fill: "#f1f5f9" }} />
                <Legend iconType="square" iconSize={9} formatter={legendText} wrapperStyle={{ fontSize: 12 }} verticalAlign="top" align="left" height={28} />
                <Bar dataKey="baseline" name="Baseline (test tickets)" fill={BLUE} radius={[0, 4, 4, 0]} barSize={9} isAnimationActive={false} />
                <Bar dataKey="assisted" name={`Assisted, projected @ ${reduction}%`} fill={ORANGE} radius={[0, 4, 4, 0]} barSize={9} isAnimationActive={false} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        )}
        <p className="mt-2 text-xs text-slate-500">
          Projection, not a measurement. Assumes diagnosis is {Math.round((proj?.assumptions?.diagnosis_share || 0.4) * 100)}% of handling
          time and cuts it only for test tickets whose top match is a true duplicate with High or Medium confidence. Synthetic data.
        </p>
      </Section>

      {confRows && (
        <Section title="Confidence by ticket type (test split + 20 out-of-scope tickets)">
          <div className="h-56">
            <ResponsiveContainer>
              <BarChart data={confRows} layout="vertical" margin={{ left: 8, right: 24, top: 4, bottom: 4 }} barCategoryGap="30%">
                <XAxis type="number" domain={[0, 100]} tick={AXIS} axisLine={false} tickLine={false} unit="%" />
                <YAxis type="category" dataKey="type" width={170} tick={AXIS} axisLine={false} tickLine={false} />
                <Tooltip content={<TooltipBox unit="%" />} cursor={{ fill: "#f1f5f9" }} />
                <Legend iconType="square" iconSize={9} formatter={legendText} wrapperStyle={{ fontSize: 12 }} verticalAlign="top" align="left" height={28} />
                {["High", "Medium", "Low"].map((k) => (
                  <Bar key={k} dataKey={k} name={k} stackId="c" fill={STATUS[k]} stroke="#ffffff" strokeWidth={2} barSize={14} isAnimationActive={false} />
                ))}
              </BarChart>
            </ResponsiveContainer>
          </div>
          <p className="mt-1 text-xs text-slate-500">
            Tickets with no true duplicate (hard negatives, vague requests, out-of-scope) should land in Low and escalate. Counts:{" "}
            {confRows.map((r) => `${r.type} n=${r.n}`).join(" · ")}
          </p>
        </Section>
      )}

      <Section
        title="Recent analyses (audit trail)"
        right={
          <a className="btn-ghost py-1 text-xs" href={api.auditExportUrl()}>
            Export audit CSV
          </a>
        }
      >
        {recent.length === 0 ? (
          <p className="text-sm text-slate-500">No analyses yet. Analyze a ticket to start the audit trail.</p>
        ) : (
          <table className="w-full text-sm">
            <tbody>
              {recent.map((a) => (
                <tr key={a.analysis_id} className="border-t border-slate-100">
                  <td className="mono py-1.5 pr-2 text-xs text-slate-500">{a.ticket_id}</td>
                  <td className="py-1.5 pr-2">{a.title}</td>
                  <td className="py-1.5 pr-2">
                    <ConfidenceBadge level={a.confidence} size="sm" />
                  </td>
                  <td className="py-1.5 pr-2 text-xs text-slate-500">{a.generator}</td>
                  <td className="py-1.5 pr-2 text-xs text-slate-500">
                    {Object.entries(a.feedback || {})
                      .map(([k, v]) => `${v} ${k}`)
                      .join(", ") || "no feedback"}
                  </td>
                  <td className="py-1.5 text-right text-xs whitespace-nowrap text-slate-500">{fmtDateTime(a.created_at)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </Section>
    </div>
  );
}
