import { useState } from "react";
import { ConfidenceBadge, FeedbackButtons, SourceLink } from "./ui";

function Steps({ steps, onOpen }) {
  return (
    <ol className="space-y-3">
      {steps.map((s, i) => (
        <li key={`${s.source_id}-${i}`} className="grid grid-cols-[24px_1fr] gap-2">
          <span className="mt-0.5 flex h-6 w-6 items-center justify-center rounded-full bg-slate-900 text-xs font-semibold text-white">{i + 1}</span>
          <div>
            <div className="flex flex-wrap items-start justify-between gap-2">
              <p className="text-sm font-medium leading-snug">{s.text}</p>
              <SourceLink id={s.source_id} onOpen={onOpen} />
            </div>
            {s.excerpt && s.excerpt !== s.text && (
              <blockquote className="mt-1 border-l-2 border-slate-300 pl-2 text-xs text-slate-600 italic">“{s.excerpt}”</blockquote>
            )}
            <p className="mt-0.5 text-xs text-slate-500">Why: {s.why}</p>
          </div>
        </li>
      ))}
    </ol>
  );
}

export default function Recommendation({ analysis, onOpen }) {
  const r = analysis.recommendation;
  const [active, setActive] = useState(0);
  const isLow = r.overall_confidence === "Low";
  const [showLeads, setShowLeads] = useState(false);
  const paths = r.paths?.length ? r.paths : r.steps?.length ? [{ title: "Recommended steps", steps: r.steps, support: [] }] : [];
  const path = paths[Math.min(active, paths.length - 1)];

  return (
    <section className="card overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 px-4 py-3">
        <div className="flex items-center gap-3">
          <h2 className="font-semibold">Recommended resolution</h2>
          <ConfidenceBadge level={r.overall_confidence} />
        </div>
        <span className="text-[11px] text-slate-500">
          {r.generator === "llm"
            ? "LLM, every step post-checked against retrieved sources"
            : "Extractive fallback: recorded fixes shown verbatim, each cited"}
        </span>
      </div>

      {r.human_review_required && (
        <div className="flex items-center gap-2 border-b border-red-200 bg-red-50 px-4 py-2 text-sm font-medium text-red-800">
          <span aria-hidden>⚠</span> P1 ticket: a human must review this before anything is applied.
        </div>
      )}

      {r.overall_confidence === "Low" && r.fallback && (
        <div className="border-b border-orange-200 bg-orange-50 px-4 py-3">
          <p className="text-sm font-semibold text-orange-900">
            <span aria-hidden>↗</span> Escalate to {r.fallback.to}
          </p>
          <div className="mt-1.5 flex flex-wrap items-center gap-1.5 text-xs text-orange-900">
            Ask the user for:
            {r.fallback.ask_for.map((a) => (
              <span key={a} className="rounded-md bg-white px-1.5 py-0.5 ring-1 ring-orange-200">
                {a}
              </span>
            ))}
          </div>
        </div>
      )}
      {r.overall_confidence === "Medium" && (
        <div className="border-b border-amber-200 bg-amber-50 px-4 py-2 text-sm text-amber-900">
          <span aria-hidden>◐</span> Verify before applying.
        </div>
      )}

      <div className="px-4 py-3">
        <p className="text-xs text-slate-500">
          <span className="font-medium text-slate-700">Confidence signals:</span> {r.reasons?.join("; ")}
          {r.dropped_steps > 0 && ` · ${r.dropped_steps} uncited step(s) dropped by the citation check`}
        </p>

        {isLow && paths.length > 0 && !showLeads ? (
          <button className="mt-3 text-sm text-blue-700 underline" onClick={() => setShowLeads(true)}>
            Show {paths.length} unverified lead{paths.length > 1 ? "s" : ""} from similar tickets
          </button>
        ) : paths.length === 0 ? (
          <p className="mt-3 text-sm text-slate-600">
            No resolved ticket or KB article supports a recommendation. Follow the escalation path above.
          </p>
        ) : (
          <>
            {paths.length > 1 && (
              <div className="mt-3 flex flex-wrap gap-1">
                {paths.map((p, i) => (
                  <button
                    key={p.title + i}
                    onClick={() => setActive(i)}
                    className={`rounded-md px-2.5 py-1 text-xs font-medium ${
                      i === active ? "bg-slate-900 text-white" : "bg-slate-100 text-slate-700 hover:bg-slate-200"
                    }`}
                  >
                    {i === 0 ? "Most likely" : `Alternative ${i}`}
                  </button>
                ))}
              </div>
            )}
            <div className="mt-3">
              {isLow && (
                <p className="mb-2 text-xs text-orange-800">
                  Unverified leads: confidence is Low, so these are context for the L2 engineer, not steps to apply.
                </p>
              )}
              <div className="mb-2 flex flex-wrap items-center gap-2">
                <h3 className="text-sm font-semibold">{path.title}</h3>
                {path.support?.length > 0 && (
                  <span className="text-xs text-slate-500">backed by {path.support.join(", ")}</span>
                )}
              </div>
              <Steps steps={path.steps} onOpen={onOpen} />
            </div>
          </>
        )}
      </div>
      <div className="flex items-center justify-between border-t border-slate-100 bg-slate-50 px-4 py-2">
        <span className="text-xs text-slate-500">Was this recommendation right?</span>
        <FeedbackButtons analysisId={analysis.analysis_id} targetType="recommendation" targetId={`path-${active}`} />
      </div>
    </section>
  );
}
