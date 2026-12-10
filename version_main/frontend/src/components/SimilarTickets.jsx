import { Chip, FeedbackButtons, ProbBar, Section, SourceLink, fmtDate } from "./ui";

export default function SimilarTickets({ analysis, onOpen }) {
  const { similar_tickets: items, kb_articles: kbs, analysis_id } = analysis;
  return (
    <Section
      title={`Similar tickets (${items.length})`}
      right={<span className="text-[11px] text-slate-500">BM25 + dense → RRF → rerank; score is the rerank score</span>}
    >
      {items.length === 0 && <p className="text-sm text-slate-500">No similar tickets matched the filters.</p>}
      <div className="space-y-2">
        {items.map((s) => (
          <article key={s.id} className="rounded-lg border border-slate-200 p-3">
            <div className="flex flex-wrap items-center gap-2">
              <SourceLink id={s.id} onOpen={onOpen} />
              {s.is_duplicate && (
                <span className="rounded bg-blue-600 px-1.5 py-0.5 text-[11px] font-semibold text-white">likely duplicate</span>
              )}
              <Chip>{s.status}</Chip>
              {s.restricted && <Chip className="bg-slate-800 text-white">restricted</Chip>}
              <span className="ml-auto w-40">
                <ProbBar value={s.score} />
              </span>
            </div>
            <p className="mt-1.5 text-sm font-medium">{s.title}</p>
            <p className="mt-0.5 text-sm text-slate-600">{s.excerpt}</p>
            <div className="mt-2 flex flex-wrap items-center justify-between gap-2">
              <p className="text-xs text-slate-500">
                <span className="font-medium text-slate-700">Match:</span> {s.match_reason} · {s.category} / {s.subcategory} ·{" "}
                {s.affected_service} · {fmtDate(s.created_at)}
              </p>
              <FeedbackButtons analysisId={analysis_id} targetType="match" targetId={s.id} />
            </div>
          </article>
        ))}
      </div>
      {kbs?.length > 0 && (
        <div className="mt-4">
          <div className="label mb-2">Knowledge base</div>
          <div className="grid gap-2 md:grid-cols-2">
            {kbs.map((k) => (
              <div key={k.id} className="rounded-lg border border-slate-200 p-3">
                <div className="flex items-center gap-2">
                  <SourceLink id={k.id} onOpen={onOpen} />
                  <span className="mono ml-auto text-xs text-slate-500">{Math.round(k.score * 100)}% rel.</span>
                </div>
                <p className="mt-1.5 text-sm font-medium">{k.title}</p>
                <p className="mt-0.5 text-xs text-slate-500">{k.excerpt}</p>
              </div>
            ))}
          </div>
        </div>
      )}
    </Section>
  );
}
