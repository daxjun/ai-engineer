import { Chip, PriorityBadge, ProbBar, Section } from "./ui";

function Row({ name, field, badge }) {
  const alts = (field.alternatives || []).map(([l, p]) => `${l}: ${Math.round(p * 100)}%`).join("\n");
  return (
    <div className="grid grid-cols-[92px_1fr] items-center gap-2 py-1.5" title={`Calibrated probabilities\n${alts}`}>
      <span className="label">{name}</span>
      <div>
        <div className="mb-1 flex items-center gap-2 text-sm font-medium">{badge || field.label}</div>
        <ProbBar value={field.confidence} />
      </div>
    </div>
  );
}

export default function ClassificationCard({ classification }) {
  const c = classification;
  const so = c.second_opinion;
  const disagrees = so && so.category !== c.category.label;
  return (
    <Section title="Classification" right={<span className="text-[11px] text-slate-500">calibrated TF-IDF + LR</span>}>
      <Row name="Category" field={c.category} />
      <Row name="Subcategory" field={c.subcategory} />
      <Row name="Priority" field={c.priority} badge={<PriorityBadge p={c.priority.label} />} />
      {c.top_terms?.length > 0 && (
        <div className="mt-2 flex flex-wrap items-center gap-1">
          <span className="label mr-1">Why</span>
          {c.top_terms.map((t) => (
            <Chip key={t} className="mono">
              {t}
            </Chip>
          ))}
        </div>
      )}
      {so && (
        <p className={`mt-2 text-xs ${disagrees ? "text-orange-700" : "text-slate-500"}`}>
          Second opinion ({so.source === "llm" ? "LLM" : "top retrieved tickets"}): {so.category}
          {disagrees ? " — disagrees, so confidence is Low" : " — agrees"}
        </p>
      )}
    </Section>
  );
}
