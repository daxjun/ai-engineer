import { Section } from "./ui";

export default function SummaryPanel({ summary }) {
  return (
    <Section
      title="Summary"
      right={
        <span className="text-[11px] text-slate-500">
          {summary.generator === "llm" ? "LLM summary" : "Extractive fallback (title + first two sentences)"}
        </span>
      }
    >
      <p className="font-medium leading-snug">{summary.short}</p>
      <p className="mt-2 text-sm leading-relaxed text-slate-600">{summary.long}</p>
    </Section>
  );
}
