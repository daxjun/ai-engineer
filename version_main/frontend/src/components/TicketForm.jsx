import { useEffect, useState } from "react";

// Three demo tickets that match the worked examples: a clean duplicate, a paraphrase, and a vague one.
const EXAMPLES = [
  {
    label: "SSO error after password reset",
    title: "Can't sign in to SAP after password change",
    description:
      "Hi team,\nsince I changed my password this morning SAP keeps showing AADSTS50173. Other apps work fine, only SAP. I'm blocked from approving invoices today.\nThanks,\nPriya",
  },
  {
    label: "Paraphrased BitLocker prompt",
    title: "laptop wants a 48 digit code before Windows",
    description: "My notebook asks for a long recovery code before Windows starts, ever since last night's firmware patch.",
  },
  {
    label: "Vague ticket",
    title: "nothing works since morning",
    description: "my computer is not ok, nothing opens since this morning. please help asap",
  },
];

export default function TicketForm({ initial, onSubmit, loading }) {
  const [form, setForm] = useState({ title: "", description: "", application: "", environment: "" });

  useEffect(() => {
    if (initial) {
      setForm({ title: initial.title || "", description: initial.description || "", application: "", environment: "", ticket_id: initial.ticket_id });
    }
  }, [initial]);

  const set = (k) => (e) => setForm((f) => ({ ...f, [k]: e.target.value }));
  const submit = (e) => {
    e.preventDefault();
    const payload = { title: form.title, description: form.description };
    if (form.ticket_id) payload.ticket_id = form.ticket_id;
    if (form.application) payload.application = form.application;
    if (form.environment) payload.environment = form.environment;
    onSubmit(payload);
  };

  return (
    <form onSubmit={submit} className="card space-y-3 p-4">
      <div className="flex items-center justify-between">
        <h2 className="font-semibold">New ticket</h2>
        <select
          className="rounded-md border border-slate-200 px-2 py-1 text-xs text-slate-600"
          value=""
          onChange={(e) => {
            const ex = EXAMPLES[Number(e.target.value)];
            if (ex) setForm({ title: ex.title, description: ex.description, application: "", environment: "" });
          }}
        >
          <option value="">Load an example…</option>
          {EXAMPLES.map((ex, i) => (
            <option key={ex.label} value={i}>
              {ex.label}
            </option>
          ))}
        </select>
      </div>
      {form.ticket_id && <p className="mono text-xs text-slate-500">From queue: {form.ticket_id}</p>}
      <label className="block">
        <span className="label">Title</span>
        <input className="input mt-1" value={form.title} onChange={set("title")} required minLength={3} />
      </label>
      <label className="block">
        <span className="label">Description</span>
        <textarea className="input mt-1 h-44 resize-y" value={form.description} onChange={set("description")} required minLength={3} />
      </label>
      <div className="grid grid-cols-2 gap-2">
        <label className="block">
          <span className="label">Application (optional)</span>
          <input className="input mt-1" value={form.application} onChange={set("application")} placeholder="e.g. SAP" />
        </label>
        <label className="block">
          <span className="label">Environment</span>
          <select className="input mt-1" value={form.environment} onChange={set("environment")}>
            <option value="">Not stated</option>
            <option>Prod</option>
            <option>UAT</option>
            <option>Dev</option>
          </select>
        </label>
      </div>
      <button className="btn-primary w-full" disabled={loading || form.title.length < 3 || form.description.length < 3}>
        {loading ? "Analyzing…" : "Analyze ticket"}
      </button>
      <p className="text-[11px] leading-snug text-slate-500">
        PII (emails, IPs, phone numbers, employee IDs) is redacted before anything is indexed, stored or sent to an LLM.
        Analyze and recommend only: nothing is closed or changed automatically.
      </p>
    </form>
  );
}
