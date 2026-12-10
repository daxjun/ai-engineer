const FIELDS = [
  ["application", "Application"],
  ["category", "Category"],
  ["status", "Status"],
  ["assignment_group", "Group"],
  ["environment", "Environment"],
];

// One row of controls above the results (FR-07).
export default function Filters({ value, facets, onChange }) {
  const set = (k) => (e) => onChange({ ...value, [k]: e.target.value });
  return (
    <div className="card flex flex-wrap items-end gap-2 p-3">
      <label className="min-w-56 flex-1">
        <span className="label">Search text</span>
        <input className="input mt-1" placeholder="error code, product, symptom…" value={value.q || ""} onChange={set("q")} />
      </label>
      {FIELDS.map(([k, label]) => (
        <label key={k} className="w-40">
          <span className="label">{label}</span>
          <select className="input mt-1" value={value[k] || ""} onChange={set(k)}>
            <option value="">Any</option>
            {(facets?.[k] || []).map((v) => (
              <option key={v}>{v}</option>
            ))}
          </select>
        </label>
      ))}
      <label className="w-36">
        <span className="label">From</span>
        <input type="date" className="input mt-1" value={value.date_from || ""} onChange={set("date_from")} />
      </label>
      <label className="w-36">
        <span className="label">To</span>
        <input type="date" className="input mt-1" value={value.date_to || ""} onChange={set("date_to")} />
      </label>
      <button className="btn-ghost" onClick={() => onChange({})}>
        Clear
      </button>
    </div>
  );
}
