# frontend/ (member 5)

The analyst UI: React 18 + Vite + Tailwind + Recharts, one page with four tabs (Queue, Analyze, Search, MTTR). You also own the integration: `run.py`, the top-level README and `docs/`.

## You own

| File | What it is |
|---|---|
| `src/App.jsx` | tabs, role switch, Analyze layout, Search tab |
| `src/api.js` | every call to the backend; mock mode switch |
| `src/components/` | `TicketQueue`, `TicketForm`, `Recommendation`, `SimilarTickets`, `SummaryPanel`, `ClassificationCard`, `Filters`, `MttrChart`, `ui.jsx` |
| `src/mock/analysis.json` | a real `/analyze` response, re-recorded by `python run.py fixtures` |
| `.env.mock` | turns on mock mode (`vite --mode mock`), with no shell-specific syntax |
| `../run.py`, `../README.md`, `../docs/` | integration and documentation |

## Your contract

The UI reads the API's `Analysis` JSON (`core/schemas.py`) and the routes listed in the top-level README. `src/mock/analysis.json` is always a valid example of it.

## Work on it alone

```
python run.py mock          # UI on mock data, no backend at all
python run.py dev --stub    # UI + API on fixtures (all routes work, no models)
python run.py dev           # UI + API on the real models
python run.py frontend      # production build: catches compile errors before you merge
```

Plain `npm run dev`, `npm run mock` and `npm run build` inside `frontend/` work too, in any shell.

## Ideas

- Show the evidence excerpt next to each step on hover; add keyboard shortcuts for the feedback buttons.
- A feedback-driven view: which matches analysts marked incorrect, per category.
