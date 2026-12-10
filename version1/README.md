# TicketLens: Intelligent IT Ticket Analysis & Resolution Assistant

HCLTech Future Ready AI Engineer Hackathon, Use case 1 (Enterprise IT / Service Management)

TicketLens reads an incoming IT ticket and does four things. It **classifies** the ticket (category, subcategory and priority, each with a confidence score). It **finds similar and duplicate historical tickets**. It **recommends resolution paths backed by evidence**, citing the source tickets and approved KB articles. When the evidence is weak or contradictory, it **holds back the recommendation and escalates or asks the requester for more detail**. Every analysis, piece of feedback and resolution timestamp goes into an audit log, so **MTTR with the assistant can be compared against a manual baseline**.

It runs on CPU only, with no GPU or paid API. One process, about 1 second to start, about 20 ms per analysis.

---

## 1. Quick start

```bash
pip install -r requirements.txt
python data/generate_data.py          # synthetic dataset (already included, re-run to regenerate)
python scripts/evaluate.py            # -> reports/EVALUATION.md + reports/eval_results.json
python scripts/make_examples.py       # -> reports/WORKED_EXAMPLES.md
uvicorn app.main:app --port 8000      # open http://localhost:8000   (API docs: /docs)
python -m pytest -q                   # 7 smoke tests
```

The GenAI layer is optional. Set `ANTHROPIC_API_KEY` or `OPENAI_API_KEY`, and optionally `LLM_MODEL`, to get an analyst note that is grounded and cites its sources. If the model cites anything that isn't in the retrieved evidence, the note is rejected and the deterministic recommendation is shown.

## 2. Architecture

```mermaid
flowchart LR
  A[Analyst UI / REST API] --> B[Ingest & guardrails<br/>PII redaction · RBAC]
  B --> C[Classifier<br/>TF-IDF word+char → LogReg<br/>+ ITIL impact×urgency policy]
  B --> D[Hybrid retriever<br/>LSA semantic + TF-IDF lexical<br/>+ metadata + BM25 re-rank<br/>+ filters + feedback weights]
  C --> D
  D --> E[Duplicate detector<br/>DUPLICATE · RECURRING · RELATED · WEAK]
  D --> F[Resolution recommender<br/>cluster fixes of resolved tickets<br/>link approved KB · evidence + reasons]
  E --> F
  C --> G[Confidence gate<br/>HIGH → recommend · MEDIUM → review<br/>LOW → escalate / clarify]
  F --> G
  G --> H[(SQLite audit · feedback · MTTR timestamps)]
  H -. analyst feedback re-weights evidence .-> D
  F -. optional .-> L[LLM note<br/>citation-checked]
```

| Step | Module | Requirement |
|---|---|---|
| PII redaction (email, phone, IP, employee id, secrets) at ingestion, so nothing downstream ever sees raw PII | `app/redact.py` | Scope: sensitive content |
| Role-based access: confidential (HR/Payroll) tickets are excluded from retrieval, search, ticket view and evidence for L1 | `app/retriever.py`, `app/main.py` | Scope: access restrictions |
| Hierarchical classifier: subcategory model, with category = sum of its subcategories' probabilities so the result always fits the taxonomy. Explanation = top contributing n-grams | `app/classifier.py` | FR-01 |
| Priority: an explicit ITIL impact × urgency × environment policy when the ticket states its impact, otherwise the ML model. A rationale is always shown | `app/priority.py` | FR-01 |
| Hybrid retrieval: `0.45·LSA + 0.35·TF-IDF + 0.20·metadata` (service/env/category), with BM25 used only to re-rank. Filters: application, category, status, group, environment, priority, date | `app/retriever.py` | FR-02, FR-07 |
| Match labels: **DUPLICATE** (same service, within 48h, score ≥ 0.62, so likely the same live incident: link it instead of working it separately), **RECURRING** (≥ 0.80, a problem-management candidate), RELATED, WEAK | `app/retriever.py` | FR-02 |
| Recommender: resolved tickets with useful notes are grouped by *what fixed them*, linked to the matching approved KB article, and merged when they point to the same fix. Paths are ranked by similarity × feedback weight | `app/recommender.py` | FR-03, FR-04 |
| Evidence: each path lists source ticket/KB id, symptom excerpt, fix excerpt, and the reason it matched (shared terms, same service/env, semantic match, time proximity, resolution time) | `app/recommender.py` | FR-04 |
| Confidence gate: `0.3·classification + 0.3·retrieval + 0.2·resolution agreement + 0.2·evidence consistency`, plus hard rules (insufficient detail, no evidence, conflicting categories, no path). LOW holds back the recommendation (shown as reference only), routes it to a group and suggests clarifying questions | `app/confidence.py` | FR-05 |
| Feedback (useful / incorrect / unresolved) on classifications, matches, evidence and paths. Verdicts on matches and evidence re-weight those tickets in future retrieval | `app/store.py` | FR-06 |
| Audit: input (redacted), prediction, evidence, recommendation, confidence, role, reviewer decision, path used and feedback. Exported as CSV/JSON | `app/store.py`, `/api/audit/export` | FR-08 |
| MTTR: `ticket_created_at`, `recommendation_at` and `resolved_at` for each analysis, plus the manual baseline from history and a replay simulation | `/api/metrics`, `scripts/evaluate.py` | FR-09 |

### API

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/analyze` | Full pipeline. Body: `title, description, service, environment, ticket_ref, created_at, filters`. Header `X-Role` |
| POST | `/api/feedback` | `analysis_id, target_type (match/evidence/recommendation/classification), target_id, verdict` |
| POST | `/api/resolve` | `analysis_id, decision (accepted/modified/rejected/escalated), path_used, notes`. Stamps the resolution time |
| GET | `/api/search` | `q` plus filters (`application, category, status, assignment_group, environment, priority, date_from, date_to`) |
| GET | `/api/tickets/{id}` | Ticket detail (RBAC enforced) |
| GET | `/api/audit`, `/api/audit/export?format=csv\|json` | Audit trail |
| GET | `/api/metrics` | Baseline MTTR, live MTTR, feedback stats, evaluation summary |

## 3. Results (held-out synthetic test set; full report in `reports/EVALUATION.md`)

| Dimension | Result |
|---|---|
| Classification | category **96.4%**, subcategory **96.9%** (macro-F1 0.965), priority **85.1%** (P1 recall 0.83) |
| Retrieval (same root cause) | hybrid P@5 0.935, MRR 0.974, on par with a strong BM25 baseline (0.944). Pure TF-IDF (0.899) and pure LSA (0.908) are worse |
| Duplicate detection | live-incident sibling in top 3: **0.786** hybrid vs 0.714 BM25. All 27 DUPLICATE labels were correct (same incident) |
| Resolution | top-1 path correct **95.4%**, correct path in top 3 98.5%, correct KB linked 94.8% |
| Calibration | top-1 correct: HIGH 98.8% · MEDIUM 92.3% · LOW 50% |
| Fallback | **14/15** adversarial tickets (vague, gibberish, out of scope, multi-issue) flagged LOW. 6.2% of normal tickets escalated. 1% "confidently wrong" |
| Traceability | 100% of paths have source ids, 100% of evidence items have a reason, 100% of classifications have explanation terms |
| MTTR (replay simulation) | 4.57h → **3.01h (−34%)**. Sensitivity: −20% to −48% depending on how much of handling time is diagnosis/search |
| Latency | 17 ms mean, 24 ms p95 per analysis on CPU |

The five worked examples (live-incident duplicate, the 'password' keyword trap, SSO/SAML, a multi-issue ticket held back as low confidence, a vague ticket sent back for clarification) are in `reports/WORKED_EXAMPLES.md`.

## 4. Data & key assumptions

- **All data is synthetic** (`data/generate_data.py`, seed 42), and **every label is generated by construction**: category, subcategory, priority, root cause, incident id and the adversarial type. The data covers 27 root causes in 7 categories and 24 subcategories, with 976 historical tickets, 27 approved KB articles, and 209 test tickets (194 labelled, 15 adversarial).
- Realistic noise is built in:
  - about 12% of closure notes are useless ("fixed"), and the recommender skips them;
  - about 11% of tickets are open or cancelled;
  - free text contains PII;
  - HR/Payroll tickets are confidential;
  - there are deliberate *keyword traps* ("password" shows up in reset, lockout and Outlook-prompt tickets; "certificate" in WiFi, SSO and SSL tickets);
  - there are 14 incident clusters, each with tickets raised within a few hours of each other.
- **Test tickets are made harder**: synonyms, typos, dropped sentences and terse wording, and 40% have no service. None of them is in the index. Retrieval weights were tuned on a paraphrased split of *historical* data (`scripts/tune_weights.py`), never on the test set.
- The priority policy (impact × urgency, −2 outside Production, +1 for a shared-service outage) stands for the organisation's own priority matrix. In a real deployment it would be replaced by the customer's ITIL matrix.
- MTTR simulation assumptions (in `scripts/evaluate.py`): a correct HIGH/MEDIUM recommendation removes the diagnosis/search share (40%) and adds 0.1h of review. A wrong one adds a 0.5h penalty. LOW confidence gives no benefit. The live app records real timestamps to replace this simulation in a pilot.
- RBAC is a demo header (`X-Role`: `L1_analyst`, `L2_analyst`, `admin`). Production would map it to SSO groups and ITSM ACLs.

## 5. Design trade-offs

| Choice | Why | Cost |
|---|---|---|
| Classical ML + LSA instead of a large embedding model or LLM in the critical path | Explainable (term contributions), deterministic, runs offline in ms, easy to audit, no data leaves the network | Handles paraphrase less well than sentence embeddings. `HybridIndex` is the single place to swap in e5/bge |
| Hybrid absolute score + BM25 used only for re-ranking | Thresholds (duplicate, evidence, confidence) need a 0–1 score that means the same thing for every query. BM25 is only comparable within one query | Slightly more tuning |
| Duplicate = similarity + same service + time window | Matches ITSM practice: a duplicate is the *same live issue*. Old near-identical tickets are RECURRING, which points to problem management | Needs a reliable `created_at` |
| Group resolutions by fix and link the KB, instead of returning the top-k tickets as they are | The analyst sees 1–3 distinct actions, each with its support and evidence, rather than 10 tickets that say the same thing | Clustering thresholds are heuristic |
| Confidence gate with hard rules on top of a weighted score | Weak or contradictory evidence can never come out as HIGH. Every flag explains itself | More conservative: 6% of normal tickets escalated |
| LLM optional and citation-checked | Meets "explainable and evidence-backed". GenAI only writes up evidence that was already retrieved | Without a key, the notes are templated |
| SQLite + one FastAPI process | Zero-ops for the hackathon, and the audit log is a single file | Single-node. Use Postgres + a vector DB at scale |

## 6. Known limitations & next steps

- Scores are optimistic because the data is template-based. The meaningful results are the *relative* comparisons and the fallback behaviour. Next: run on de-identified real ServiceNow/Jira exports.
- Resolution usefulness is measured with a root-cause proxy. The UI already collects real analyst verdicts, which can be fed back for a pilot.
- One multi-issue ticket ("everything slow…") still got MEDIUM. A multi-symptom detector is planned.
- Feedback re-weights retrieval but does not yet retrain the classifier. Next: periodic retraining with the corrected labels.
- Scope is analysis and recommendation only. There is no automatic closure or remediation, as required.

## 7. Repository layout

```
app/            FastAPI app, pipeline modules, static/index.html (analyst UI)
data/           generate_data.py, tickets.csv, test_tickets.csv, kb_articles.json, taxonomy.json
scripts/        evaluate.py, make_examples.py, tune_weights.py
reports/        EVALUATION.md, WORKED_EXAMPLES.md, eval_results.json
tests/          smoke tests (pytest)
```

## 8. 5-minute demo script

1. **Outlook password loop** sample: the classifier picks *Outlook Sync / Prompts*, not Password Reset, even though the ticket says "password". Point at the explanation terms, the redacted email, and the evidence with its "why".
2. **VPN outage** sample: DUPLICATE badges show it's a live incident. One fix path is backed by 8 tickets plus KB-3002. Mark a match 👍 and record the resolution.
3. **Payroll (confidential)**: as L1, confidential matches are hidden. Switch to L2 and they appear.
4. **Vague** and **Multiple issues**: LOW confidence. The recommendation is held back, with escalation routing and clarifying questions.
5. **MTTR & audit** tab: baseline vs assisted MTTR, retrieval vs BM25 baseline, the audit row you just created, and CSV export.
