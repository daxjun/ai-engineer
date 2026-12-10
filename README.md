# Integrated IT Ticket Assistant

Run from the project root in PowerShell:

```powershell
.\.venv\Scripts\python.exe run_app.py
```

Open http://127.0.0.1:8510 for Streamlit or http://127.0.0.1:8010/docs for the FastAPI contract. Ctrl+C in the launcher terminal stops both services. These ports distinguish this app from earlier demo sessions.

For a fresh checkout, create the environment and build the model artifacts once:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:PYTHONUTF8="1"
$env:OPENBLAS_NUM_THREADS="1"
.\.venv\Scripts\python.exe team_engine.py
```

Streamlit calls the root FastAPI backend. Its adapter loads the classifier, hybrid BM25/LSA index, and trained feature reranker from team-model/artifacts. The team pipeline redacts inputs, classifies the ticket, retrieves evidence, and produces cited extractive recommendations or a clarification. The default local configuration requires no API keys. Historical search and baseline metrics use resolved train/validation cases. Review snapshots, feedback, and actual resolution times are saved in analyst.sqlite3. Old snapshots remain readable. Synthetic timings do not establish operational MTTR savings.
