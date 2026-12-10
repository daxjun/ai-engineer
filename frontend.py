import os
import requests
import streamlit as st

API = os.environ.get("TICKET_API_URL", "http://127.0.0.1:8000")
st.set_page_config(page_title="IT analyst desk", layout="wide")


def call(method, path, **kwargs):
    try:
        response = requests.request(method, API + path, timeout=10, **kwargs)
        response.raise_for_status()
        return response
    except requests.HTTPError as exc:
        st.error(f"Request failed ({exc.response.status_code}): {exc.response.text}")
    except requests.RequestException:
        st.error("The local API is unavailable. Start the backend and retry.")
    st.stop()


st.sidebar.title("IT analyst desk")
view = st.sidebar.radio("Workspace", ["Ticket intake", "Review queue", "Historical cases", "Resolution metrics"])
if view == "Ticket intake":
    st.title("Analyze an incident")
    services = call("GET","/services").json()
    with st.form("intake"):
        service = st.selectbox("Affected service",services)
        title = st.text_input("Ticket title",max_chars=200)
        description = st.text_area("Symptoms and affected scope",max_chars=5000)
        submitted = st.form_submit_button("Analyze ticket",type="primary")
    if submitted:
        if title.strip():
            result = call("POST","/analyze",json=dict(service=service,title=title,description=description)).json()
            st.session_state.active = result["analysis_id"]
        else:
            st.warning("Enter a ticket title.")
elif view == "Review queue":
    st.title("Review queue")
    rows = call("GET","/analyses").json()
    if not rows:
        st.info("Submit a ticket to start the review queue.")
        st.stop()
    options = {r["id"]:f'#{r["id"]} · {r["service"]} · {r["title"]}' for r in rows}
    st.session_state.active = st.selectbox("Open analysis",list(options),format_func=options.get)
elif view == "Historical cases":
    st.title("Historical cases")
    history = call("GET","/tickets").json()
    cols = st.columns(4)
    filters = {key:col.selectbox(key.capitalize(),[""]+sorted({r[key] for r in history}))
               for key,col in zip(("service","category","environment","status"),cols)}
    filters["q"] = st.text_input("Search case ID, title or symptoms")
    for row in call("GET","/tickets",params=filters).json():
        with st.expander(f'{row["id"]} · {row["title"]}'):
            st.write(row["description"])
            st.write(row["resolution"])
    st.stop()
else:
    st.title("Resolution metrics")
    metrics = call("GET","/mttr").json()
    for col,(key,label) in zip(st.columns(2),[("synthetic_history","Synthetic historical baseline"),("assisted","Resolved assisted tickets")]):
        m = metrics[key]
        col.metric(label,"—" if m["mean_minutes"] is None else f'{m["mean_minutes"]:.2f} min')
        col.caption(f'{m["count"]} resolved tickets')
    st.caption("Intake time starts the assisted clock unless an earlier creation time is supplied through the API. Demo times cannot establish operational savings.")
    st.dataframe([{"Category":category,"Historical minutes":cohorts["history"]["mean_minutes"],
                   "Assisted minutes":cohorts["assisted"]["mean_minutes"],"Assisted cases":cohorts["assisted"]["count"]}
                  for category,cohorts in metrics["categories"].items()],hide_index=True)
    st.download_button("Export audit CSV",call("GET","/audit/export").content,"ticket-audit.csv","text/csv")
    st.stop()

if "active" in st.session_state:
    ident = st.session_state.active
    row = call("GET",f"/analyses/{ident}").json()
    result = row["result"]
    st.subheader(f'Review #{ident} · {row["title"]}')
    st.write(row["description"])
    left,right = st.columns(2)
    with left:
        st.write("**Recommendation**")
        if "confidence" in result:
            st.caption("Model confidence: "+result["confidence"])
            if result.get("banner"):
                st.info(result["banner"])
        if result["action"] == "recommend":
            st.caption(" / ".join(result["classification"].values()))
            if result.get("steps"):
                for step in result["steps"]:
                    st.write(step["text"])
                    st.caption(f'{step["source_id"]} · {step["excerpt"]} · {step["why"]}')
            else:
                st.write(result["resolution"])
                st.caption("Source "+result["source"])
        else:
            st.warning(result["question"])
    with right:
        st.write("**Ranked evidence**")
        if not result["matches"]:
            st.caption("No matching case found.")
        for match in result["matches"]:
            st.write(f'{match["id"]} · similarity {match["score"]:.3f}')
            st.write(match["excerpt"])
            st.caption(match.get("match_reason") or "Shared terms: "+", ".join(match.get("shared_terms",[])))
    with st.form(f"feedback-{ident}",clear_on_submit=True):
        target = st.selectbox("Review target",["recommendation"]+[m["id"] for m in result["matches"]])
        decision = st.radio("Verdict",["Useful","Incorrect","Unresolved"],horizontal=True,index=None)
        notes = st.text_input("Review notes",max_chars=2000)
        if st.form_submit_button("Record feedback"):
            if decision:
                call("POST","/feedback",json=dict(analysis_id=ident,target=target,decision=decision,notes=notes))
                st.rerun()
            st.warning("Select a verdict.")
    if row["feedback"]:
        st.dataframe(row["feedback"],hide_index=True)
    if row["resolved"]:
        st.caption("Resolution recorded at "+row["resolved"])
    elif row["created"] and st.button("Record actual resolution now"):
        call("POST",f"/analyses/{ident}/resolve")
        st.rerun()
