"""Exercise Streamlit, FastAPI, the trained team model, and isolated SQLite storage."""
import os
from pathlib import Path
import socket
import tempfile
import threading
import time
from unittest.mock import patch

import requests
import uvicorn
from streamlit.testing.v1 import AppTest

import api


def test_workflow():
    with tempfile.TemporaryDirectory() as directory, socket.socket() as listener:
        listener.bind(("127.0.0.1",0))
        base = f"http://127.0.0.1:{listener.getsockname()[1]}"
        server = uvicorn.Server(uvicorn.Config(api.app,log_level="error"))
        with patch.object(api,"DB",Path(directory)/"test.sqlite3"), patch.dict(os.environ,{"TICKET_API_URL":base}):
            thread = threading.Thread(target=server.run,kwargs={"sockets":[listener]},daemon=True)
            thread.start()
            try:
                for _ in range(300):
                    if server.started:
                        break
                    time.sleep(.1)
                assert server.started
                ui = AppTest.from_file("frontend.py",default_timeout=60).run()
                ui.selectbox[0].select("Azure AD")
                ui.text_input[0].input("SAP Fiori SSO login failing after password reset")
                ui.text_area[0].input("Azure AD sign-in shows aadsts50173 after a password reset.")
                ui.button[0].click().run()
                assert not ui.exception
                ident = ui.session_state.active
                endpoint = f"{base}/analyses/{ident}"
                result = requests.get(endpoint).json()["result"]
                assert result["matches"] and result["model_versions"]["reranker"] == "feature-lr"
                assert result["action"] == "recommend" and all(s["source_id"] for s in result["steps"])
                ui.radio[0].set_value("Useful")
                ui.button[1].click().run()
                assert requests.get(endpoint).json()["feedback"][0]["decision"] == "Useful"
                assert requests.post(endpoint+"/resolve").ok
                assert requests.get(base+"/mttr").json()["assisted"]["count"] == 1
                assert "Useful" in requests.get(base+"/audit/export").text
                vague = requests.post(base+"/analyze",json={"service":"VPN","title":"Nothing works",
                                                            "description":"Please help me."}).json()
                assert vague["action"] == "clarify"
                print(result["classification"], result["confidence"],result["source"], result["model_versions"])
            finally:
                server.should_exit = True
                thread.join()


if __name__ == "__main__":
    test_workflow()
