"""Starts the demo and opens the browser when the page is ready. With --no-browser it only starts the server."""
import json
import os
import runpy
import socket
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path



def free_port():
    """An older window of the demo may still be open; then the next port is used, so the browser never shows the old one."""
    for port in range(8501, 8521):
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise SystemExit("No free port between 8501 and 8520. Close the other demo windows.")


PORT = free_port()
URL = f"http://localhost:{PORT}"
print(f"Starting the Traffic Sign Robustness Studio on {URL}. The browser opens by itself.", flush=True)
if PORT != 8501:
    print("Another demo window is still open. You can close it.", flush=True)

from studio import config, engine, files


def disable_page_translation():
    """Browser translation garbles technical words and leaves stale text behind, because it replaces text
    that Streamlit updates later. The mark must be in the first HTML the browser gets, so it goes into the
    index.html of this demo's own virtual environment (and again after a reinstall)."""
    import streamlit

    index = Path(streamlit.__file__).parent / "static" / "index.html"
    if sys.prefix == sys.base_prefix:
        print("Note: no virtual environment is active, so browser translation was not switched off.")
        return
    html = index.read_text("utf-8")
    if 'content="notranslate"' in html:
        return
    marked = html.replace('<html lang="en">', '<html lang="en" translate="no" class="notranslate">', 1)
    marked = marked.replace("<head>", '<head>\n    <meta name="google" content="notranslate" />', 1)
    if marked.count("notranslate") != 2:
        print("Note: Streamlit's index.html has changed, so browser translation was not switched off.")
        return
    index.write_text(marked, "utf-8", newline="\n")


def open_browser():
    """Waits until the server answers and the first models are loaded, so the page appears complete."""
    if not files.missing_assets():
        engine.get_models(config.DEFAULT_ARCHITECTURE)
    for _ in range(300):
        try:
            urllib.request.urlopen(f"{URL}/_stcore/health", timeout=1).close()
            break
        except OSError:
            time.sleep(0.2)
    webbrowser.open(URL)


def prepared_cases():
    """Everything the guided demo and the scenarios show, so these screens appear without waiting."""
    from studio.tab_guided import ARCHITECTURE, STEPS

    cases = [(ARCHITECTURE, *step[3]) for step in STEPS if step[3]]
    data = json.loads(config.SCENARIOS_JSON.read_text("utf-8"))
    cases += [(data["architecture"], scenario["base_index"], case["corruption"], case["severity"])
              for scenario in data["scenarios"] for case in scenario["cases"]]
    return [(*case[:3], case[3] or 1) for case in cases]


if not files.missing_assets():
    engine.preload(prepared_cases())
disable_page_translation()
if "--no-browser" in sys.argv:
    sys.argv.remove("--no-browser")
else:
    threading.Thread(target=open_browser, daemon=True).start()

os.chdir(config.STUDIO_DIR)  # Streamlit reads .streamlit/config.toml from here
sys.argv = ["streamlit", "run", str(config.STUDIO_DIR / "app.py"), "--server.headless", "true",
            "--server.port", str(PORT), *sys.argv[1:]]
runpy.run_module("streamlit", run_name="__main__")
