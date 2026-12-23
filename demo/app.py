"""Traffic Sign Robustness Studio. Start it with run_studio.py."""
from studio import engine  # noqa: F401  must come first: hides the GPU before torch is imported

import streamlit as st

from studio import config, files, shared, tab_guided, tab_results, tab_scenarios, tab_studio

TABS = {"Studio": tab_studio.show, "Guided demo": tab_guided.show, "Scenarios": tab_scenarios.show,
        "Results": tab_results.show}

st.set_page_config(page_title="Traffic Sign Robustness Studio", page_icon=str(config.STUDIO_DIR / "studio" / "icon.png"),
                   layout="wide")
shared.page_style()
st.html(  # the page text never changes, so the opening plays once per page load
    '<div class="intro"><div class="octagon"><div>STOP</div></div><div class="haze"></div>'
    '<div><h1>Traffic Sign Robustness Studio</h1><p>How training strategies cope with corrupted traffic signs</p></div>'
    '<div class="lamps"><i style="--order:0;--lamp:#ff4338"></i><i style="--order:1;--lamp:#ffc02e"></i>'
    '<i style="--order:2;--lamp:#22e584"></i></div></div>'
    '<div class="wide"><div class="masthead"><p class="title">Traffic Sign Robustness Studio</p>'
    '<p class="sub">Three training strategies compared on the same corrupted traffic sign </p>'
    '<div class="chips"><span>43 sign classes</span><span>3 architectures</span><span>45 trained models</span></div></div></div>'
)
missing = files.missing_assets()
if missing:
    st.error("Some files are missing. Run tools/prepare_assets.py first (see README.md).")
    st.code("\n".join(missing))
    st.stop()
for tab, show in zip(st.tabs(list(TABS), key="tab", on_change="rerun"), TABS.values()):
    if tab.open:  # only the selected tab runs
        with tab:
            show()
