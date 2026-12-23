"""Scenarios tab: prepared examples with stored model outputs (written by tools/find_scenarios.py)."""
import json

import streamlit as st

from . import config, engine
from .shared import comparison


@st.cache_data(show_spinner=False)
def load_scenarios(modified):  # the file's time stamp, so a new search is picked up
    return json.loads(config.SCENARIOS_JSON.read_text("utf-8"))


def case_name(case):
    return "Original image" if case["corruption"] is None else (
        f"{case['corruption'].replace('_', ' ').capitalize()}, severity {case['severity']}")


def show():
    data = load_scenarios(config.SCENARIOS_JSON.stat().st_mtime_ns)
    scenarios = {scenario["title"]: scenario for scenario in data["scenarios"]}
    chosen = st.radio("Prepared scenario", list(scenarios), key="scenario", horizontal=True, persist_state="session",
                      label_visibility="collapsed")
    scenario = scenarios[chosen]
    st.html(f'<p class="step-text">{scenario["text"]}</p>')

    cases = {case_name(case): case for case in scenario["cases"]}
    name = st.segmented_control("Input", list(cases), default=list(cases)[1], key=f"case_{scenario['base_index']}",
                                label_visibility="collapsed") or list(cases)[1]
    case = cases[name]
    result = engine.analyse_gallery(data["architecture"], scenario["base_index"], case["corruption"], case["severity"] or 1)
    comparison(result, data["architecture"], case["corruption"], case["severity"],
               engine.gallery_item(scenario["base_index"]).class_id)
    stored = {s: top[0][0] for s, top in case["top"].items()}
    if stored != {s: p.class_id for s, p in result.predictions.items()}:
        st.warning("The live predictions differ from the stored ones of this scenario.")

    counts = data["counts"]
    st.caption(f"How it was chosen: {scenario['rule']}")
    st.caption(
        f"The scenarios were picked from {counts['corrupted_cases']:,} corrupted gallery cases ({data['gallery_images']} "
        f"images, 7 corruptions, severities 3 and 5), so they do not measure performance. In that search, "
        f"mixed-corruption training was the only correct strategy in {counts['only_mixed_right']} cases, clean "
        f"training in {counts['only_clean_right']}, AugMix in {counts['only_augmix_right']}, and all three were wrong "
        f"in {counts['none_right']}."
    )
