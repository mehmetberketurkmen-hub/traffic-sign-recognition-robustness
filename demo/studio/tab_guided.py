"""Guided demo tab: the presentation sequence, one step per screen. Every prediction is computed live."""
import streamlit as st

from . import config, engine, tab_results
from .shared import comparison

ARCHITECTURE = config.SCENARIO_ARCHITECTURE
STOP = config.OPENING_IMAGE
FOG = (config.OPENING_CORRUPTION, config.OPENING_SEVERITY)
KEEP_RIGHT, KEEP_LEFT = 36088, 38368

# (short name, title, text, (image, corruption, severity) or None, strategies shown)
ALL = tuple(config.STRATEGIES)
STEPS = (
    ("Normal", "Normal traffic-sign recognition",
     "A validation image without corruption. The same ResNet-18 architecture was trained in three different ways.",
     (STOP, None, 0), ALL),
    ("Corruption", "The same sign in strong fog",
     "Only the input image has changed. First, only the strategy that was trained on clean images.",
     (STOP, *FOG), ("clean",)),
    ("Comparison", "Three training strategies, one input",
     "All three receive exactly the same foggy image. Fog is a seen corruption: it was used in mixed-corruption "
     "training.", (STOP, *FOG), ALL),
    ("Unseen", "A corruption that no strategy was trained on",
     "Snow was kept out of every training run, so this input tests generalisation.",
     (KEEP_RIGHT, "snow", 3), ALL),
    ("Limitation", "A case where every strategy fails",
     "Robust training reduces errors but does not remove them. A high confidence score can still belong to a wrong "
     "answer.", (KEEP_LEFT, "snow", 3), ALL),
    ("Findings", "What the full experiment shows",
     "The previous screens were single images. These are averages over five training seeds on the official GTSRB test "
     "set (12,630 images).", None, ()),
)


def move(step):
    st.session_state.step = step


def show():
    step = st.session_state.setdefault("step", 0)
    back, *names, forward = st.columns([1.1, *[1.3] * len(STEPS), 1.1], gap="small")
    back.button("← Back", key="step_back", width="stretch", disabled=step == 0, on_click=move, args=(step - 1,))
    for i, (column, content) in enumerate(zip(names, STEPS)):
        column.button(f"{i + 1}. {content[0]}", key=f"step_{i}", width="stretch", on_click=move, args=(i,),
                      type="primary" if i == step else "secondary")
    forward.button("Next →", key="step_next", width="stretch", disabled=step == len(STEPS) - 1, on_click=move,
                   args=(step + 1,))

    _, title, text, case, strategies = STEPS[step]
    if case is not None:  # before anything is drawn, so title and result change together
        base_index, corruption, severity = case
        result = engine.analyse_gallery(ARCHITECTURE, base_index, corruption, severity or 1)
    st.html(f'<div class="progress"><i style="width:{(step + 1) / len(STEPS):.0%}"></i></div>')
    st.html(f'<p class="step-title">{title}</p><p class="step-text">{text}</p>')
    if case is None:
        tab_results.show_findings()
        return
    comparison(result, ARCHITECTURE, corruption, severity, engine.gallery_item(base_index).class_id, details=False,
               strategies=strategies)
