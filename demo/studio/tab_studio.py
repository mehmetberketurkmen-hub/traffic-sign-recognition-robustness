"""Studio tab: one image, one corruption, one architecture, three training strategies."""
import hashlib

import streamlit as st

from . import config, engine
from .shared import CORRUPTION_LABELS, comparison, get_thumbnail
from .signs import CLASS_GROUPS, CLASS_NAMES

GALLERY, UPLOAD = "Validation gallery", "Upload"
GALLERY_COLUMNS = 14
FIRST_VIEW = {
    "architecture": config.DEFAULT_ARCHITECTURE, "source": GALLERY, "corruption": config.OPENING_CORRUPTION,
    "severity": config.OPENING_SEVERITY, "base_index": config.OPENING_IMAGE, "group": "Priority",
}


def choose(name, value):
    st.session_state[name] = value


def reset():
    st.session_state.update(FIRST_VIEW)


def keep_upload():
    """Only the latest upload is kept, in this browser session's memory."""
    upload = st.session_state.upload
    st.session_state.upload_content = None if upload is None else upload.getvalue()


def corruption_button(name, label):
    selected = st.session_state.corruption == name
    st.button(label, key=f"corruption_{name or 'none'}", width="stretch", on_click=choose, args=("corruption", name),
              type="primary" if selected else "secondary")


def sidebar():
    with st.sidebar:
        architecture = st.selectbox(
            "**Model architecture**", list(config.ARCHITECTURES), format_func=config.ARCHITECTURES.get,
            key="architecture", persist_state="session",
        )
        source = st.radio("**Image source**", (GALLERY, UPLOAD), key="source", persist_state="session")
        if source == UPLOAD:
            upload = st.file_uploader(
                "Traffic sign image", type=config.UPLOAD_TYPES, key="upload", on_change=keep_upload,
            )
            if upload is None and st.session_state.upload_content is not None:
                st.caption("Still showing your last uploaded image.")
            st.caption("Crop tightly around the sign. The image stays in memory and is not saved.")

        severity = st.slider(
            "**Corruption severity** (1 mild, 5 strong)", 1, 5, key="severity", disabled=st.session_state.corruption is None,
            persist_state="session",
        )
        corruption_button(None, "None (original image)")
        for title, note, names in (("Seen corruptions", "Used in mixed-corruption training", engine.SEEN),
                                   ("Unseen corruptions", "Not used by any training strategy", engine.UNSEEN)):
            st.html(f'<p class="side-label">{title} <span>{note}</span></p>')
            for row in (names[:2], names[2:]):
                for column, name in zip(st.columns([1.4, 1], gap="xsmall"), row):
                    with column:
                        corruption_button(name, CORRUPTION_LABELS[name])
        st.button("Back to the opening example", key="reset", width="stretch", on_click=reset, type="tertiary")
    return architecture, source, severity


def gallery_picker(gallery):
    with st.expander("**Choose another validation image**"):
        group = st.pills(
            "Sign group", list(CLASS_GROUPS), key="group", label_visibility="collapsed", persist_state="session",
        ) or "Priority"
        shown = [item for item in gallery if item.class_id in CLASS_GROUPS[group]]
        for start in range(0, len(shown), GALLERY_COLUMNS):
            for column, item in zip(st.columns(GALLERY_COLUMNS), shown[start:start + GALLERY_COLUMNS]):
                selected = item.base_index == st.session_state.base_index
                column.image(get_thumbnail(item.base_index), width="stretch", output_format="PNG")
                column.button(
                    f"{item.class_id}", key=f"image_{item.base_index}", help=CLASS_NAMES[item.class_id],
                    width="stretch", type="primary" if selected else "secondary", on_click=choose,
                    args=("base_index", item.base_index),
                )
        st.caption(
            "The number is the class ID. The gallery follows a fixed rule and no model was involved: the last frame of "
            "the first two validation tracks of each class (classes 0, 19 and 37 have one track). None of these "
            "images was used for training."
        )


def analyse_uploaded(architecture, corruption, severity):
    """Returns the analysis of the stored upload, or None after showing an error."""
    content = st.session_state.upload_content
    key = (architecture, hashlib.sha256(content).hexdigest(), corruption, severity)
    if st.session_state.get("upload_key") != key:
        st.session_state.pop("upload_key", None)
        try:
            image = engine.decode_upload(content)
        except engine.UploadError as error:
            st.error(str(error))
            return None
        st.session_state.upload_result = engine.analyse_upload(engine.get_models(architecture), image, corruption, severity)
        st.session_state.upload_key = key
    return st.session_state.upload_result


def show():
    for name, value in {**FIRST_VIEW, "upload_content": None}.items():
        st.session_state.setdefault(name, value)

    architecture, source, severity = sidebar()
    corruption = st.session_state.corruption
    effective_severity = severity if corruption else 1

    result = true_class = None
    if source == GALLERY:
        true_class = engine.gallery_item(st.session_state.base_index).class_id
        result = engine.analyse_gallery(architecture, st.session_state.base_index, corruption, effective_severity)
    elif st.session_state.upload_content is None:
        st.info("Upload a traffic sign image in the sidebar to see the three predictions.")
    else:
        result = analyse_uploaded(architecture, corruption, effective_severity)

    if result is not None:
        comparison(result, architecture, corruption, severity, true_class)
        st.caption(
            "Live output of the trained models (training seed 42). One image does not show which training strategy is "
            "better overall; the Results tab does. The confidence score is the softmax value of the top class, not a "
            "calibrated probability."
        )
    if source == GALLERY:
        gallery_picker(engine.validation()[2])
