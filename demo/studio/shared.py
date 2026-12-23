"""Cached data and the page pieces that several tabs use."""
import base64
import io

import streamlit as st
from PIL import Image

from . import config, engine
from .signs import CLASS_NAMES

CORRUPTION_LABELS = {
    "gaussian_noise": "Gaussian noise", "motion_blur": "Motion blur", "fog": "Fog", "brightness": "Brightness",
    "jpeg_compression": "JPEG compression", "defocus_blur": "Defocus blur", "snow": "Snow",
}
# One colour per training strategy, the same on the cards and in every chart.
COLORS = {"Clean": "#2468b4", "AugMix": "#d9731a", "Mixed corruption": "#12876a"}


def page_style():
    """Style and small helpers as two page elements. Both files are read again on every start."""
    folder = config.STUDIO_DIR / "studio"
    st.html(f"<style>{(folder / 'style.css').read_text('utf-8')}</style>")
    st.html(f"<script>{(folder / 'behaviour.js').read_text('utf-8')}</script>", unsafe_allow_javascript=True)


@st.cache_data(show_spinner=False)
def get_thumbnail(base_index):
    return engine.validation()[0][base_index][0].resize((96, 96))


def condition_text(corruption, severity):
    return "No corruption" if corruption is None else f"{CORRUPTION_LABELS[corruption]}, severity {severity} of 5"


def family_badge(corruption):
    if corruption is None:
        return ""
    if corruption in engine.SEEN:
        return '<span class="badge seen">Seen corruption</span>'
    return '<span class="badge unseen">Unseen corruption</span>'


def image_tag(pixels, alt):
    """The picture travels inside the page text, so it always changes together with the predictions."""
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, "PNG")
    return f'<img alt="{alt}" src="data:image/png;base64,{base64.b64encode(buffer.getvalue()).decode()}">'


def prediction_card(strategy, prediction, true_class, order=0):
    """Correct/Wrong appears only when a verified label exists."""
    label, how = config.STRATEGIES[strategy]
    badge = state = ""
    if true_class is not None:
        correct = prediction.class_id == true_class
        badge = f'<span class="badge {"ok" if correct else "bad"}">{"✓ Correct" if correct else "✗ Wrong"}</span>'
        state = " right" if correct else " wrong"
    percent = prediction.confidence * 100
    return (
        f'<div class="card{state}" style="--strategy:{COLORS[label]};--order:{order}">'
        f'<div class="row" style="margin-top:0"><span class="strategy">{label}</span>{badge}</div>'
        f'<div class="how">{how}</div><div class="sign">{CLASS_NAMES[prediction.class_id]}</div>'
        f'<div class="row"><span>Confidence score</span><span class="score">{percent:.1f}%</span></div>'
        f'<div class="track"><div class="fill" style="width:{percent:.1f}%"></div></div></div>'
    )


def top_predictions(prediction):
    rows = "".join(
        f'<div class="row"><span>{rank}. {CLASS_NAMES[class_id]}</span><strong>{confidence * 100:.1f}%</strong></div>'
        f'<div class="track"><div class="fill" style="width:{confidence * 100:.1f}%"></div></div>'
        for rank, (class_id, confidence) in enumerate(prediction.top, 1)
    )
    return f'<div class="top3">{rows}</div>'


def prediction_cards(predictions, true_class):
    """Always three places. A strategy that is not shown yet keeps an empty card."""
    html = ""
    for order, (strategy, (label, how)) in enumerate(config.STRATEGIES.items()):
        if strategy in predictions:
            html += prediction_card(strategy, predictions[strategy], true_class, order)
        else:
            html += (f'<div class="hidden-card" style="--strategy:{COLORS[label]}"><span class="strategy">{label}</span>'
                     f'<div class="how">{how}</div><div class="mark">?</div><div>Shown in the next step</div></div>')
    return f'<div class="cards">{html}</div>'


def verdict(predictions, true_class):
    right = [config.STRATEGIES[s][0] for s, p in predictions.items() if p.class_id == true_class]
    if len(predictions) == 1:
        label = config.STRATEGIES[next(iter(predictions))][0]
        return f"{label} training: {'correct' if right else 'wrong'}"
    if len(right) == len(predictions):
        return "All three training strategies are correct"
    if not right:
        return "All three training strategies are wrong"
    return "Correct: " + ", ".join(right) + " only" * (len(right) == 1)


def signal(predictions, true_class):
    """One lamp per training strategy: green for correct, red for wrong, dark when not shown yet."""
    lamps = ""
    for order, (strategy, (label, _)) in enumerate(config.STRATEGIES.items()):
        state = "" if strategy not in predictions else "on" if predictions[strategy].class_id == true_class else "off"
        lamps += f'<div class="{state}" style="--order:{order}"><i></i>{label}</div>'
    return f'<div class="signal">{lamps}</div>'


def comparison(result, architecture, corruption, severity, true_class, details=True, strategies=None):
    """Original and model input side by side, then the three training strategies on that same input.

    Images and cards are one page element, so an old card can never stand below a new image."""
    predictions = {s: p for s, p in result.predictions.items() if strategies is None or s in strategies}
    facts = [("Architecture", f"<strong>{config.ARCHITECTURES[architecture]}</strong>"),
             ("Condition", f"<strong>{condition_text(corruption, severity)}</strong> {family_badge(corruption)}")]
    if true_class is None:
        facts += [("Actual class", "<strong>Unknown (uploaded image)</strong>"),
                  ("Result", "Only the predictions and their scores are shown.")]
    else:
        facts += [("Actual class", f'<strong class="big true-sign" data-class="{true_class}">'
                                   f"{CLASS_NAMES[true_class]}</strong>"),
                  ("Result", f"<strong>{verdict(predictions, true_class)}</strong>")]
    before, after = image_tag(result.original, "Original image"), image_tag(result.model_input, "Model input")
    changed = corruption is not None
    if changed:  # the corrupted image slides over the original; the line can be dragged back
        after = f'{before}<div class="over">{after}</div><div class="knob"></div>'
    st.html(
        '<div class="wide"><div class="stage">'
        f'<figure><figcaption>Original image</figcaption><div class="frame">{before}</div></figure>'
        f'<div class="arrow{"" if changed else " still"}">➜</div>'
        f'<figure><figcaption>Input to the models{"<small>drag to compare</small>" if changed else ""}</figcaption>'
        f'<div class="frame{" compare" if changed else ""}">{after}</div></figure>'
        '<div class="facts">' + "".join(f'<span class="label">{k}</span><span>{v}</span>' for k, v in facts) + "</div>"
        + ("" if true_class is None else signal(predictions, true_class)) + "</div>"
        + prediction_cards(predictions, true_class) + "</div>"
    )
    if details:
        for column, prediction in zip(st.columns(len(predictions), gap="medium"), predictions.values()):
            with column.expander("Top 3 predictions"):
                st.html(top_predictions(prediction))
