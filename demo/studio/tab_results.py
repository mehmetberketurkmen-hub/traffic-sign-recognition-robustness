"""Results tab: averages over five training seeds, read from results_data/ (written by tools/prepare_assets.py)."""
import altair as alt
import pandas as pd
import streamlit as st

from . import config
from .shared import COLORS, CORRUPTION_LABELS

GROUPS = {"clean": "Clean images", "seen": "Seen corruptions", "unseen": "Unseen corruptions"}
SETS = {"test": "Official test set (12,630 images)", "validation": "Validation set (7,830 images)"}
ORDER = list(COLORS)
STRATEGY_NAMES = {key: label for key, (label, _) in config.STRATEGIES.items()}
ARCHITECTURE_NAMES = list(config.ARCHITECTURES.values())
AXIS = {"gridColor": "#dfe6ed", "domainColor": "#8696a5", "tickColor": "#8696a5", "labelColor": "#1b2733",
        "titleColor": "#1b2733", "labelFontSize": 16, "titleFontSize": 16, "titleFontWeight": "normal"}


@st.cache_data(show_spinner=False)
def load(name):
    table = pd.read_csv(config.RESULTS_DATA / name)
    table["Architecture"] = table["Model"].map(config.ARCHITECTURES)
    table["Training"] = table["Strategy"].map(STRATEGY_NAMES)
    if table.isna().any().any():
        raise RuntimeError(f"results_data/{name} has missing or unknown values")
    return table


def legend():
    st.html('<div class="legend"><span style="font-weight:400">Training strategy:</span>' + "".join(
        f'<span><i style="background:{value}"></i>{name}</span>' for name, value in COLORS.items()) + "</div>")


def color():
    return alt.Color("Training:N", scale=alt.Scale(domain=ORDER, range=list(COLORS.values())), legend=None)


def finish(chart):
    return chart.configure_axis(**AXIS).configure_view(stroke=None)


def percent_axis(field, metric, low=0, high=100, room=0):
    ticks = list(range(low, high + 1, 20 if high - low > 60 else 10))
    return alt.Y(field, scale=alt.Scale(domain=[low, high + room], nice=False), title=f"{metric} (%), axis {low} to {high}",
                 axis=alt.Axis(values=ticks))


def bar_chart(rows, title, metric, height):
    """Grouped bars from 0 to 100 as plain HTML, so they appear at once and can grow."""
    ticks = "".join(f'<div class="tick" style="bottom:{t}%"><span>{t}</span></div>' for t in range(0, 101, 20))
    groups, order = "", 0
    for architecture in ARCHITECTURE_NAMES:
        bars = ""
        for strategy in ORDER:
            row = rows[(rows["Architecture"] == architecture) & (rows["Training"] == strategy)].iloc[0]
            mean, std = row[f"{metric}_mean"], row[f"{metric}_std"]
            # positions inside a bar are relative to its own height
            low, size, top = (mean - std) / mean * 100, 2 * std / mean * 100, (mean + std) / mean * 100
            bars += (f'<div class="bar" title="{architecture}, {strategy}: {mean:.2f} ± {std:.2f}%" '
                     f'style="--value:{mean:.3f}%;--strategy:{COLORS[strategy]};--order:{order}"><u></u>'
                     f'<b style="bottom:{low:.2f}%;height:{size:.2f}%"></b>'
                     f'<span style="bottom:calc({top:.2f}% + 2px)">{mean:.1f}</span></div>')
            order += 1
        groups += f'<div class="group">{bars}</div>'
    names = "".join(f"<span>{name.replace('-', '<br>', 1) if name != 'ResNet-18' else name}</span>"
                    for name in ARCHITECTURE_NAMES)
    return (f'<div class="panel"><h4>{title}</h4><span class="axis-note">{metric} (%), axis 0 to 100</span>'
            f'<div class="plot" style="height:{height}px">{ticks}<div class="groups">{groups}</div></div>'
            f'<div class="names">{names}</div></div>')


def summary_charts(summary, metric, height=300):
    for place, (group, title) in zip(st.columns(3, gap="medium"), GROUPS.items()):
        place.html(bar_chart(summary[summary["Group"] == group], title, metric, height))


def html_table(header, blocks):
    """blocks: list of row groups; a row is (names, [(text, value), ...]); the best value of each column is marked."""
    html = '<table class="results"><tr>' + "".join(
        f'<th class="{"name" if name else ""}">{text}</th>' for text, name in header) + "</tr>"
    for rows in blocks:
        best = [max(row[1][i][1] for row in rows) for i in range(len(rows[0][1]))]
        for r, (names, cells) in enumerate(rows):
            html += f'<tr class="{"first" if r == 0 else ""}">' + "".join(f'<td class="name">{n}</td>' for n in names)
            html += "".join(f'<td class="{"best" if value == best[i] else ""}">{text}</td>'
                            for i, (text, value) in enumerate(cells)) + "</tr>"
    return html + "</table>"


def strategy_name(label):
    return f'<i style="background:{COLORS[label]}"></i>{label}'


def summary_table(summary, metric):
    blocks = []
    for architecture in ARCHITECTURE_NAMES:
        rows = []
        for strategy in ORDER:
            part = summary[(summary["Architecture"] == architecture) & (summary["Training"] == strategy)]
            part = part.set_index("Group").loc[list(GROUPS)]
            rows.append(((architecture, strategy_name(strategy)), [
                (f"{m:.2f} ± {s:.2f}", m) for m, s in zip(part[f"{metric}_mean"], part[f"{metric}_std"])]))
        blocks.append(rows)
    return html_table([("Architecture", True), ("Training strategy", True), *((g, False) for g in GROUPS.values())],
                      blocks)


def corruption_table(architecture, metric):
    table = load("test_by_corruption.csv")
    table = table[(table["Architecture"] == architecture) & (table["Corruption"] != "clean")]
    means = table.pivot(index="Training", columns="Corruption", values=f"{metric}_mean")
    rows = [((strategy_name(s),), [(f"{means.loc[s, c]:.1f}", round(means.loc[s, c], 1)) for c in CORRUPTION_LABELS])
            for s in ORDER]
    seen = set(table[table["Group"] == "seen"]["Corruption"])
    header = [("Training strategy", True)] + [
        (f"{label}<br><small>{'seen' if name in seen else 'unseen'}</small>", False)
        for name, label in CORRUPTION_LABELS.items()]
    return html_table(header, [rows])


def severity_chart(architecture, group, metric):
    table = load("test_by_severity.csv")
    table = table[(table["Architecture"] == architecture) & (table["Group"] == group)]
    data = table[["Training", "Severity"]].assign(value=table[f"{metric}_mean"].round(2))
    return finish(alt.Chart(data).mark_line(strokeWidth=4, point=alt.OverlayMarkDef(size=130)).encode(
        x=alt.X("Severity:O", title="Corruption severity", axis=alt.Axis(labelAngle=0)),
        y=percent_axis("value:Q", metric), color=color(), tooltip=["Training", "Severity", "value"],
    ).properties(height=320))


def seed_chart(seeds, metric):
    return finish(alt.Chart(seeds.assign(value=seeds[metric].round(2))).mark_circle(
        size=150, opacity=0.75, stroke="#ffffff", strokeWidth=1).encode(
        x=alt.X("Architecture:N", sort=ARCHITECTURE_NAMES, title=None, axis=alt.Axis(labelAngle=0, ticks=False)),
        xOffset=alt.XOffset("Training:N", sort=ORDER), y=percent_axis("value:Q", metric, 50, 100), color=color(),
        tooltip=["Architecture", "Training", "Seed", alt.Tooltip("value", title=f"{metric} (%)")],
    ).properties(height=340))


def lead(means, group):
    """Mixed corruption minus the better of the other two strategies, in points, for each architecture."""
    part = means[means["Group"] == group].pivot(index="Architecture", columns="Training", values="Accuracy_mean")
    return (part["Mixed corruption"] - part[["Clean", "AugMix"]].max(axis=1)).loc[ARCHITECTURE_NAMES]


def findings():
    """Sentences for the last guided step. The numbers come from the tables; the wording is checked against them."""
    summary = load("summary.csv")
    means = summary[summary["Set"] == "test"]
    seen, unseen, clean = (lead(means, g) for g in ("seen", "unseen", "clean"))
    by_type = load("test_by_corruption.csv")
    by_type = by_type[by_type["Group"] == "unseen"].pivot(
        index=["Architecture", "Corruption"], columns="Training", values="Accuracy_mean")
    gain = (by_type["Mixed corruption"] - by_type[["Clean", "AugMix"]].max(axis=1)).unstack()
    if not (seen.min() > 0 and unseen.min() > 0 and clean.abs().max() < 1 and gain["snow"].min() > 10
            and gain.drop(columns="snow").max().max() < 2):
        raise RuntimeError("The wording of the findings no longer fits the results")
    return (
        ("Within 1 point", f"Clean images: mixed-corruption training stays close to the "
         f"better of the other two. For ConvNeXt-Tiny it is {-clean['ConvNeXt-Tiny']:.1f} points lower."),
        (f"+{seen.min():.1f} to +{seen.max():.1f} points", "Seen corruptions: mixed-corruption training against the better "
         "of the other two strategies."),
        (f"+{unseen.min():.1f} to +{unseen.max():.1f} points", "Unseen corruptions: most of this gain comes from snow. "
         "For JPEG compression and defocus blur the strategies are close."),
    )


def show_findings():
    summary = load("summary.csv")
    legend()
    summary_charts(summary[summary["Set"] == "test"], "Accuracy", height=165)
    for order, (column, (number, text)) in enumerate(zip(st.columns(3, gap="medium"), findings())):
        column.html(f'<div class="finding" style="--order:{order}"><b>{number}</b>{text}</div>')


def show():
    left, right = st.columns([2, 1])
    data_set = left.radio("**Images**", list(SETS), format_func=SETS.get, key="data_set", horizontal=True,
                          persist_state="session")
    metric = right.radio("**Metric**", ["Accuracy", "Macro-F1"], key="metric", horizontal=True, persist_state="session")
    summary = load("summary.csv")
    summary = summary[summary["Set"] == data_set]
    legend()
    summary_charts(summary, metric)
    st.caption("Bar: mean of five training seeds (42 to 46). Black line: plus and minus one standard deviation.")

    st.markdown(f"#### {metric} in percent, mean ± standard deviation of five training seeds")
    st.html(summary_table(summary, metric))
    st.caption("Highlighted: highest mean within one architecture.")

    st.markdown(f"#### Unseen corruptions: every training seed ({data_set} set)")
    seeds = load("unseen_by_seed.csv")
    st.altair_chart(seed_chart(seeds[seeds["Set"] == data_set], metric), width="stretch", theme=None,
                    alt=f"{metric} on unseen corruptions for each of the 45 trained models")
    st.caption("One dot per trained model. This axis starts at 50%, not at 0%.")

    if data_set == "test":
        st.markdown(f"#### Which corruptions make the difference? ({metric}, official test set)")
        architecture = st.radio("Architecture", ARCHITECTURE_NAMES, key="detail", horizontal=True,
                                label_visibility="collapsed", persist_state="session")
        st.html(corruption_table(architecture, metric))
        st.caption("Percent, mean over severities 1 to 5 and five training seeds. Highlighted: highest value.")
        for column, group in zip(st.columns(2, gap="large"), ("seen", "unseen")):
            column.markdown(f"**{GROUPS[group]}, by severity**")
            column.altair_chart(severity_chart(architecture, group, metric), width="stretch", theme=None,
                                alt=f"{metric} by severity on {GROUPS[group].lower()} for {architecture}")
    st.caption(
        "Seen corruptions: mean over Gaussian noise, motion blur, fog and brightness, severities 1 to 5. Unseen "
        "corruptions: mean over JPEG compression, defocus blur and snow, severities 1 to 5. Only mixed-corruption "
        "training used the four seen corruptions. All 45 trained models are included."
    )
