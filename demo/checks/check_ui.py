"""Operates every control without a browser (Streamlit AppTest) and checks that no file of the thesis project is opened.

  .venv/Scripts/python.exe checks/check_ui.py
"""
import csv
import io
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from studio import config, engine
from studio.files import sha256

PROJECT = os.path.normcase(str(config.PROJECT_DIR)) + os.sep
STUDIO = os.path.normcase(str(ROOT)) + os.sep
opened = set()


def record(event, args):
    if event in ("open", "os.listdir", "os.scandir") and args and isinstance(args[0], (str, bytes, os.PathLike)):
        path = os.path.normcase(os.path.abspath(os.fsdecode(args[0])))
        if path.startswith(PROJECT) and not path.startswith(STUDIO):
            opened.add(path[len(PROJECT):].replace("\\", "/"))


sys.addaudithook(record)

from PIL import Image
from streamlit.testing.v1 import AppTest
from studio import tab_scenarios
from studio.signs import CLASS_GROUPS, CLASS_NAMES

failures = []
badges_seen = {"Correct": 0, "Wrong": 0}


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name} {detail}", flush=True)
    if not ok:
        failures.append(name)


def html(at, marker):
    return [h.proto.body for h in at.get("html") if marker in h.proto.body]


def cards(at):
    return [part for page in html(at, 'class="cards"') for part in page.split('<div class="cards">')[1].split('<div class="card')[1:]]


def true_sign(at):
    """(name, class ID) as written on the page."""
    page = html(at, "true-sign")[0]
    class_id, name = re.search(r'data-class="(\d+)">(.+?)</strong>', page).groups()
    return name, int(class_id)


def cards_agree(at, found):
    """Correct exactly when the card names the true sign."""
    true_name, _ = true_sign(at)
    for card in found:
        right = card.split('<div class="sign">')[1].split("<")[0] == true_name
        badge = "Correct" if right else "Wrong"
        if f"{badge}</span>" not in card:
            return False
        badges_seen[badge] += 1
    return True


def healthy(at, labelled, n_cards=3, n_tops=3):
    found, tops = cards(at), html(at, 'class="top3"')
    if at.exception or at.error or len(found) != n_cards or len(tops) != n_tops:
        return False
    if any(top.count('class="row"') != 3 for top in tops):
        return False
    return cards_agree(at, found) if labelled else not any("Correct" in c or "Wrong" in c for c in found) and not html(at, "true-sign")


def png(image):
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


def open_tab(at, name):
    at.session_state["tab"] = name
    return at.run()


# 0. The collected files are still the ones that were copied
manifest = json.loads(config.ASSETS_MANIFEST.read_text("utf-8"))
check("assets match their recorded SHA-256", all(sha256(config.ASSETS_DIR / n) == d for n, d in manifest.items()),
      f"{len(manifest)} files")

# 1. Where the gallery comes from, read independently of the demo code.
with open(config.SPLIT_CSV, newline="") as f:
    split = list(csv.DictReader(f))
train_tracks = {(r["class_id"], r["track_id"]) for r in split if r["split"] == "train"}
base, val_indices = engine.load_validation_split()
gallery = engine.build_gallery(base, val_indices)
rows = [split[g.base_index] for g in gallery]
check("83 different gallery images, all 'val' in split_v2.csv",
      len({g.base_index for g in gallery}) == 83 and all(r["split"] == "val" for r in rows))
check("gallery tracks do not occur in the training split",
      not any((r["class_id"], r["track_id"]) in train_tracks for r in rows))
check("gallery files are the files named in the split",
      all(base._samples[g.base_index][0].replace("\\", "/").endswith("/" + r["rel_path"])
          and g.class_id == int(r["class_id"]) for g, r in zip(gallery, rows)))

# 2. Studio tab
at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
check("opening example", healthy(at, True) and "Fog, severity 5 of 5" in html(at, "Input to the models")[0]
      and len({"Correct</span>" in c for c in cards(at)}) == 2, f"exceptions={[e.value for e in at.exception]}")
for corruption in engine.SEEN + engine.UNSEEN:
    at.button(key=f"corruption_{corruption}").click().run()
    tag = "Seen corruption" if corruption in engine.SEEN else "Unseen corruption"
    ok = []
    for severity in engine.SEVERITIES:
        at.slider(key="severity").set_value(severity).run()
        title = html(at, "Input to the models")[0]
        ok.append(healthy(at, True) and f"severity {severity}" in title and f">{tag}</span>" in title)
    check(f"gallery, {corruption}, severities 1-5, tag '{tag}'", all(ok))
at.button(key="corruption_none").click().run()
check("no corruption", healthy(at, True) and at.slider(key="severity").disabled)

at.button(key="corruption_gaussian_noise").click().run()
at.slider(key="severity").set_value(5).run()
shown = {}
for group in CLASS_GROUPS:
    at.button_group(key="group").set_value(group).run()
    ok = []
    for key in [b.key for b in at.button if b.key.startswith("image_")]:
        at.button(key=key).click().run()
        ok.append(healthy(at, True))
        shown[int(key.split("_")[1])] = true_sign(at)
    check(f"gallery group {group}, every image, noise 5", all(ok), f"{len(ok)} images")
expected = {g.base_index: (CLASS_NAMES[int(r["class_id"])], int(r["class_id"])) for g, r in zip(gallery, rows)}
check("page shows the split file's class name and number for every gallery image", shown == expected,
      f"{len(shown)} images, {len({c for _, c in shown.values()})} class numbers")
check("both badges occur and match the labels", min(badges_seen.values()) > 0, str(badges_seen))

# 3. Other tabs, and the Studio settings afterwards
open_tab(at, "Guided demo")
EXPECTED_RIGHT = (3, 0, 1, 1, 0)  # correct strategies among the cards of each step
for step, (right, n_cards) in enumerate(zip(EXPECTED_RIGHT, (3, 1, 3, 3, 3))):
    ok = healthy(at, True, n_cards, 0) and sum("Correct</span>" in c for c in cards(at)) == right
    check(f"Guided demo, step {step + 1}: {right} correct of {n_cards}", ok)
    at.button(key="step_next").click().run()
check("Guided demo, step 6: findings", not at.exception and len(html(at, 'class="finding" ')) == 3)
open_tab(at, "Results")
for data_set in ("test", "validation"):
    at.radio(key="data_set").set_value(data_set).run()
    for metric in ("Accuracy", "Macro-F1"):
        at.radio(key="metric").set_value(metric).run()
        table = html(at, 'class="results"')[0]
        check(f"Results, {data_set}, {metric}", not at.exception and table.count("<tr") == 10 and table.count("±") == 27
              and len(at.sidebar.button) == 0)
open_tab(at, "Scenarios")
stored = json.loads(config.SCENARIOS_JSON.read_text("utf-8"))["scenarios"]
check("Scenarios, 4 prepared", len(at.radio(key="scenario").options) == 4)
for scenario in stored:
    at.radio(key="scenario").set_value(scenario["title"]).run()
    ok = []
    for option in range(len(scenario["cases"])):
        at.button_group(key=f"case_{scenario['base_index']}").set_value(tab_scenarios.case_name(scenario["cases"][option])).run()
        ok.append(healthy(at, True) and not at.warning)
    check(f"Scenario: {scenario['title']}, live output equals the stored one", all(ok), f"{len(ok)} inputs")
open_tab(at, "Studio")
check("Studio settings survive a tab change", healthy(at, True) and at.slider(key="severity").value == 5
      and "Gaussian noise, severity 5 of 5" in html(at, "Input to the models")[0])

# 4. Architectures
for architecture in list(config.ARCHITECTURES)[::-1]:
    at.selectbox(key="architecture").set_value(architecture).run()
    check(f"architecture {architecture}", healthy(at, True)
          and config.ARCHITECTURES[architecture] in html(at, "Input to the models")[0])

# 5. Upload
at.radio(key="source").set_value("Upload").run()
check("upload page without a file", not at.exception and not at.error and len(at.info) == 1 and not cards(at))
sign = base[gallery[3].base_index][0]
at.file_uploader(key="upload").set_value(("sign.png", png(sign), "image/png")).run()
check("upload, no correct/wrong and no true sign", healthy(at, False))
for corruption in engine.SEEN + engine.UNSEEN:
    at.button(key=f"corruption_{corruption}").click().run()
    check(f"upload, {corruption}", healthy(at, False))
damaged = {
    "text renamed to png": b"this is not an image",
    "truncated png": png(sign)[:200],
    "empty file": b"",
    "too small": png(Image.new("RGB", (4, 4))),
    "more than 40 megapixels": png(Image.new("1", (8000, 5100))),
    "more than 10 MB": b"\x89PNG" + bytes(10 * 1024 * 1024),
}
for name, content in damaged.items():
    at.file_uploader(key="upload").set_value(("broken.png", content, "image/png")).run()
    check(f"broken upload: {name}", not at.exception and len(at.error) == 1 and not cards(at),
          str([e.value for e in at.error]))
for name, image in {"RGBA": sign.convert("RGBA"), "grayscale": sign.convert("L"), "palette": sign.convert("P"),
                    "wide": sign.resize((600, 90))}.items():
    at.file_uploader(key="upload").set_value(("ok.png", png(image), "image/png")).run()
    check(f"upload format: {name}", healthy(at, False))

# 6. The demo must not need the thesis project, and the project's test data stay locked
check("no file of the thesis project was opened", not opened, str(sorted(opened)[:3]))
blocked = []
for relative in ("data/gtsrb/GTSRB/Final_Test/Images/no_such_file.ppm",
                 "results/phase3_v2/test_evaluation/official_test/no_such_file.csv"):
    try:
        open(config.PROJECT_DIR / relative, "rb")
    except PermissionError:
        blocked.append(relative)
    except FileNotFoundError:
        pass
check("the lock refuses test paths before they are opened (made-up file names)", len(blocked) == 2)

print("failures:", failures)
sys.exit(1 if failures else 0)
