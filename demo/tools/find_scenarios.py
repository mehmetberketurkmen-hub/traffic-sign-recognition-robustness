"""Searches the gallery for example cases and writes scenarios/scenarios.json.

  .venv/Scripts/python.exe tools/find_scenarios.py          search, then pick
  .venv/Scripts/python.exe tools/find_scenarios.py --pick   pick again from the stored outputs, no model

Small search: the 83 gallery images, clean plus 7 corruptions at severities 3 and 5, three ResNet-18 models.
"""
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from studio import config, engine

SEVERITIES = (3, 5)
OUTPUTS_JSON = config.SCENARIOS_JSON.with_name("search_outputs.json")
KEEP_RIGHT = 38


def write(path, data):
    path.parent.mkdir(exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=1), "utf-8")
    os.replace(temporary, path)


def search():
    models = engine.load_models(config.SCENARIO_ARCHITECTURE)
    base, val_indices = engine.load_validation_split()
    gallery = engine.build_gallery(base, val_indices)
    conditions = [(None, 0)] + [(c, s) for c in engine.SEEN + engine.UNSEEN for s in SEVERITIES]
    cases, start = [], time.perf_counter()
    for item in gallery:
        for corruption, severity in conditions:
            _, tensor = engine.render(base, val_indices, item.position, corruption, severity or 1)
            predictions = engine.predict(models, tensor)
            cases.append({"base_index": item.base_index, "class_id": item.class_id, "corruption": corruption,
                          "severity": severity, "top": {s: p.top for s, p in predictions.items()}})
    print(f"{len(cases)} cases in {time.perf_counter() - start:.0f} s")
    write(OUTPUTS_JSON, {
        "created": datetime.now().isoformat(timespec="seconds"), "architecture": config.SCENARIO_ARCHITECTURE,
        "training_seed": config.TRAINING_SEED, "gallery_images": len(gallery), "cases": cases,
        "weights_sha256": {s: engine.sha256(config.weights_path(config.SCENARIO_ARCHITECTURE, s))
                           for s in config.STRATEGIES},
    })


def pick():
    data = json.loads(OUTPUTS_JSON.read_text("utf-8"))
    cases = data.pop("cases")

    def right(case):
        return {s for s, top in case["top"].items() if top[0][0] == case["class_id"]}

    def confidence(case, strategy):
        return case["top"][strategy][0][1]

    clean = {c["base_index"]: c for c in cases if c["corruption"] is None}
    everyone = set(config.STRATEGIES)
    known = {i for i, c in clean.items() if right(c) == everyone}  # every model is right on the original
    corrupted = [c for c in cases if c["corruption"] is not None]
    usable = [c for c in corrupted if c["base_index"] in known]

    def best(candidates, *strategies):
        """The clearest case: the highest value of the least confident of the named models."""
        return max(candidates, key=lambda c: min(confidence(c, s) for s in strategies), default=None)

    fixed = best([c for c in usable if c["corruption"] in engine.SEEN and right(c) == {"mixed_corruption"}],
                 "clean", "augmix", "mixed_corruption")
    augmix = best([c for c in usable if right(c) == {"augmix"}], "augmix", "mixed_corruption")
    nobody = best([c for c in usable if not right(c)], *config.STRATEGIES)
    snow = {i: [c for c in corrupted if c["base_index"] == i and c["corruption"] == "snow"]
            for i, c in clean.items() if c["class_id"] == KEEP_RIGHT}

    scenarios = []

    def add(title, text, rule, *chosen):
        first = chosen[0]
        scenarios.append({"title": title, "text": text, "rule": rule, "base_index": first["base_index"],
                          "cases": [clean[first["base_index"]], *chosen]})

    known_rule = "All three training strategies are right on the original image. "
    if fixed:
        assert fixed["corruption"] == "brightness"  # named in the text below
        add("Mixed corruption succeeds",
            "All three training strategies recognise the original image. Under strong brightness, a seen corruption, "
            "only mixed-corruption training still gives the right sign.",
            known_rule + "Among the seen corruptions where only mixed-corruption training is right, the case with "
            "the highest confidence of the least confident strategy.", fixed)
    snow_index = max(snow, key=lambda i: sum(right(c) == {"mixed_corruption"} for c in snow[i]))
    add("Unseen corruption: snow",
        "The same Keep right sign with snow at severity 3 and severity 5. No training strategy used snow.",
        "Keep right with snow was set in advance. Of the two gallery images, the one where only mixed-corruption "
        "training is right more often.", *snow[snow_index])
    if augmix:
        add("AugMix succeeds",
            "Mixed-corruption training is better on average under corruption, but not on every image. Here only AugMix gives the right "
            "sign.",
            known_rule + "Among the cases where only AugMix is right, the one with the highest confidence of the less "
            "confident of AugMix and mixed corruption.", augmix)
    if nobody:
        add("All strategies fail",
            "All three training strategies recognise the original image, and all three fail after the corruption. A high confidence "
            "score does not mean that the answer is right.",
            known_rule + "Among the cases where no strategy is right, the one with the highest confidence of the least "
            "confident strategy.", nobody)

    data["counts"] = {
        "corrupted_cases": len(corrupted), "images_right_on_original_for_all": len(known),
        "only_mixed_right": sum(right(c) == {"mixed_corruption"} for c in corrupted),
        "only_augmix_right": sum(right(c) == {"augmix"} for c in corrupted),
        "only_clean_right": sum(right(c) == {"clean"} for c in corrupted),
        "none_right": sum(not right(c) for c in corrupted),
    }
    write(config.SCENARIOS_JSON, {**data, "scenarios": scenarios})
    print(json.dumps(data["counts"]))
    for scenario in scenarios:
        print(scenario["title"], scenario["base_index"])
        for c in scenario["cases"]:
            print("   ", c["class_id"], c["corruption"], c["severity"],
                  {s: (top[0][0], round(top[0][1], 3)) for s, top in c["top"].items()})


if "--pick" not in sys.argv:
    search()
pick()
