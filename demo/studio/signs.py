"""English names and display groups of the 43 GTSRB classes."""

CLASS_NAMES = (
    "Speed limit 20 km/h", "Speed limit 30 km/h", "Speed limit 50 km/h", "Speed limit 60 km/h",
    "Speed limit 70 km/h", "Speed limit 80 km/h", "End of speed limit 80 km/h", "Speed limit 100 km/h",
    "Speed limit 120 km/h", "No overtaking", "No overtaking by trucks", "Right of way at next intersection",
    "Priority road", "Yield", "Stop", "No vehicles", "No trucks", "No entry", "General caution",
    "Dangerous curve left", "Dangerous curve right", "Double curve", "Bumpy road", "Slippery road",
    "Road narrows on the right", "Road work", "Traffic signals", "Pedestrians", "Children crossing",
    "Bicycles crossing", "Beware of ice or snow", "Wild animals crossing", "End of all restrictions",
    "Turn right ahead", "Turn left ahead", "Ahead only", "Go straight or right", "Go straight or left",
    "Keep right", "Keep left", "Roundabout mandatory", "End of no overtaking", "End of no overtaking by trucks",
)

CLASS_GROUPS = {
    "Speed limits": (0, 1, 2, 3, 4, 5, 7, 8),
    "Prohibitions": (9, 10, 15, 16, 17),
    "Priority": (11, 12, 13, 14),
    "Warnings": tuple(range(18, 32)),
    "Mandatory": tuple(range(33, 41)),
    "End of restriction": (6, 32, 41, 42),
}

assert len(CLASS_NAMES) == 43
assert sorted(c for group in CLASS_GROUPS.values() for c in group) == list(range(43))
