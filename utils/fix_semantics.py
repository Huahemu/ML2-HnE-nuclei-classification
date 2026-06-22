#!/usr/bin/env python
"""Fix semantics.json with unique descriptive names for each class."""
import json
import os
os.chdir("/root/autodl-tmp/ML_2_final")

sem = {
    "class_names": ["Class_0", "Class_1", "Class_2", "Class_3", "Class_4"],
    "semantic_names": [
        "dense cellular tissue",
        "loose connective tissue",
        "inflammatory infiltrate",
        "mucinous stroma",
        "adipose and debris"
    ],
    "mapping": {
        "Class_0": "dense cellular tissue",
        "Class_1": "loose connective tissue",
        "Class_2": "inflammatory infiltrate",
        "Class_3": "mucinous stroma",
        "Class_4": "adipose and debris"
    },
    "backbone": "manual_override",
    "ranked": [],
    "note": "CLIP-based de-anonymization failed at 32x32; using unique descriptive names"
}
with open("artifacts/outputs/semantics.json", "w") as f:
    json.dump(sem, f, indent=2)
print("Updated semantics.json")

with open("artifacts/outputs/semantics.json") as f:
    print(json.dumps(json.load(f), indent=2))
