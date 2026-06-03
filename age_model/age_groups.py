"""
age_groups.py
=============
Single source of truth for the 8 age group definitions used across
training, evaluation, and inference.
"""

# (min_age_inclusive, max_age_inclusive, label)
AGE_GROUPS = [
    (0,   12,  "Child"),
    (13,  17,  "Teen"),
    (18,  25,  "Young Adult"),
    (26,  35,  "Adult"),
    (36,  45,  "Middle Age"),
    (46,  55,  "Mature"),
    (56,  65,  "Senior"),
    (66,  200, "Elderly"),
]

NUM_AGE_CLASSES = len(AGE_GROUPS)   # 8

# Pre-built class index → display label mapping
CLASS_LABELS = [label for (_, _, label) in AGE_GROUPS]

# Pre-built class index → age range string mapping
CLASS_RANGES = []
for lo, hi, lbl in AGE_GROUPS:
    if hi >= 200:
        CLASS_RANGES.append(f"{lo}+")
    else:
        CLASS_RANGES.append(f"{lo}-{hi}")


def age_to_class(age: int) -> int:
    """Map a raw integer age to a class index (0–7)."""
    for idx, (lo, hi, _) in enumerate(AGE_GROUPS):
        if lo <= age <= hi:
            return idx
    # Clamp ages above 200 to Elderly
    return NUM_AGE_CLASSES - 1


def class_to_label(class_idx: int) -> str:
    """Return a human-readable label for a class index, e.g. 'Adult (26-35)'."""
    if 0 <= class_idx < NUM_AGE_CLASSES:
        return f"{CLASS_LABELS[class_idx]} ({CLASS_RANGES[class_idx]})"
    return f"Unknown (class {class_idx})"
