"""Regenerate the supplementary dataset of PMC11836056 from np.random.seed(42).

Paper: "Hybrid Greylag Goose deep learning with layered sparse network for women nutrition
recommendation during menstrual cycle", Scientific Reports 15, 5959 (2025).
https://doi.org/10.1038/s41598-025-88728-4

Supplementary Information 1 (41598_2025_88728_MOESM1_ESM.xlsx, Sheet1, transcribed in
moesm1_sheet1.csv) has 1000 rows and 22 columns. Sample ID is 1..1000. The other 21 columns
are rebuilt here by ONE program that seeds once and draws the columns in sheet order, one
whole column at a time (n = 1000 draws per column):

  - 'Menstruation symptoms type' and the 12 other text columns: np.random.choice(options, n)
  - Age, Cycle Day, Calcium, Iron, Vitamin D, Magnesium: np.random.randint(low, high, n)
  - BMI: np.random.uniform(18.5, 35, n), printed to one decimal
  - the four (Category) columns: np.random.choice(['Deficient', 'Sufficient'], n), drawn last

Run:  python replay.py   (needs only numpy; exits non-zero unless every cell reproduces)
Writes compare.csv: Sample ID, then published / generated / diff for each of the 21 generated
columns. For BMI, generated is the exact uniform draw (published = round(generated, 1)). For
text columns, diff is left blank and the cells are compared as text.
"""

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
N = 1000

# --- the generating recipe, in the order the columns take draws from the stream ----------------
# (column, kind, argument)
RECIPE = [
    ("Menstruation symptoms type", "choice", ["PMS", "Menstruation", "Ovulation"]),
    ("Age", "randint", (18, 45)),
    ("BMI", "uniform", (18.5, 35.0)),
    ("Stress Level", "choice", ["Low", "Moderate", "High"]),
    ("Cycle Day", "randint", (1, 29)),
    ("Cycle Phase", "choice", ["Follicular", "Ovulatory", "Luteal", "Menstrual"]),
    ("Fatigue", "choice", ["Low", "Moderate", "High"]),
    ("Cramps", "choice", ["None", "Mild", "Moderate", "Severe"]),
    ("Mood Swings", "choice", ["None", "Low", "Moderate", "High"]),
    ("Bloating", "choice", ["None", "Mild", "Moderate", "Severe"]),
    ("Headaches", "choice", ["None", "Mild", "Moderate", "Severe"]),
    ("Acne", "choice", ["None", "Mild", "Moderate", "Severe"]),
    ("Breast Tenderness", "choice", ["Yes", "No"]),
    ("Calcium (mg/day)", "randint", (800, 1300)),
    ("Iron (mg/day)", "randint", (10, 25)),
    ("Vitamin D (IU/day)", "randint", (400, 800)),
    ("Magnesium (mg/day)", "randint", (250, 400)),
    ("Calcium (Category)", "choice", ["Deficient", "Sufficient"]),
    ("Iron (Category)", "choice", ["Deficient", "Sufficient"]),
    ("Vitamin D (Category)", "choice", ["Deficient", "Sufficient"]),
    ("Magnesium (Category)", "choice", ["Deficient", "Sufficient"]),
]

np.random.seed(42)
gen = {}
for col, kind, arg in RECIPE:
    if kind == "choice":
        gen[col] = [str(v) for v in np.random.choice(arg, N)]
    elif kind == "randint":
        gen[col] = [int(v) for v in np.random.randint(arg[0], arg[1], N)]
    else:
        gen[col] = [float(v) for v in np.random.uniform(arg[0], arg[1], N)]

# --- compare with the published values (moesm1_sheet1.csv) ---------------------------------
rows = list(csv.DictReader(open(HERE / "moesm1_sheet1.csv", encoding="utf-8")))
assert len(rows) == N
out = [{"Sample ID": r["Sample ID"]} for r in rows]
tally = {}
for col, kind, _ in RECIPE:
    ok_n = 0
    for i, r in enumerate(rows):
        pub, g = r[col], gen[col][i]
        if kind == "choice":
            ok, gs, ds = pub == g, g, ""
        elif kind == "randint":
            ok = int(pub) == g
            gs, ds = repr(g), ("0" if int(pub) == g else f"{int(pub) - g:.2e}")
        else:
            ok = abs(round(g, 1) - float(pub)) < 1e-9
            d = float(pub) - g
            gs, ds = repr(g), ("0" if d == 0 else f"{d:.2e}")
        ok_n += ok
        out[i].update({f"{col}_published": pub, f"{col}_generated": gs, f"{col}_diff": ds})
    tally[col] = ok_n

with open(HERE / "compare.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, list(out[0]))
    w.writeheader()
    w.writerows(out)

for col, k in tally.items():
    print(f"{col}: {k} of {N}")
ok, n = sum(tally.values()), N * len(RECIPE)
ids = [int(r["Sample ID"]) for r in rows] == list(range(1, N + 1))
print(f"Sample ID is 1..{N} in order: {ids}")
print(f"\n{ok} of {n} published cells reproduced exactly ({len(RECIPE)} columns x {N} rows; "
      f"BMI at 1 decimal; Sample ID excluded).")
sys.exit(0 if ok == n and ids else 1)
