"""Consistency checks on the supplementary dataset of PMC11836056 that need no random-number
generator: ranges against the paper's own description, uniformity, independence of columns,
the nutrient categories against the nutrient values, and the second supplementary file.

Run:  python checks.py   (numpy only; check 8 needs sources/41598_2025_88728_MOESM2_ESM.csv,
see README, and is skipped when the file is absent)
"""

import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
rows = list(csv.DictReader(open(HERE / "moesm1_sheet1.csv", encoding="utf-8")))
n = len(rows)
col = lambda c: [r[c] for r in rows]
num = lambda c: np.array([float(r[c]) for r in rows])


def chi2(counts):
    counts = np.array(counts, float)
    e = counts.sum() / len(counts)
    return float(((counts - e) ** 2 / e).sum()), len(counts) - 1


print(f"1. Size. {n} rows x {len(rows[0])} columns in Supplementary Information 1 (Sheet1); "
      f"the paper's Data collection section says 2000 samples. Sample ID runs 1..{n}: "
      f"{[int(v) for v in col('Sample ID')] == list(range(1, n + 1))}.")

bmi, age = num("BMI"), num("Age")
print(f"2. Ranges against the paper's Data collection section (BMI 18.5-30.5, age 18 to 50, stress 0-3, "
      f"symptoms rated 0-3, cycle day 1-28). BMI {bmi.min()}-{bmi.max()}, {int((bmi > 30.5).sum())} of {n} "
      f"values above 30.5; age {int(age.min())}-{int(age.max())}; cycle day "
      f"{int(num('Cycle Day').min())}-{int(num('Cycle Day').max())}; Stress Level and the 7 symptom columns "
      f"hold words ({sorted(set(col('Stress Level')))}, {sorted(set(col('Cramps')))}), not 0-3 ratings. "
      f"Cycle Phase: {sorted(set(col('Cycle Phase')))}; the paper lists follicular, menstruation, luteal "
      f"or ovulation. The nutrient categories are {sorted(set(col('Calcium (Category)')))}; the paper "
      f"describes moderate, low or high.")

print("3. Uniformity (chi-square against equal counts; a fair-die statistic is about its df):")
cats = ["Menstruation symptoms type", "Stress Level", "Cycle Phase", "Fatigue", "Cramps", "Mood Swings",
        "Bloating", "Headaches", "Acne", "Breast Tenderness", "Calcium (Category)", "Iron (Category)",
        "Vitamin D (Category)", "Magnesium (Category)"]
for c in cats:
    s, df = chi2(list(Counter(col(c)).values()))
    print(f"   {c}: chi2 {s:.1f} on {df} df, counts {dict(sorted(Counter(col(c)).items()))}")
for c, bins in [("Age", None), ("Cycle Day", None), ("Calcium (mg/day)", 10), ("Iron (mg/day)", None),
                ("Vitamin D (IU/day)", 10), ("Magnesium (mg/day)", 10), ("BMI", 10)]:
    v = num(c)
    if bins is None:
        counts = [Counter(v.astype(int))[k] for k in range(int(v.min()), int(v.max()) + 1)]
    else:
        counts = np.histogram(v, bins=bins)[0]
    s, df = chi2(counts)
    print(f"   {c}: chi2 {s:.1f} on {df} df ({'values' if bins is None else f'{bins} equal-width bins'}), "
          f"range {v.min():g}-{v.max():g}")

nums = ["Age", "BMI", "Cycle Day", "Calcium (mg/day)", "Iron (mg/day)", "Vitamin D (IU/day)", "Magnesium (mg/day)"]
R = np.corrcoef([num(c) for c in nums])
off = np.abs(R[~np.eye(len(nums), dtype=bool)])
print(f"4. Independence. Largest absolute correlation among the {len(nums)} numeric columns: {off.max():.3f} "
      f"(mean {off.mean():.3f}).")
ph, day, typ = col("Cycle Phase"), num("Cycle Day").astype(int), col("Menstruation symptoms type")
print("   Cycle phase by cycle day (days 1-28 in four bands of 7):")
for p in sorted(set(ph)):
    b = [sum(1 for x, d in zip(ph, day) if x == p and lo < d <= lo + 7) for lo in (0, 7, 14, 21)]
    print(f"     {p}: {b}")
tab = Counter(zip(typ, ph))
rs_, cs_ = sorted(set(typ)), sorted(set(ph))
O = np.array([[tab[(a, b)] for b in cs_] for a in rs_], float)
E_ = O.sum(1)[:, None] * O.sum(0)[None, :] / O.sum()
print(f"   Symptoms type x cycle phase: chi2 {float(((O - E_) ** 2 / E_).sum()):.1f} on "
      f"{(len(rs_) - 1) * (len(cs_) - 1)} df.")

print("5. Nutrient category against nutrient value (the paper's classes are by mg/day or IU/day):")
paper = {"Calcium": ("(mg/day)", 500, 1000), "Iron": ("(mg/day)", 10, 18), "Vitamin D": ("(IU/day)", 1000, 2000),
         "Magnesium": ("(mg/day)", 200, 400)}
for nutrient, (unit, lo, hi) in paper.items():
    v, cat = num(f"{nutrient} {unit}"), np.array(col(f"{nutrient} (Category)"))
    mid = np.median(v)
    s = lambda m: f"{(cat[m] == 'Sufficient').sum()}/{m.sum()}"
    print(f"   {nutrient}: Sufficient {s(np.ones(n, bool))} overall; value <= median {s(v <= mid)}, "
          f"> median {s(v > mid)}; Sufficient range {v[cat == 'Sufficient'].min():g}-{v[cat == 'Sufficient'].max():g}, "
          f"Deficient range {v[cat == 'Deficient'].min():g}-{v[cat == 'Deficient'].max():g}; "
          f"values in the paper's 'high' class (> {hi}): {int((v > hi).sum())}, 'low' class (<= {lo}): {int((v <= lo).sum())}")

print("6. Unique rows. Distinct (Age, BMI, Cycle Day, Calcium) tuples: "
      f"{len(set(zip(col('Age'), col('BMI'), col('Cycle Day'), col('Calcium (mg/day)'))))} of {n}.")

dec = Counter(len(r["BMI"].split(".")[1]) if "." in r["BMI"] else 0 for r in rows)
print(f"7. BMI is stored with at most one decimal: {dict(dec)} (decimals: count); the values 18.5 and 35 "
      f"occur {sum(1 for v in bmi if v == 18.5)} and {sum(1 for v in bmi if v == 35.0)} times.")

# --- 8. the second supplementary file -------------------------------------------------------
p2 = HERE / "sources" / "41598_2025_88728_MOESM2_ESM.csv"
if not p2.exists():
    print("8. Supplementary Information 2: skipped (download it into sources/, see README).")
else:
    r2 = list(csv.DictReader(open(p2, encoding="utf-8")))
    v = lambda c: np.array([float(r[c]) for r in r2])
    b2 = [r["BMI"] for r in r2]
    print(f"8. Supplementary Information 2 (CSV): {len(r2)} rows x {len(r2[0])} columns; Stress Level and the "
          f"symptom ratings are 0-3 (stress {int(v('Stress Level').min())}-{int(v('Stress Level').max())}); "
          f"BMI {v('BMI').min():.2f}-{v('BMI').max():.2f} (within the paper's 18.5-30.5), stored with up to "
          f"{max(len(x.split('.')[1]) for x in b2 if '.' in x)} decimals; age {int(v('Age').min())}-{int(v('Age').max())}.")
    for nutrient, (unit, lo, hi) in paper.items():
        val, cat = v(f"{nutrient} {unit}"), [r[f"{nutrient} (Category)"] for r in r2]
        by = defaultdict(list)
        for x, c in zip(val, cat):
            by[c].append(x)
        pred = ["Low" if x <= lo else ("Moderate" if x <= hi else "High") for x in val]
        print(f"   {nutrient}: classes by value " + ", ".join(f"{k} {min(a):g}-{max(a):g} (n={len(a)})" for k, a in sorted(by.items()))
              + f"; agree with the paper's stated cut-offs in {sum(a == b for a, b in zip(cat, pred))} of {len(r2)} rows")
    pairs = {(int(r["Age"]), r["BMI"]) for r in r2}
    print(f"   Rows of file 2 whose (Age, BMI) pair also occurs in file 1: "
          f"{sum(1 for r in rows if (int(r['Age']), r['BMI']) in pairs)} (BMI in file 2 is unrounded).")

# --- 9. stream bookkeeping (needs numpy's generator only) -----------------------------------
rs = np.random.RandomState(42)
rs.randint(0, 3, n)
rs.randint(18, 45, n)
nxt = rs.random_sample()
def _next_after(k):
    r = np.random.RandomState(42)
    r.randint(0, 2**32, size=k, dtype=np.uint32)   # k single 32-bit words
    return r.random_sample()


words = [k for k in range(2400, 2700) if _next_after(k) == nxt]
same = all(np.array_equal(np.random.RandomState(7).choice(np.arange(k), 50), np.random.RandomState(7).randint(0, k, 50))
           for k in (2, 3, 4))
print(f"9. Stream bookkeeping. After the two draws of 1000 values before BMI (symptoms type, Age), the "
      f"stream has consumed {words} 32-bit words, so BMI starts at double number "
      f"{(words[0] - 1) // 2 if words else None} of the stream after one skipped word "
      f"(the screen's block numpy_legacy:uniform:w1, positions 1261-2260). "
      f"np.random.choice(options, n) equals np.random.randint(0, len(options), n) for 2, 3 and 4 options: {same}.")
