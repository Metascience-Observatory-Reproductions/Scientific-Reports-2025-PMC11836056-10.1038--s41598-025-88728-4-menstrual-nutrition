# Reproducing data in "Hybrid Greylag Goose deep learning with layered sparse network for women nutrition recommendation during menstrual cycle" with a random number generator

## Summary

- All 21 data columns of Supplementary Information 1 (`41598_2025_88728_MOESM1_ESM.xlsx`, Sheet1: 1000 rows) are reproduced cell by cell, 21,000 of 21,000, by one NumPy program that seeds once with `np.random.seed(42)` and draws the columns in sheet order, one whole column at a time.
- The recipe is `np.random.choice` for the 10 text columns and the four (Category) columns, `np.random.randint` for Age, Cycle Day and the four nutrient amounts, and `np.random.uniform(18.5, 35)` for BMI. The automated screen found only the BMI column; the rest was found by reconstructing the program.
- The paper's Data collection section says "the real-time data was collected through in-depth discussions with consultants in menstrual health and nutrition", and gives 2000 samples. It does not say the spreadsheet values were simulated.
- The sheet also disagrees with the paper's own description of the data (rows, BMI and age ranges, coding of stress and symptoms, nutrient classes). The paper's description fits the second supplementary file (200 rows) better, and no generator in the screened index reproduces that file.

## Paper

E. Logapriya, Surendran Rajendran and Mohammad Zakariah, "Hybrid Greylag Goose deep learning with layered sparse network for women nutrition recommendation during menstrual cycle", *Scientific Reports* 15, article 5959 (2025).
DOI: [10.1038/s41598-025-88728-4](https://doi.org/10.1038/s41598-025-88728-4). Europe PMC: [PMC11836056](https://europepmc.org/article/PMC/PMC11836056).

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## Dataset

The paper's tables report model performance, not data. The values here are the supplementary dataset used to train the model. The paper's Data collection section (Results and discussion) says:

> "For experimentation, the real-time data was collected through in-depth discussions with consultants in menstrual health and nutrition."

and "The collected data comprises of 2000 samples that are used for deep learning model training." It describes the columns: "BMI (18.5–30.5), age of persons from 18 to 50, level of stress from 0 (no stress) to 3 (severe stress), menstrual cycle day 1 to 28", symptoms "rated from 0 to 3", and nutrient classes "moderate, low, or high" with stated cut-offs (for example, iron "class low indicates to a low requirement of 0–10 mg daily").

The Data availability statement lists six public sources (Hugging Face, Kaggle and Clue pages) and then: "Extracted Dataset from the above Available Datasets (1) menstrual_symptoms_dataset 1.xlsx (Upload as Supplementary material) (2) Women nutrition recommendation data 2.csv (Upload as Supplementary material)." The Declarations say "publicly available datasets were utilized for specifically datasets from Kaggle." The two supplementary files are `41598_2025_88728_MOESM1_ESM.xlsx` (the one reproduced here) and `41598_2025_88728_MOESM2_ESM.csv`. The sentence in the Abstract "The Python platform is used for the simulation of collected data" appears to refer to running the model, and nothing in the article says the data were generated.

## Finding

The recipe below regenerates Sheet1. It is written in Python because the paper says the model "is implemented using python programming language".

```python
import numpy as np

np.random.seed(42)   # seeded once; the columns below draw from the stream in sheet order
n = 1000

data = {}
data["Menstruation symptoms type"] = np.random.choice(["PMS", "Menstruation", "Ovulation"], n)
data["Age"] = np.random.randint(18, 45, n)                    # 18 to 44
data["BMI"] = np.random.uniform(18.5, 35, n).round(1)         # printed to 1 decimal
data["Stress Level"] = np.random.choice(["Low", "Moderate", "High"], n)
data["Cycle Day"] = np.random.randint(1, 29, n)               # 1 to 28
data["Cycle Phase"] = np.random.choice(["Follicular", "Ovulatory", "Luteal", "Menstrual"], n)
data["Fatigue"] = np.random.choice(["Low", "Moderate", "High"], n)
data["Cramps"] = np.random.choice(["None", "Mild", "Moderate", "Severe"], n)
data["Mood Swings"] = np.random.choice(["None", "Low", "Moderate", "High"], n)
data["Bloating"] = np.random.choice(["None", "Mild", "Moderate", "Severe"], n)
data["Headaches"] = np.random.choice(["None", "Mild", "Moderate", "Severe"], n)
data["Acne"] = np.random.choice(["None", "Mild", "Moderate", "Severe"], n)
data["Breast Tenderness"] = np.random.choice(["Yes", "No"], n)
data["Calcium (mg/day)"] = np.random.randint(800, 1300, n)    # 800 to 1299
data["Iron (mg/day)"] = np.random.randint(10, 25, n)          # 10 to 24
data["Vitamin D (IU/day)"] = np.random.randint(400, 800, n)   # 400 to 799
data["Magnesium (mg/day)"] = np.random.randint(250, 400, n)   # 250 to 399
data["Calcium (Category)"] = np.random.choice(["Deficient", "Sufficient"], n)
data["Iron (Category)"] = np.random.choice(["Deficient", "Sufficient"], n)
data["Vitamin D (Category)"] = np.random.choice(["Deficient", "Sufficient"], n)
data["Magnesium (Category)"] = np.random.choice(["Deficient", "Sufficient"], n)

for name, values in data.items():
    print(name, list(values[:4]))
```

`replay.py` runs the same recipe and compares it with the published values.

- **Ranges and distributions.** Uniform integers for Age (18-44), Cycle Day (1-28), Calcium (800-1299 mg/day), Iron (10-24), Vitamin D (400-798 IU/day) and Magnesium (250-399); uniform BMI in [18.5, 35); equal-probability choices for every text column.
- **One program.** The columns follow each other in the stream in sheet order. The screen's BMI block (`numpy_legacy:uniform:w1`, seed 42, stream positions 1261-2260) sits exactly where the two earlier columns (symptoms type, Age) leave the stream.
- **Derived columns.** None. The four (Category) columns are drawn independently at the end and are not computed from the nutrient amounts (supporting observation 5).
- **Sample ID** is 1..1000 and takes no draws.
- **The paper does not say** the values were simulated. It describes them as collected data; whether that description fits this spreadsheet is the point to judge.

Run it: `python replay.py` writes `compare.csv` and prints, as its last line:

```
21000 of 21000 published cells reproduced exactly (21 columns x 1000 rows; BMI at 1 decimal; Sample ID excluded).
```

## Published vs generated values

From `compare.csv` (first four and last two rows, 10 of the 21 columns; BMI generated is shown rounded to one decimal as printed; the sheet stores a whole-number BMI such as 21 as `21`, the generated value is `21.0`; the unrounded draws are in `compare.csv`):

<table>
<tr><th rowspan="2">Sample ID</th><th colspan="2">Menstruation symptoms type</th><th colspan="2">Age</th><th colspan="2">BMI</th><th colspan="2">Stress Level</th><th colspan="2">Cycle Day</th><th colspan="2">Cycle Phase</th><th colspan="2">Calcium (mg/day)</th><th colspan="2">Iron (mg/day)</th><th colspan="2">Vitamin D (IU/day)</th><th colspan="2">Magnesium (mg/day)</th></tr>
<tr><th>pub.</th><th>gen.</th><th>pub.</th><th>gen.</th><th>pub.</th><th>gen.</th><th>pub.</th><th>gen.</th><th>pub.</th><th>gen.</th><th>pub.</th><th>gen.</th><th>pub.</th><th>gen.</th><th>pub.</th><th>gen.</th><th>pub.</th><th>gen.</th><th>pub.</th><th>gen.</th></tr>
<tr><td>1</td><td>Ovulation</td><td>Ovulation</td><td>40</td><td>40</td><td>25.6</td><td>25.6</td><td>High</td><td>High</td><td>22</td><td>22</td><td>Luteal</td><td>Luteal</td><td>876</td><td>876</td><td>21</td><td>21</td><td>691</td><td>691</td><td>353</td><td>353</td></tr>
<tr><td>2</td><td>PMS</td><td>PMS</td><td>20</td><td>20</td><td>34.7</td><td>34.7</td><td>Moderate</td><td>Moderate</td><td>4</td><td>4</td><td>Luteal</td><td>Luteal</td><td>1087</td><td>1087</td><td>10</td><td>10</td><td>736</td><td>736</td><td>376</td><td>376</td></tr>
<tr><td>3</td><td>Ovulation</td><td>Ovulation</td><td>36</td><td>36</td><td>21</td><td>21.0</td><td>Low</td><td>Low</td><td>7</td><td>7</td><td>Luteal</td><td>Luteal</td><td>1292</td><td>1292</td><td>17</td><td>17</td><td>743</td><td>743</td><td>304</td><td>304</td></tr>
<tr><td>4</td><td>Ovulation</td><td>Ovulation</td><td>25</td><td>25</td><td>26.2</td><td>26.2</td><td>Moderate</td><td>Moderate</td><td>16</td><td>16</td><td>Follicular</td><td>Follicular</td><td>846</td><td>846</td><td>16</td><td>16</td><td>785</td><td>785</td><td>250</td><td>250</td></tr>
<tr><td colspan="21">...</td></tr>
<tr><td>999</td><td>Ovulation</td><td>Ovulation</td><td>19</td><td>19</td><td>26.2</td><td>26.2</td><td>High</td><td>High</td><td>10</td><td>10</td><td>Menstrual</td><td>Menstrual</td><td>1193</td><td>1193</td><td>14</td><td>14</td><td>767</td><td>767</td><td>262</td><td>262</td></tr>
<tr><td>1000</td><td>PMS</td><td>PMS</td><td>41</td><td>41</td><td>20.8</td><td>20.8</td><td>High</td><td>High</td><td>17</td><td>17</td><td>Follicular</td><td>Follicular</td><td>1111</td><td>1111</td><td>18</td><td>18</td><td>617</td><td>617</td><td>395</td><td>395</td></tr>
</table>

## Supporting observations (`python checks.py`)

1. **Size.** 1000 rows, against "2000 samples" in the paper.
2. **Ranges.** BMI runs 18.5-35.0, with 263 of 1000 values above the 30.5 the paper gives as the upper limit; Age runs 18-44, against "18 to 50". Stress Level and the symptom columns hold words (Low/Moderate/High, None/Mild/Moderate/Severe), not the 0-3 ratings the paper describes. Cycle Phase has Ovulatory, where the paper lists ovulation.
3. **Uniformity.** The 14 text columns have counts close to equal. The largest chi-square is 9.2 on 3 df (Cramps). Age, Cycle Day and the nutrient amounts are flat over their ranges (for example, Calcium chi-square 4.0 on 9 df over 10 bins).
4. **Independence.** The largest absolute correlation among the seven numeric columns is 0.062. Cycle Phase is spread over all four weeks of the cycle (Menstrual 60, 50, 72 and 83 rows in days 1-7, 8-14, 15-21 and 22-28). Symptoms type against cycle phase gives chi-square 6.0 on 6 df.
5. **Categories vs values.** The (Category) columns are Deficient/Sufficient, not the paper's low/moderate/high, and are unrelated to the amounts. For Calcium, 261 of 501 values at or below the median and 252 of 499 above it are Sufficient. The Sufficient and Deficient ranges overlap almost completely for all four nutrients (Iron: both 10-24).
6. **No repeated rows.** All 1000 (Age, BMI, Cycle Day, Calcium) combinations are distinct.
9. **Stream bookkeeping.** The two columns before BMI consume 2523 32-bit words, which is where the screen's BMI block starts.

## Supplementary Information 2

`41598_2025_88728_MOESM2_ESM.csv` (CC BY-NC-ND, from the PMC Open Access bucket; kept in the gitignored `sources/`) has 200 rows. It matches the paper's description far better: stress and symptoms are 0-3 integers, BMI is 18.62-29.92, age 18-49, cycle day 1-28, classes are Low/Moderate/High. `rngdetect screen --gpu --deep` on all 215 numeric columns found no generator match (`screen/`, 0 hits). Its classes follow the value ranges but not the paper's stated cut-offs (`checks.py` item 8): for example, they agree with those cut-offs in only 48 of 200 rows for Vitamin D and 120 of 200 for Calcium. It shares no (Age, BMI) pair with the 1000-row sheet.

## Not explained

- **The 200-row file** is not reproduced by any generator in the screened index; whether it was drawn another way (another seed, another library, a different draw order) or was not generated is not established.
- **1000 versus 2000 rows.** Neither supplementary file has the 2000 samples the paper reports; 1000 + 200 does not make 2000.
- **Why the supplementary 1000-row sheet differs from the paper's description** (ranges, coding, classes) is not explained. The paper might describe a different data version.
- **Data availability.** The public sources named are not checked here, so whether the 1000-row sheet derives from any of them is not established.
- Choosing `choice` with a list order such as PMS, Menstruation, Ovulation is inferred from the data; a different construction giving the same stream could exist.

## Open checks

- Search for an earlier version of the work (thesis, preprint or conference paper by the authors) with the same table; not done.
- Compare the model results in the paper (accuracy 97.52%, RMSE 0.5385) with a run on the 1000-row data; not done, and the code is not available.
- Ask whether real-time data collected through discussions with consultants can describe a table of this kind; that is for a person to judge.

## Technical notes

- `np.random.choice(options, n)` without probabilities equals `np.random.randint(0, len(options), n)` in NumPy's legacy generator (verified for 2, 3 and 4 options in `checks.py` item 9), so every text column consumes one masked 32-bit draw per value, with rejection.
- The screen labels BMI `numpy_legacy:uniform:w1`: one 32-bit word, then doubles (two words each). The 1000 symptoms-type draws and the 1000 Age draws before BMI consume 2523 words in all, so BMI starts at double 1261 after the one-word offset. The integer and text columns are not affine images of a uniform stream, which is why the screen did not report them.

## Status

- Found with `rngdetect` version 0.1.0 (PMC Open Access supplementary-spreadsheet screen, 2026-11-13).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.
- This repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## About this reproduction

> This repository documents one paper. A short script reproduces values that the paper
> presents as data or results exactly from a standard random-number generator with a
> well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the
> authors probably used that language), so you do not need to trust any detection tool: run
> them and compare the output with the published values.
>
> The match was replayed independently and reviewed against the paper's text. The scripts and
> this write-up were prepared with AI assistance (Claude Sonnet 5.5); `replay.py` fails unless every
> cell it reports as reproduced equals the published value, and any published cell that does
> not reproduce is listed under "Not explained".
>
> **Reading it.** A reproduced column shows that the published numbers equal a generator's
> output. It does not show how they got there. There can be innocent explanations, such as a
> placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
> anonymisation. The sections above state what the paper says about the values and what is
> still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | 41598_2025_88728_MOESM1_ESM.xlsx [Sheet1], column 'BMI' | `np.random.seed(42)`, then `np.random.randint(0, 2**16)`, then `18.5 + 16.5 * np.random.random_sample(2261)` | — | 1261–2260 | 1000 of 1000 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `README.md` | this write-up |
| `moesm1_sheet1.csv` | Sheet1 of Supplementary Information 1, transcribed cell by cell |
| `replay.py` | regenerates the 21 columns with NumPy and compares every cell; writes `compare.csv` |
| `compare.csv` | published, generated and diff for each cell (`Sample ID`, then three columns per data column) |
| `checks.py` | the supporting observations above |
| `screen/` | saved `rngdetect screen` output for the 200-row file |
| `requirements.txt` | `numpy` |
| `sources/` | the two downloaded supplementary files; gitignored, not committed. File 2 comes from `https://pmc-oa-opendata.s3.amazonaws.com/PMC11836056.1/41598_2025_88728_MOESM2_ESM.csv` |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python replay.py
python checks.py
cd rngdetect_replay_kit && python replay.py
```

**Funding stated** (Acknowledgements). "The authors extend their appreciation to King Saud University for funding the publication of this research through the Researchers Supporting Project number (RSPD2025R1107), King Saud University, Riyadh, Saudi Arabia."
