/* ======================================================================
   DATA-DRIVEN EARLY WARNING SYSTEM FOR AGRICULTURAL (RICE) DISTRESS
   IN RAIN-FED DISTRICTS OF INDIA  -  FULL PIPELINE (SAS Studio + PROC PYTHON)

   Input : WORK.ICRISAT_DATA  (imported from crop_data.xls)
   Output: charts (PNG), prediction / district / state tables (CSV and
           WORK.AGRI_* SAS tables), console report.

   Pipeline
     1  Load and inspect
     2  Clean and validate
     3  Build the rice-yield-decline target (yield < 80% of prior 3-yr mean)
     4  Rain-fed district filter (irrigation-ratio rule)
     5  EDA charts
     6  Leakage-safe feature engineering (4 forecast stages)
     7  Chronological split, model comparison, threshold selection
     8  One-time test evaluation + naive baselines + accuracy target check
     9  District / state risk summaries and charts
    10 Limitations

   Edit ONLY the CONFIGURATION block below.
   ====================================================================== */

proc python;
submit;

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, f1_score, average_precision_score, roc_auc_score,
    confusion_matrix, precision_recall_curve
)

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)


# ======================================================================
# CONFIGURATION
# ======================================================================
SOURCE_TABLE = "WORK.ICRISAT_DATA"

DISTRICT_CODE = "Dist Code"
DISTRICT_NAME = "Dist Name"
STATE_NAME = "State Name"
STATE_CODE = "State Code"
YEAR_COLUMN = "Year"
RICE_YIELD = "RICE YIELD (Kg per ha)"
RICE_AREA = "RICE AREA (1000 ha)"
AGRICULTURAL_LABOUR = "TOTAL AGRICULTURAL LABOUR POPULA"

OUTPUT_DIR = os.getcwd()          # change to a writable folder if needed

DISTRESS_THRESHOLD = 0.80         # distress if yield < 80% of prior 3-yr mean
MISSINGNESS_THRESHOLD = 50        # percent
TRAIN_END = 2006                  # train  : Year <= 2006
VALID_END = 2009                  # valid  : 2007-2009 ; test: >= 2010

# Sentinel handling: in this dataset -1 appears ONLY in the fertiliser and
# gross-irrigated-area columns below (checked on the file), consistent with
# the ICRISAT convention that -1 = missing.  Set False to keep raw values.
CONVERT_SENTINELS = True
SENTINEL_COLUMNS = [
    "NITROGEN CONSUMPTION (tons)",
    "PHOSPHATE CONSUMPTION (tons)",
    "POTASH CONSUMPTION (tons)",
    "TOTAL FERTILISER CONSUMPTION (to",
    "GROSS IRRIGATED AREA (1000 ha)"
]

# Rain-fed rule: district's mean (gross irrigated / gross cropped area)
# over the TRAINING years is below this ratio.
RESTRICT_TO_RAINFED = True
RAINFED_MAX_IRRIGATION_RATIO = 0.40
MIN_ROWS_AFTER_RAINFED_FILTER = 500

# Weather is available "through" this calendar month of the crop year.
# (Assumes Year = crop year and climate columns are Jan-Dec of that year.)
PRE_SOWING_THROUGH = 5      # Jan-May weather, before kharif sowing
IN_SEASON_THROUGH = 8       # Jan-Aug weather
PRE_HARVEST_THROUGH = 9     # Jan-Sep weather (incl. Rainy JUN-SEP)

# Alert rule:
#   "alert_budget"      -> each year, flag the top ALERT_BUDGET share of
#                          district-years by predicted risk (default)
#   "f1" / "balanced_accuracy" / "accuracy" -> threshold tuned on VALIDATION
THRESHOLD_OBJECTIVE = "alert_budget"
ALERT_BUDGET = 0.20

# Compact features: prior-year weather only (lag 1), full lag history only
# for rice variables, current-year weather as district anomalies.
COMPACT_FEATURES = True

# Missing-value strategies compared on copies of the data (df_mean,
# df_median, df_knn).  Imputers are fitted on TRAINING rows only.
IMPUTATION_STRATEGIES = ["mean", "median", "knn"]
KNN_NEIGHBORS = 5
MASK_FRACTION = 0.10          # share of known cells hidden to test imputers
SAVE_IMPUTED_COPIES = False   # True -> also write df_mean/median/knn CSVs

# Map-ready state names / ISO codes for Tableau and Power BI
STATE_MAP = {
    "Andhra Pradesh": ("Andhra Pradesh", "IN-AP"), "Assam": ("Assam", "IN-AS"),
    "Bihar": ("Bihar", "IN-BR"), "Chhattisgarh": ("Chhattisgarh", "IN-CT"),
    "Gujarat": ("Gujarat", "IN-GJ"), "Haryana": ("Haryana", "IN-HR"),
    "Himachal Pradesh": ("Himachal Pradesh", "IN-HP"),
    "Jharkhand": ("Jharkhand", "IN-JH"), "Karnataka": ("Karnataka", "IN-KA"),
    "Kerala": ("Kerala", "IN-KL"), "Madhya Pradesh": ("Madhya Pradesh", "IN-MP"),
    "Maharashtra": ("Maharashtra", "IN-MH"), "Orissa": ("Odisha", "IN-OR"),
    "Punjab": ("Punjab", "IN-PB"), "Rajasthan": ("Rajasthan", "IN-RJ"),
    "Tamil Nadu": ("Tamil Nadu", "IN-TN"), "Telangana": ("Telangana", "IN-TG"),
    "Uttar Pradesh": ("Uttar Pradesh", "IN-UP"),
    "Uttarakhand": ("Uttarakhand", "IN-UT"),
    "West Bengal": ("West Bengal", "IN-WB")
}
TARGET_ACCURACY = 0.85
RANDOM_STATE = 42
MODEL_NAMES = ["Logistic Regression", "Random Forest", "Gradient Boosting"]


# ======================================================================
# HELPERS
# ======================================================================
def section(title):
    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def find_col(columns, tokens, exclude=()):
    for c in columns:
        u = str(c).upper()
        if all(t in u for t in tokens) and not any(e in u for e in exclude):
            return c
    return None


def save_fig(name):
    path = os.path.join(OUTPUT_DIR, name)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print("Saved chart:", path)


def save_csv(frame, name):
    path = os.path.join(OUTPUT_DIR, name)
    frame.to_csv(path, index=False)
    print("Saved table:", path)


# ======================================================================
# STEP 1: LOAD AND INSPECT
# ======================================================================
section("STEP 1: LOAD AND INSPECT")

df_raw = SAS.sd2df(SOURCE_TABLE).copy()


def resolve(name):
    """SAS truncates names to 32 characters; match on the first 32."""
    for c in df_raw.columns:
        if c == name or str(c)[:32] == name[:32]:
            return c
    return name


RICE_YIELD = resolve(RICE_YIELD)
RICE_AREA = resolve(RICE_AREA)
AGRICULTURAL_LABOUR = resolve(AGRICULTURAL_LABOUR)

print("Rows:", df_raw.shape[0], "| Columns:", df_raw.shape[1])
print("Exact duplicate rows:", int(df_raw.duplicated().sum()))

required = [DISTRICT_CODE, DISTRICT_NAME, STATE_NAME, YEAR_COLUMN, RICE_YIELD]
missing_required = [c for c in required if c not in df_raw.columns]
if missing_required:
    raise ValueError("Required columns missing: " + str(missing_required))

print("Districts:", df_raw[DISTRICT_CODE].nunique(),
      "| States:", df_raw[STATE_NAME].nunique())

miss = (df_raw.isna().mean() * 100).round(2)
miss = miss[miss > 0].sort_values(ascending=False)
print("\nTop 15 columns by missingness (%):")
print(miss.head(15).to_string())


# ======================================================================
# STEP 2: CLEAN AND VALIDATE
# ======================================================================
section("STEP 2: CLEAN AND VALIDATE")

df = df_raw.drop_duplicates().copy()

text_cols = [DISTRICT_NAME, STATE_NAME]
for c in df.columns:
    if c not in text_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

df[STATE_NAME] = df[STATE_NAME].fillna("Unknown")

bad_id = (
    df[DISTRICT_CODE].isna()
    | df[DISTRICT_NAME].isna()
    | df[YEAR_COLUMN].isna()
    | (df[YEAR_COLUMN] != np.floor(df[YEAR_COLUMN]))
)
print("Rows removed for invalid identifiers/years:", int(bad_id.sum()))
df = df.loc[~bad_id].copy()
df[YEAR_COLUMN] = df[YEAR_COLUMN].astype(int)

dup_keys = int(df.duplicated(subset=[DISTRICT_CODE, YEAR_COLUMN]).sum())
print("Duplicate district-year keys:", dup_keys)
if dup_keys > 0:
    raise ValueError("Duplicate district-year keys exist. Resolve them "
                     "(do not silently aggregate) before building targets.")

df = df.sort_values([DISTRICT_CODE, YEAR_COLUMN]).reset_index(drop=True)

# Sentinel report
sentinel_report = []
for c in df.select_dtypes(include=[np.number]).columns:
    n = int((df[c] == -1).sum())
    if n > 0 and "TEMP" not in str(c).upper():
        sentinel_report.append((c, n))
sentinel_report.sort(key=lambda x: -x[1])
print("\nColumns containing -1 (verify meaning in documentation):")
for c, n in sentinel_report[:15]:
    print("  ", c, "->", n)

if CONVERT_SENTINELS:
    sentinel_keys = [x[:32] for x in SENTINEL_COLUMNS]
    for c in df.columns:
        if str(c)[:32] in sentinel_keys:
            n = int((df[c] == -1).sum())
            df.loc[df[c] == -1, c] = np.nan
            print("Converted -1 to missing in", c, ":", n)
else:
    print("-1 values retained (CONVERT_SENTINELS = False).")

# High-missingness labour column
if AGRICULTURAL_LABOUR in df.columns:
    pct = df[AGRICULTURAL_LABOUR].isna().mean() * 100
    print("\n" + AGRICULTURAL_LABOUR, "missing %:", round(pct, 2))
    if pct > MISSINGNESS_THRESHOLD:
        df = df.drop(columns=[AGRICULTURAL_LABOUR])
        print("Column dropped (above threshold).")

# District continuity checks
names_per_code = df.groupby(DISTRICT_CODE)[DISTRICT_NAME].nunique()
print("\nDistrict codes with more than one name:", int((names_per_code > 1).sum()))
prev_year = df.groupby(DISTRICT_CODE)[YEAR_COLUMN].shift(1)
print("Year gaps within districts:",
      int((prev_year.notna() & (df[YEAR_COLUMN] - prev_year != 1)).sum()))

print("Clean shape:", df.shape)


# ======================================================================
# STEP 3: TARGET  (rice-yield decline proxy)
# ======================================================================
section("STEP 3: TARGET CREATION")

g = df.groupby(DISTRICT_CODE, sort=False)
y_cur = df[RICE_YIELD]

hist_parts = []
consecutive = pd.Series(True, index=df.index)
for k in (1, 2, 3):
    hist_parts.append(g[RICE_YIELD].shift(k))
    consecutive &= (df[YEAR_COLUMN] - g[YEAR_COLUMN].shift(k) == k)

hist = pd.concat(hist_parts, axis=1)
hist_valid = consecutive & (hist > 0).all(axis=1)
baseline = hist.mean(axis=1)

# A zero yield is a valid (severe) observation only when rice area is
# positive; otherwise the district simply did not grow rice that year.
if RICE_AREA in df.columns:
    cur_valid = (y_cur > 0) | ((y_cur == 0) & (df[RICE_AREA] > 0))
else:
    print("WARNING: rice-area column not found; zero yields treated as invalid.")
    cur_valid = y_cur > 0

target_valid = hist_valid & cur_valid
df["rice_3yr_avg"] = baseline.where(target_valid)
df["rice_distress"] = np.where(
    target_valid, (y_cur < DISTRESS_THRESHOLD * baseline).astype(float), np.nan
)

n_valid = int(target_valid.sum())
n_dist = int((df["rice_distress"] == 1).sum())
print("Rows with valid target:", n_valid, "| unlabeled:", len(df) - n_valid)
print("Distress cases:", n_dist, "| rate:",
      round(100 * n_dist / max(n_valid, 1), 2), "%")


# ======================================================================
# STEP 4: RAIN-FED FILTER
# ======================================================================
section("STEP 4: RAIN-FED DISTRICT CLASSIFICATION")

irr_col = find_col(df.columns, ["GROSS", "IRRIGATED", "AREA"])
gca_col = find_col(df.columns, ["GROSS", "CROPPED", "AREA"])
rainfed_codes = None

if irr_col and gca_col:
    tr = df.loc[df[YEAR_COLUMN] <= TRAIN_END, [DISTRICT_CODE, irr_col, gca_col]]
    ok = (tr[irr_col] >= 0) & (tr[gca_col] > 0)
    ratio = (tr.loc[ok, irr_col] / tr.loc[ok, gca_col]).groupby(
        tr.loc[ok, DISTRICT_CODE]
    ).mean()
    rainfed_codes = set(ratio.index[(ratio < RAINFED_MAX_IRRIGATION_RATIO).values])
    print("Irrigation ratio columns:", irr_col, "/", gca_col)
    print("Districts with a computable ratio:", len(ratio))
    print("Classified rain-fed (ratio <", RAINFED_MAX_IRRIGATION_RATIO, "):",
          len(rainfed_codes))
else:
    print("WARNING: gross irrigated / gross cropped area columns not found; "
          "rain-fed filter cannot be applied.")

df["rainfed_district"] = (
    df[DISTRICT_CODE].isin(rainfed_codes) if rainfed_codes is not None else True
)


# ======================================================================
# STEP 5: EDA CHARTS
# ======================================================================
section("STEP 5: EXPLORATORY DATA ANALYSIS")

print(df[RICE_YIELD].describe().round(2).to_string())

annual = df.loc[df[RICE_YIELD] > 0].groupby(YEAR_COLUMN)[RICE_YIELD].mean()
rate = df.loc[df["rice_distress"].notna()].groupby(YEAR_COLUMN)["rice_distress"].mean() * 100

fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(annual.index, annual.values, marker="o", label="Mean rice yield (kg/ha)")
ax.set_xlabel("Year")
ax.set_ylabel("Mean rice yield (kg/ha)")
ax2 = ax.twinx()
ax2.bar(rate.index, rate.values, alpha=0.25, color="tab:red", label="Distress rate (%)")
ax2.set_ylabel("Distress rate (%)")
ax.set_title("Rice yield trend and share of district-years in distress")
ax.grid(True, alpha=0.3)
save_fig("01_yield_trend_and_distress_rate.png")

top_miss = (df.isna().mean() * 100).sort_values(ascending=False).head(20)
plt.figure(figsize=(9, 6))
plt.barh(top_miss.index[::-1], top_miss.values[::-1])
plt.xlabel("Missing (%)")
plt.title("Top 20 columns by missingness")
save_fig("02_missingness.png")

state_yield = (
    df.loc[df[RICE_YIELD] > 0].groupby(STATE_NAME)[RICE_YIELD].mean()
    .sort_values(ascending=False).head(15)
)
plt.figure(figsize=(9, 6))
plt.barh(state_yield.index[::-1], state_yield.values[::-1])
plt.xlabel("Mean rice yield (kg/ha)")
plt.title("Mean rice yield by state (top 15)")
save_fig("03_state_yield.png")


# ======================================================================
# STEP 6: FEATURE ENGINEERING (leakage-safe)
# ======================================================================
section("STEP 6: FEATURE ENGINEERING")

ID_COLS = [c for c in [DISTRICT_CODE, DISTRICT_NAME, STATE_NAME, YEAR_COLUMN, STATE_CODE]
           if c in df.columns]
LABEL_COLS = ["rice_3yr_avg", "rice_distress"]

base_cols = [
    c for c in df.columns
    if c not in ID_COLS + LABEL_COLS + ["rainfed_district"]
    and pd.api.types.is_numeric_dtype(df[c])
]
print("Base numeric columns:", len(base_cols))

g = df.groupby(DISTRICT_CODE, sort=False)

# 6.1 Lags 1-3 (only if the source row is exactly k calendar years earlier).
# Lagged RICE YIELD is included on purpose: prior-year yield is known
# before the forecast date.  Same-year yield/production never is.
lag_parts = []
for k in (1, 2, 3):
    shifted = g[base_cols].shift(k)
    gap = (df[YEAR_COLUMN] - g[YEAR_COLUMN].shift(k)) != k
    shifted.loc[gap.values, :] = np.nan
    shifted.columns = [str(c) + "__lag" + str(k) for c in base_cols]
    lag_parts.append(shifted)
lag_df = pd.concat(lag_parts, axis=1)

# 6.2 Derived history features
y1 = lag_df[RICE_YIELD + "__lag1"]
y2 = lag_df[RICE_YIELD + "__lag2"]
y3 = lag_df[RICE_YIELD + "__lag3"]
y123 = pd.concat([y1, y2, y3], axis=1)
y23 = pd.concat([y2, y3], axis=1)

derived = pd.DataFrame(index=df.index)
derived["yield_mean_prev3"] = y123.mean(axis=1, skipna=False)
derived["yield_lag1_vs_prev2_3"] = y1 / y23.mean(axis=1, skipna=False)
derived["yield_cv_prev3"] = (
    y123.std(axis=1, ddof=0, skipna=False) / derived["yield_mean_prev3"]
)
# Share of this district's earlier years that were distress years
# (labels of year t-1 are known at the start of year t).
derived["prior_distress_rate"] = g["rice_distress"].transform(
    lambda s: s.shift(1).expanding().mean()
)

# 6.3 State indicators
state_dummies = pd.get_dummies(df[STATE_NAME], prefix="state", dtype=float)

# 6.4 Current-year weather, available only up to the stage's cut-off month.
# Column names here use "PERCIPITATION" (sic) and 32-character truncation in
# SAS, so families are matched on short tokens.
MONTH_MAP = {"JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
             "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12}
SEASON_END = {"WINTER": 2, "SUMMER": 5, "RAINY": 9, "AUTUMN": 12}
WEATHER_FAMILIES = ["MAXIMUM TEMP", "MINIMUM TEMP", "PERCIP",
                    "EVAPOTRANS", "WINDSPEED"]


def weather_end_month(col):
    """Last calendar month covered by a weather column, or None."""
    u = str(col).upper()
    if not any(f in u for f in WEATHER_FAMILIES):
        return None
    first = u.split()[0]
    if first in SEASON_END:
        return SEASON_END[first]
    return MONTH_MAP.get(first[:3])


def weather_cols_through(max_month):
    out = []
    for c in base_cols:
        em = weather_end_month(c)
        if em is not None and em <= max_month:
            out.append(c)
    return out


all_weather = weather_cols_through(PRE_HARVEST_THROUGH)
cur_weather = df[all_weather].copy()
cur_weather.columns = ["cur__" + str(c) for c in all_weather]

# Anomalies relative to each district's climate in TRAINING years only.
in_train = df[YEAR_COLUMN] <= TRAIN_END
clim = df.loc[in_train].groupby(DISTRICT_CODE)[all_weather].mean()
mu = clim.reindex(df[DISTRICT_CODE]).to_numpy()
weather_anom = pd.DataFrame(
    df[all_weather].to_numpy() - mu, index=df.index,
    columns=["anom__" + str(c) for c in all_weather]
)


def rain_window(start_m, end_m, tag):
    """Total / anomaly / ratio of monthly precipitation in a month window."""
    rc = []
    for c in base_cols:
        u = str(c).upper()
        first = u.split()[0]
        if "PERCIP" in u and first not in SEASON_END:
            mth = MONTH_MAP.get(first[:3])
            if mth is not None and start_m <= mth <= end_m:
                rc.append(c)
    out = pd.DataFrame(index=df.index)
    if len(rc) >= 2:
        s_ = df[rc].sum(axis=1, min_count=len(rc))
        cl = s_[in_train].groupby(df.loc[in_train, DISTRICT_CODE]).mean()
        m_ = df[DISTRICT_CODE].map(cl)
        out["rain_total_" + tag] = s_
        out["rain_anomaly_" + tag] = s_ - m_
        out["rain_ratio_" + tag] = s_ / m_
    return out


rain_pre = rain_window(1, PRE_SOWING_THROUGH, "JanMay")
rain_in = rain_window(6, IN_SEASON_THROUGH, "JunAug")
rain_ph = rain_window(6, PRE_HARVEST_THROUGH, "JunSep")

print("Weather columns usable through May / Aug / Sep:",
      len(weather_cols_through(PRE_SOWING_THROUGH)),
      len(weather_cols_through(IN_SEASON_THROUGH)),
      len(weather_cols_through(PRE_HARVEST_THROUGH)))

feat = pd.concat(
    [df[ID_COLS + LABEL_COLS + ["rainfed_district"]],
     lag_df, derived, state_dummies, cur_weather, weather_anom,
     rain_pre, rain_in, rain_ph],
    axis=1
)

def keep_lag(col):
    base, lag = col.rsplit("__lag", 1)
    if not COMPACT_FEATURES:
        return True
    if "RICE" in base.upper():
        return True
    return lag == "1"


lag_keep = [c for c in lag_df.columns if keep_lag(c)]
pre_cols = lag_keep + list(derived.columns) + list(state_dummies.columns)


def stage_cols(through, rain_frames):
    cols = weather_cols_through(through)
    out = list(pre_cols)
    if not COMPACT_FEATURES:
        out += ["cur__" + str(c) for c in cols]
    out += ["anom__" + str(c) for c in cols]
    for fr in rain_frames:
        out += list(fr.columns)
    return out


stages = {"Prior-year only": pre_cols}
if weather_cols_through(PRE_SOWING_THROUGH):
    stages["Pre-sowing (+Jan-May weather)"] = stage_cols(
        PRE_SOWING_THROUGH, [rain_pre])
if weather_cols_through(IN_SEASON_THROUGH):
    stages["In-season (+Jan-Aug weather)"] = stage_cols(
        IN_SEASON_THROUGH, [rain_pre, rain_in])
if weather_cols_through(PRE_HARVEST_THROUGH):
    stages["Pre-harvest (+Jan-Sep weather)"] = stage_cols(
        PRE_HARVEST_THROUGH, [rain_pre, rain_in, rain_ph])
if len(stages) == 1:
    print("NOTE: no weather columns recognised; only the prior-year stage runs.")

for name, cols in stages.items():
    print("Stage:", name, "| candidate features:", len(cols))

print("Excluded from every predictor set: same-year rice yield, same-year")
print("production/area, rice_3yr_avg, rice_distress, identifiers.")


# ======================================================================
# STEP 6B: UNDERSTAND THE MISSING DATA BEFORE IMPUTING
# ======================================================================
section("STEP 6B: UNDERSTANDING MISSING DATA")

miss_pct = df[base_cols].isna().mean() * 100
cols_with_missing = [c for c in base_cols if miss_pct[c] > 0]
print("Columns with any missing values:", len(cols_with_missing),
      "of", len(base_cols))

# Which columns are missing for exactly the same rows?  Identical
# patterns mean whole variable families are absent for a district-year,
# so they cannot be rebuilt from one another.
pattern = df[cols_with_missing].isna()
groups = {}
for c in cols_with_missing:
    groups.setdefault(pattern[c].to_numpy().tobytes(), []).append(c)
print("\nGroups of columns missing for EXACTLY the same rows:")
for grp in sorted(groups.values(), key=len, reverse=True)[:6]:
    print("  ", len(grp), "column(s), e.g.", grp[0],
          "| missing rows:", int(pattern[grp[0]].sum()))

wind_cols = [c for c in base_cols if "WINDSPEED" in str(c).upper()]
if wind_cols:
    wind_missing = df[wind_cols].isna().any(axis=1)
    all_wind = df[wind_cols].isna().all(axis=1)
    print("\nWindspeed: rows missing any =", int(wind_missing.sum()),
          "| rows missing ALL =", int(all_wind.sum()))
    by_state = (wind_missing.groupby(df[STATE_NAME]).mean() * 100) \
        .sort_values(ascending=False).head(5).round(1)
    print("States with most missing windspeed (% of rows):")
    print(by_state.to_string())
    by_year = (wind_missing.groupby(df[YEAR_COLUMN]).mean() * 100).round(1)
    print("Windspeed missing % by year (min/max):",
          by_year.min(), "/", by_year.max())
    lab = df["rice_distress"].notna()
    cmp_ = df.loc[lab].groupby(wind_missing[lab])["rice_distress"].mean() * 100
    print("Distress rate (%) when windspeed is missing vs present:")
    print(cmp_.round(2).to_string())

for col_prefix in ["GROSS IRRIGATED", "NITROGEN"]:
    cc = find_col(df.columns, [col_prefix])
    if cc:
        yr = (df[cc].isna().groupby(df[YEAR_COLUMN]).mean() * 100).round(1)
        print("\n" + str(cc) + " missing % in first/last 3 years:",
              yr.head(3).tolist(), "/", yr.tail(3).tolist())

print("\nReading guide: missing values that come in whole blocks (a")
print("district-year with no windspeed at all) cannot be rebuilt from the")
print("same family, so row-level neighbours (KNN) may beat column")
print("mean/median.  The comparison in Step 7 tests this on validation data.")


# ======================================================================
# STEP 7: SPLIT, MODELS, THRESHOLD
# ======================================================================
section("STEP 7: CHRONOLOGICAL SPLIT AND MODELLING")

model_rows = feat["rice_distress"].notna()
if RESTRICT_TO_RAINFED and rainfed_codes is not None:
    tentative = model_rows & feat["rainfed_district"]
    if int(tentative.sum()) >= MIN_ROWS_AFTER_RAINFED_FILTER:
        model_rows = tentative
        print("Rain-fed filter APPLIED.")
    else:
        print("WARNING: too few rows after rain-fed filter; using all districts.")

labelled = feat.loc[model_rows].copy()
labelled["rice_distress"] = labelled["rice_distress"].astype(int)

train = labelled[labelled[YEAR_COLUMN] <= TRAIN_END].copy()
valid = labelled[(labelled[YEAR_COLUMN] > TRAIN_END)
                 & (labelled[YEAR_COLUMN] <= VALID_END)].copy()
test = labelled[labelled[YEAR_COLUMN] > VALID_END].copy()

for nm, part in [("Train", train), ("Valid", valid), ("Test", test)]:
    print(nm, "rows:", len(part),
          "| distress rate %:", round(100 * part["rice_distress"].mean(), 2)
          if len(part) else "n/a")
    if len(part) == 0 or part["rice_distress"].nunique() < 2:
        raise ValueError(nm + " split is empty or has a single class.")


def select_features(cols):
    X = train[cols].replace([np.inf, -np.inf], np.nan)
    miss_pct = X.isna().mean() * 100
    nun = X.nunique(dropna=True)
    return [c for c in cols if miss_pct[c] <= MISSINGNESS_THRESHOLD and nun[c] > 1]


class ScaledKNNImputer:
    """Standardise -> KNN impute -> back to original units."""

    def __init__(self, n_neighbors=5):
        self.n_neighbors = n_neighbors

    def fit(self, X):
        self.sc = StandardScaler().fit(X)
        self.knn = KNNImputer(n_neighbors=self.n_neighbors,
                              weights="distance").fit(self.sc.transform(X))
        return self

    def transform(self, X):
        return self.sc.inverse_transform(self.knn.transform(self.sc.transform(X)))


def make_imputer(strategy):
    if strategy == "mean":
        return SimpleImputer(strategy="mean")
    if strategy == "median":
        return SimpleImputer(strategy="median")
    return ScaledKNNImputer(KNN_NEIGHBORS)


def apply_imputer(imp, X):
    out = pd.DataFrame(imp.transform(X), index=X.index)
    if out.shape[1] != X.shape[1]:
        raise ValueError("Imputer changed the number of columns.")
    out.columns = X.columns
    return out


def impute_benchmark(Xtr_raw, Xva_raw, strategy):
    """Hide MASK_FRACTION of known validation cells, impute them with an
    imputer fitted on training data, return the normalised RMSE."""
    rng = np.random.default_rng(RANDOM_STATE)
    imp = make_imputer(strategy).fit(Xtr_raw)
    A = Xva_raw.to_numpy(dtype=float).copy()
    mask = (~np.isnan(A)) & (rng.random(A.shape) < MASK_FRACTION)
    truth = A[mask]
    A2 = A.copy()
    A2[mask] = np.nan
    filled = np.asarray(imp.transform(pd.DataFrame(A2, columns=Xva_raw.columns)))
    sd = Xtr_raw.std().replace(0, np.nan).to_numpy()
    sd_cells = np.broadcast_to(sd, A.shape)[mask]
    return float(np.sqrt(np.nanmean(((filled[mask] - truth) / sd_cells) ** 2)))


def build_model(name):
    if name == "Logistic Regression":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", C=0.5,
                                       max_iter=3000, random_state=RANDOM_STATE))
        ])
    if name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE, n_jobs=-1)
    return HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, max_depth=6,
        min_samples_leaf=30, l2_regularization=1.0,
        random_state=RANDOM_STATE
    )


def fit_model(name, X, y):
    model = build_model(name)
    if name == "Gradient Boosting":
        model.fit(X, y, sample_weight=compute_sample_weight("balanced", y))
    else:
        model.fit(X, y)
    return model


def pick_threshold(y, p):
    rows = []
    for t in np.arange(0.05, 0.951, 0.01):
        pred = (p >= t).astype(int)
        rows.append({
            "Threshold": round(float(t), 2),
            "Accuracy": accuracy_score(y, pred),
            "Balanced_Accuracy": balanced_accuracy_score(y, pred),
            "Precision": precision_score(y, pred, zero_division=0),
            "Recall": recall_score(y, pred, zero_division=0),
            "F1": f1_score(y, pred, zero_division=0),
            "Alerts": int(pred.sum())
        })
    table = pd.DataFrame(rows)
    col = {"f1": "F1", "balanced_accuracy": "Balanced_Accuracy",
           "accuracy": "Accuracy"}[THRESHOLD_OBJECTIVE]
    best = table.loc[table[col].idxmax()]
    return float(best["Threshold"]), table


def evaluate(y, p, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "Accuracy": accuracy_score(y, pred),
        "Balanced_Accuracy": balanced_accuracy_score(y, pred),
        "Precision": precision_score(y, pred, zero_division=0),
        "Recall": recall_score(y, pred, zero_division=0),
        "F1": f1_score(y, pred, zero_division=0),
        "Lift": (precision_score(y, pred, zero_division=0) / y.mean()
                 if y.mean() > 0 else np.nan),
        "PR_AUC": average_precision_score(y, p),
        "ROC_AUC": roc_auc_score(y, p) if y.nunique() == 2 else np.nan,
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
        "Alerts": int(pred.sum())
    }


def run_stage(stage, cols):
    feats = select_features(cols)

    def raw(frame):
        return frame[feats].replace([np.inf, -np.inf], np.nan)

    Xtr_raw, ytr = raw(train), train["rice_distress"]
    Xva_raw, yva = raw(valid), valid["rice_distress"]
    Xte_raw, yte = raw(test), test["rice_distress"]

    rows, bench, fitted, probs, copies, Xva_imp = [], [], {}, {}, {}, {}
    for strat in IMPUTATION_STRATEGIES:
        imp = make_imputer(strat).fit(Xtr_raw)          # training rows only
        Xtr_i = apply_imputer(imp, Xtr_raw)
        Xva_i = apply_imputer(imp, Xva_raw)
        Xte_i = apply_imputer(imp, Xte_raw)
        Xva_imp[strat] = Xva_i
        copies[strat] = pd.concat([
            Xtr_i.assign(split="train"), Xva_i.assign(split="valid"),
            Xte_i.assign(split="test")])
        bench.append({"Strategy": strat,
                      "Masked_cell_NRMSE": impute_benchmark(Xtr_raw, Xva_raw, strat)})
        for name in MODEL_NAMES:
            m = fit_model(name, Xtr_i, ytr)
            p = m.predict_proba(Xva_i)[:, 1]
            fitted[(strat, name)], probs[(strat, name)] = m, p
            k = int(np.ceil(ALERT_BUDGET * len(p)))
            top = np.zeros(len(p), dtype=int)
            top[np.argsort(-p)[:k]] = 1
            rows.append({
                "Strategy": strat, "Model": name,
                "Valid_PR_AUC": average_precision_score(yva, p),
                "Valid_ROC_AUC": roc_auc_score(yva, p),
                "Valid_Lift_at_budget": precision_score(yva, top, zero_division=0) / yva.mean()
            })
    val_table = pd.DataFrame(rows).sort_values("Valid_PR_AUC", ascending=False)
    bench_table = pd.DataFrame(bench)
    best_strat = val_table.iloc[0]["Strategy"]
    best = val_table.iloc[0]["Model"]

    if THRESHOLD_OBJECTIVE != "alert_budget":
        thr_v, thr_table = pick_threshold(yva, probs[(best_strat, best)])

    # Refit imputer + model on train + validation, then test ONCE.
    dev = pd.concat([train, valid])
    Xdev_raw, ydev = raw(dev), dev["rice_distress"]
    imp_dev = make_imputer(best_strat).fit(Xdev_raw)
    Xdev = apply_imputer(imp_dev, Xdev_raw)
    Xte = apply_imputer(imp_dev, Xte_raw)
    final = fit_model(best, Xdev, ydev)
    pte = final.predict_proba(Xte)[:, 1]

    if THRESHOLD_OBJECTIVE == "alert_budget":
        yrs = test.loc[Xte.index, YEAR_COLUMN].to_numpy()
        pred = np.zeros(len(pte), dtype=int)
        for yr in np.unique(yrs):
            idx = np.where(yrs == yr)[0]
            k = int(np.ceil(ALERT_BUDGET * len(idx)))
            pred[idx[np.argsort(-pte[idx])[:k]]] = 1
        thr = float(pte[pred == 1].min())
        thr_table = pd.DataFrame()
    else:
        thr = thr_v
        pred = (pte >= thr).astype(int)

    return {
        "stage": stage, "features": feats, "val_table": val_table,
        "bench_table": bench_table, "copies": copies,
        "best": best, "best_strategy": best_strat,
        "threshold": thr, "thr_table": thr_table,
        "model_train": fitted[(best_strat, best)], "final": final,
        "Xva": Xva_imp[best_strat], "yva": yva, "Xte": Xte, "yte": yte,
        "p_test": pte, "pred_test": pred,
        "metrics": evaluate(yte, pte, pred),
        "valid_pr_auc": float(val_table.iloc[0]["Valid_PR_AUC"])
    }


results = {}
comparison_frames = []
for stage_name, stage_cols in stages.items():
    print("\n" + "-" * 70)
    print("STAGE:", stage_name)
    print("-" * 70)
    res = run_stage(stage_name, stage_cols)
    results[stage_name] = res
    print("Usable features:", len(res["features"]))
    print("\nImputer check - normalised error on hidden known values")
    print("(lower is better; fitted on training data only):")
    print(res["bench_table"].round(4).to_string(index=False))
    print("\nValidation comparison (strategy x model):")
    print(res["val_table"].round(4).to_string(index=False))
    print("\nSelected on validation PR-AUC:", res["best_strategy"], "imputation +",
          res["best"], "| alert rule:", THRESHOLD_OBJECTIVE)
    vt = res["val_table"].copy()
    vt["Stage"] = stage_name
    comparison_frames.append(vt.merge(res["bench_table"], on="Strategy"))

df_imputation_comparison = pd.concat(comparison_frames, ignore_index=True)
print("\n" + "=" * 75)
print("IMPUTATION STRATEGY SUMMARY (average over stages and models)")
print("=" * 75)
imp_summary = (
    df_imputation_comparison.groupby("Strategy")
    .agg(Valid_PR_AUC=("Valid_PR_AUC", "mean"),
         Valid_ROC_AUC=("Valid_ROC_AUC", "mean"),
         Valid_Lift=("Valid_Lift_at_budget", "mean"),
         Masked_cell_NRMSE=("Masked_cell_NRMSE", "mean"))
    .sort_values("Valid_PR_AUC", ascending=False).reset_index()
)
print(imp_summary.round(4).to_string(index=False))
print("Best on average by validation PR-AUC:", imp_summary.iloc[0]["Strategy"])


# ======================================================================
# STEP 8: FINAL TEST EVALUATION (2010 onward) AND BASELINES
# ======================================================================
section("STEP 8: FINAL TEST EVALUATION")

yte_all = test["rice_distress"]
majority_acc = max(yte_all.mean(), 1 - yte_all.mean())

l1 = test[RICE_YIELD + "__lag1"]
l2 = test[RICE_YIELD + "__lag2"]
l3 = test[RICE_YIELD + "__lag3"]
rule_pred = (l1 < 0.8 * pd.concat([l2, l3], axis=1).mean(axis=1, skipna=False)).astype(int)
rule_metrics = evaluate(yte_all, rule_pred.astype(float), rule_pred)

summary_rows = []
for stage_name, res in results.items():
    m = res["metrics"]
    summary_rows.append({
        "Stage": stage_name, "Imputation": res["best_strategy"],
        "Model": res["best"], "Threshold": res["threshold"],
        "Accuracy": m["Accuracy"], "Balanced_Acc": m["Balanced_Accuracy"],
        "Precision": m["Precision"], "Recall": m["Recall"], "F1": m["F1"],
        "Lift": m["Lift"], "PR_AUC": m["PR_AUC"], "ROC_AUC": m["ROC_AUC"],
        "Alerts": m["Alerts"]
    })
stage_summary = pd.DataFrame(summary_rows)
print(stage_summary.round(4).to_string(index=False))

print("\nCONTEXT FOR ACCURACY")
print("Test distress rate:", round(100 * yte_all.mean(), 2), "%")
print("Accuracy of always predicting the majority class:", round(majority_acc, 4))
print("Naive rule baseline (last yield < 80% of prior two-year mean): "
      "accuracy", round(rule_metrics["Accuracy"], 4),
      "| recall", round(rule_metrics["Recall"], 4),
      "| precision", round(rule_metrics["Precision"], 4))

for stage_name, res in results.items():
    m = res["metrics"]
    met = "MET" if m["Accuracy"] >= TARGET_ACCURACY else "NOT MET"
    print("\n[" + stage_name + "] accuracy target", TARGET_ACCURACY, ":", met,
          "| accuracy =", round(m["Accuracy"], 4))
    print("Confusion matrix [rows actual 0/1, cols predicted 0/1]:")
    print(np.array([[m["TN"], m["FP"]], [m["FN"], m["TP"]]]))

primary_stage = max(results, key=lambda s: results[s]["valid_pr_auc"])
print("\nPrimary stage (best VALIDATION PR-AUC):", primary_stage)
print("Do not change the model or threshold after viewing these test "
      "results and then re-report them as unbiased.")

# Explicit imputed copies for the primary stage (fitted on training rows).
def to_copy(frame):
    return labelled.loc[frame.index, ID_COLS + ["rice_distress"]].join(frame)


df_mean = to_copy(results[primary_stage]["copies"]["mean"])
df_median = to_copy(results[primary_stage]["copies"]["median"])
df_knn = to_copy(results[primary_stage]["copies"]["knn"])
for nm, fr in [("df_mean", df_mean), ("df_median", df_median), ("df_knn", df_knn)]:
    feat_part = fr.drop(columns=ID_COLS + ["rice_distress", "split"])
    print(nm, "shape:", fr.shape, "| missing cells in features:",
          int(feat_part.isna().sum().sum()))
for stg in results:
    results[stg]["copies"] = None if stg != primary_stage else results[stg]["copies"]


# ======================================================================
# STEP 9: RISK TABLES AND CHARTS
# ======================================================================
section("STEP 9: RISK SUMMARIES AND VISUALISATION")


def risk_category(p, thr):
    return np.where(p >= thr, "High", np.where(p >= 0.5 * thr, "Medium", "Low"))


pred_frames = []
for stage_name, res in results.items():
    f = test.loc[res["Xte"].index, [DISTRICT_CODE, DISTRICT_NAME, STATE_NAME,
                                    YEAR_COLUMN, "rice_distress"]].copy()
    f = f.rename(columns={"rice_distress": "actual_distress"})
    f["stage"] = stage_name
    f["distress_probability"] = res["p_test"]
    f["predicted_distress"] = res["pred_test"]
    f["alert_threshold"] = res["threshold"]
    f["risk_category"] = risk_category(res["p_test"], res["threshold"])
    pred_frames.append(f)
df_predictions = pd.concat(pred_frames, ignore_index=True)


def add_state_map(frame):
    frame["State_Map_Name"] = frame[STATE_NAME].map(
        lambda x: STATE_MAP.get(x, (x, ""))[0])
    frame["State_ISO"] = frame[STATE_NAME].map(
        lambda x: STATE_MAP.get(x, (x, ""))[1])
    frame["Country"] = "India"
    return frame


df_predictions = add_state_map(df_predictions)

prim = df_predictions[df_predictions["stage"] == primary_stage]

df_district = (
    prim.groupby([DISTRICT_CODE, DISTRICT_NAME, STATE_NAME])
    .agg(test_years=(YEAR_COLUMN, "nunique"),
         actual_distress_years=("actual_distress", "sum"),
         alert_years=("predicted_distress", "sum"),
         mean_probability=("distress_probability", "mean"))
    .reset_index()
)
df_district["alert_rate_pct"] = 100 * df_district["alert_years"] / df_district["test_years"]
df_district["district_risk_tier"] = np.where(
    df_district["alert_rate_pct"] >= 50, "High",
    np.where(df_district["alert_rate_pct"] >= 20, "Medium", "Low"))
df_district = df_district.sort_values(["alert_rate_pct", "mean_probability"],
                                      ascending=False)
df_district = add_state_map(df_district)

prim = prim.assign(true_alert=((prim["actual_distress"] == 1)
                               & (prim["predicted_distress"] == 1)).astype(int))
df_state = (
    prim.groupby(STATE_NAME)
    .agg(districts=(DISTRICT_CODE, "nunique"),
         observations=(YEAR_COLUMN, "size"),
         actual_distress=("actual_distress", "sum"),
         alerts=("predicted_distress", "sum"),
         true_alerts=("true_alert", "sum"),
         mean_probability=("distress_probability", "mean"))
    .reset_index()
)
# Group-fairness view: does the model catch distress equally across states?
df_state["recall_pct"] = np.where(
    df_state["actual_distress"] > 0,
    100 * df_state["true_alerts"] / df_state["actual_distress"], np.nan)
df_state["precision_pct"] = np.where(
    df_state["alerts"] > 0,
    100 * df_state["true_alerts"] / df_state["alerts"], np.nan)
df_state["actual_rate_pct"] = 100 * df_state["actual_distress"] / df_state["observations"]
df_state["alert_rate_pct"] = 100 * df_state["alerts"] / df_state["observations"]
high_districts = (df_district[df_district["district_risk_tier"] == "High"]
                  .groupby(STATE_NAME).size())
df_state["high_risk_districts"] = df_state[STATE_NAME].map(high_districts).fillna(0).astype(int)
df_state = df_state.sort_values("alert_rate_pct", ascending=False)
df_state = add_state_map(df_state)

# Full history for the dashboard (all districts, all years)
hist_cols = [DISTRICT_CODE, DISTRICT_NAME, STATE_NAME, YEAR_COLUMN,
             RICE_YIELD, "rice_3yr_avg", "rice_distress", "rainfed_district"]
df_history = df[hist_cols].copy()
df_history["rice_yield_kg_ha"] = df_history[RICE_YIELD]
df_history = df_history.drop(columns=[RICE_YIELD])
for fr in (rain_ph,):
    for c in fr.columns:
        df_history[c] = fr[c].to_numpy()
df_history["split"] = np.where(
    df_history[YEAR_COLUMN] <= TRAIN_END, "train",
    np.where(df_history[YEAR_COLUMN] <= VALID_END, "valid", "test"))
df_history = add_state_map(df_history)

print("Top 15 districts by alert rate (primary stage, test years):")
print(df_district.head(15).round(2).to_string(index=False))
print("\nState summary (recall_pct / precision_pct = fairness check):")
print(df_state.round(2).to_string(index=False))

# Charts for the primary stage
res = results[primary_stage]
m = res["metrics"]

prec, rec, _ = precision_recall_curve(res["yte"], res["p_test"])
plt.figure(figsize=(6, 5))
plt.plot(rec, prec, label="PR-AUC = " + str(round(m["PR_AUC"], 3)))
plt.scatter([m["Recall"]], [m["Precision"]], color="red", zorder=3,
            label="Chosen threshold " + str(res["threshold"]))
plt.axhline(yte_all.mean(), color="grey", linestyle="--", label="Base rate")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-recall curve (test): " + primary_stage)
plt.legend()
plt.grid(True, alpha=0.3)
save_fig("04_precision_recall_curve.png")

cm = np.array([[m["TN"], m["FP"]], [m["FN"], m["TP"]]])
fig, ax = plt.subplots(figsize=(5, 4.5))
ax.imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=14)
ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(["Pred 0", "Pred 1"])
ax.set_yticklabels(["Actual 0", "Actual 1"])
ax.set_title("Confusion matrix (test)")
save_fig("05_confusion_matrix.png")

# Permutation importance on VALIDATION data (never the test set)
try:
    pi = permutation_importance(
        res["model_train"], res["Xva"], res["yva"],
        scoring="average_precision", n_repeats=3,
        random_state=RANDOM_STATE, n_jobs=1
    )
    imp = pd.Series(pi.importances_mean, index=res["Xva"].columns)
    imp = imp.sort_values(ascending=False)
    df_importance = imp.reset_index()
    df_importance.columns = ["feature", "importance"]
    print("\nTop 15 features (permutation importance, validation):")
    print(df_importance.head(15).round(5).to_string(index=False))
    top = imp.head(15)
    plt.figure(figsize=(9, 6))
    plt.barh([str(x)[:60] for x in top.index[::-1]], top.values[::-1])
    plt.xlabel("Drop in average precision when shuffled")
    plt.title("Feature importance (associations, not causes)")
    save_fig("06_feature_importance.png")
except Exception as exc:
    print("Feature importance skipped:", exc)

plt.figure(figsize=(9, 6))
top_states = df_state.head(15)
plt.barh(top_states[STATE_NAME][::-1], top_states["alert_rate_pct"][::-1])
plt.xlabel("Alert rate (% of district-years)")
plt.title("Predicted alert rate by state (test years)")
save_fig("07_state_alert_rate.png")

risk_counts = prim["risk_category"].value_counts().reindex(["Low", "Medium", "High"]).fillna(0)
plt.figure(figsize=(5, 4))
plt.bar(risk_counts.index, risk_counts.values, color=["green", "orange", "red"])
plt.title("Risk category counts (test)")
plt.ylabel("District-years")
save_fig("08_risk_counts.png")

# Save tables
save_csv(df_predictions, "agri_predictions.csv")
save_csv(df_district, "agri_district_risk.csv")
save_csv(df_state, "agri_state_risk.csv")
save_csv(stage_summary, "agri_stage_summary.csv")
save_csv(df_history, "agri_history.csv")
save_csv(df_imputation_comparison, "agri_imputation_comparison.csv")
if SAVE_IMPUTED_COPIES:
    save_csv(df_mean, "df_mean.csv")
    save_csv(df_median, "df_median.csv")
    save_csv(df_knn, "df_knn.csv")

for frame, tname in [(df_predictions, "WORK.AGRI_PREDICTIONS"),
                     (df_district, "WORK.AGRI_DISTRICT_RISK"),
                     (df_state, "WORK.AGRI_STATE_RISK"),
                     (df_history, "WORK.AGRI_HISTORY"),
                     (df_imputation_comparison, "WORK.AGRI_IMPUTATION")]:
    try:
        SAS.df2sd(frame, tname)
        print("Written to SAS table:", tname)
    except Exception as exc:
        print("Could not write", tname, "-", exc)


# ======================================================================
# STEP 10: LIMITATIONS
# ======================================================================
section("STEP 10: LIMITATIONS AND RESPONSIBLE USE")
print("1. The target is a yield-decline PROXY, not confirmed crop failure,")
print("   farmer financial distress or insurance eligibility.")
print("2. Rain-fed status is inferred from an irrigation-ratio rule; confirm")
print("   it against an official district classification.")
print("3. With alert_budget the model flags a fixed share of district-years;")
print("   judge it by precision and lift over the base rate.  Accuracy is")
print("   misleading with imbalanced classes. Judge the model on")
print("   PR-AUC, recall, precision and balanced accuracy, and compare it")
print("   with the naive baselines printed in Step 8.")
print("4. Annual data: stages that use current-year weather assume the")
print("   Year column is the crop year and that the weather columns are")
print("   Jan-Dec of that year; confirm against the ICRISAT documentation.")
print("5. Feature importance shows association, not causation.")
print("6. Check district code/boundary changes before long-term comparison.")
print("7. Risk scores need human review and external validation before any")
print("   operational use.")
print("\nPIPELINE COMPLETED.")

endsubmit;
run;
