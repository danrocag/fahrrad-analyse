"""Models for one counter on hourly data, as developed in model.ipynb.

- `train_poisson_grouped`: Poisson regression with interactions within two groups, month x year
  and the non-calendar features (weather, is_feiertag, one-hot hour), none between the groups.
- `train_gbd`: gradient boosting (Poisson loss) on the same features and split.

Both trainers can drop outliers found by RANSAC (fitted on the train set, `fit_ransac`) from train and test data,
and can ignore the month and/or year features (`use_month`, `use_year`).
"""

from datetime import date, timedelta
from collections.abc import Callable
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from dateutil.easter import easter
from matplotlib.axes import Axes
from matplotlib.colors import TwoSlopeNorm
from matplotlib.figure import Figure
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import PoissonRegressor, RANSACRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

WEATHER_COLS = ["site_temperature", "site_rain_accumulation"]
OTHER_COLS = [*WEATHER_COLS, "is_feiertag"]
HOUR_COL = "hour"
CALENDAR_COLS = ["month", "year"]
FEATURE_COLS = [*OTHER_COLS, HOUR_COL, *CALENDAR_COLS]
TARGET_COL = "channels_all"

# best alpha from the grid search for counter 100013246 (Renzstraße, Mannheim), grouped interactions
BEST_ALPHA = 1.0

# best gbd parameters from the grid search for counter 100013246 (all features, month and year numeric)
BEST_GBD_PARAMS = {"learning_rate": 0.1, "max_iter": 300, "max_leaf_nodes": 7, "min_samples_leaf": 10}


class ModelResult(NamedTuple):
    model: Pipeline | HistGradientBoostingRegressor
    features_train: pl.DataFrame
    features_test: pl.DataFrame
    target_train: pl.Series
    target_test: pl.Series
    # rows removed as outliers (datetime, features, target, split "train"/"test"); None without outlier removal
    outliers: pl.DataFrame | None = None


def feiertage_bw(year: int) -> list[date]:
    """Public holidays in Baden-Württemberg."""
    o = easter(year)  # Ostersonntag
    return [
        date(year, 1, 1),        # Neujahr
        date(year, 1, 6),        # Heilige Drei Könige
        o - timedelta(days=2),   # Karfreitag
        o + timedelta(days=1),   # Ostermontag
        date(year, 5, 1),        # Tag der Arbeit
        o + timedelta(days=39),  # Christi Himmelfahrt
        o + timedelta(days=50),  # Pfingstmontag
        o + timedelta(days=60),  # Fronleichnam
        date(year, 10, 3),       # Tag der Deutschen Einheit
        date(year, 11, 1),       # Allerheiligen
        date(year, 12, 24),
        date(year, 12, 25),      # 1. Weihnachtstag
        date(year, 12, 26),      # 2. Weihnachtstag
        date(year, 12, 31),
    ]


def is_feiertag(col: str, years) -> pl.Expr:
    """True on public holidays and weekends."""
    tage = [d for y in years for d in feiertage_bw(y)]
    expr = pl.col(col).dt.date().is_in(tage) | pl.col(col).dt.weekday().is_in([6, 7])
    return expr.alias("is_feiertag")


def extract_features(hourly: pl.DataFrame) -> pl.DataFrame:
    """One row per hour of one counter (duplicate timestamps averaged) with the model features.

    Rows with missing values are dropped.
    """
    years = hourly["datetime"].dt.year().unique().to_list()
    return (
        hourly
        .group_by("datetime")
        .agg(pl.col(TARGET_COL, *WEATHER_COLS).mean())
        .sort("datetime")
        .with_columns(
            is_feiertag("datetime", years),
            pl.col("datetime").dt.hour().alias(HOUR_COL),
            pl.col("datetime").dt.month().alias("month"),
            pl.col("datetime").dt.year().alias("year"),
        )
        .drop_nulls()
    )


def calendar_cols(use_month: bool = True, use_year: bool = True) -> list[str]:
    """The calendar features in use, in the order of `CALENDAR_COLS`."""
    return [c for c, use in zip(CALENDAR_COLS, (use_month, use_year), strict=True) if use]


def feature_cols(use_month: bool = True, use_year: bool = True) -> list[str]:
    """The model features in use: `OTHER_COLS`, `HOUR_COL`, then the chosen calendar features."""
    return [*OTHER_COLS, HOUR_COL, *calendar_cols(use_month, use_year)]


def _calendar_usage(features: pl.DataFrame) -> tuple[bool, bool]:
    """`(use_month, use_year)` of a feature frame; raises unless its columns match `feature_cols`."""
    use_month, use_year = "month" in features.columns, "year" in features.columns
    expected = feature_cols(use_month, use_year)
    if features.columns != expected:
        raise ValueError(f"features must have the columns {expected} in that order")
    return use_month, use_year


def _columns(cols: list[str], by_position: bool, all_cols: list[str]) -> list[str] | list[int]:
    return [all_cols.index(c) for c in cols] if by_position else cols


def _interactions() -> PolynomialFeatures:
    return PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)


def make_poisson_grouped(
    alpha: float = BEST_ALPHA,
    columns_by_position: bool = False,
    use_month: bool = True,
    use_year: bool = True,
) -> Pipeline:
    """Poisson regression with interactions within two groups, none between them.

    - calendar: month and year one-hot plus their month x year products
    - other: `OTHER_COLS` standardized and `hour` one-hot, plus all pairwise products, i.e.
      hour x each non-calendar feature and the non-calendar features among themselves
      (hour x hour products are identically zero and get no weight)
    Both groups are standardized after the products are added.

    `use_month=False` / `use_year=False` leave that feature out; with only one calendar feature the
    calendar group is just its one-hot columns, with none the calendar group is dropped.

    With `columns_by_position` the groups select columns by index in the order of
    `feature_cols(use_month, use_year)`, so the pipeline also accepts numpy arrays (needed inside
    `RANSACRegressor`).
    """
    all_cols = feature_cols(use_month, use_year)
    cal_cols = calendar_cols(use_month, use_year)
    # the "other" group receives OTHER_COLS followed by HOUR_COL, so select by position inside it
    other_base = ColumnTransformer(
        [("hour", OneHotEncoder(handle_unknown="ignore", sparse_output=False), [len(OTHER_COLS)]),
         ("scaled", StandardScaler(), list(range(len(OTHER_COLS))))],
        sparse_threshold=0,
        verbose_feature_names_out=False,
    )
    other = make_pipeline(other_base, _interactions(), StandardScaler())
    transformers = [("other", other, _columns([*OTHER_COLS, HOUR_COL], columns_by_position, all_cols))]
    if cal_cols:
        one_hot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        calendar = (make_pipeline(one_hot, _interactions(), StandardScaler()) if len(cal_cols) > 1
                    else make_pipeline(one_hot, StandardScaler()))
        transformers.insert(0, ("calendar", calendar, _columns(cal_cols, columns_by_position, all_cols)))
    preprocess = ColumnTransformer(transformers, sparse_threshold=0)
    return make_pipeline(preprocess, PoissonRegressor(alpha=alpha, max_iter=1000))


_RANSAC_LOSSES = {
    "absolute_error": lambda y_true, y_pred: np.abs(y_true - y_pred),
    "squared_error": lambda y_true, y_pred: (y_true - y_pred) ** 2,
}


def fit_ransac(
    features: pl.DataFrame,
    target: pl.Series,
    estimator=None,
    min_samples: float | int = 0.5,
    residual_threshold: float | None = None,
    random_state: int = 67,
    **params,
) -> RANSACRegressor:
    """Fit RANSAC for outlier detection; `inlier_mask_` marks the inliers among the fitted rows.

    `features` must have the columns `feature_cols(use_month, use_year)` in that order, for any choice
    of `use_month` and `use_year`. The default `estimator` is `make_poisson_grouped` on these columns
    (`columns_by_position=True`); any estimator that accepts numpy arrays works.
    `min_samples` is the size of each random subset (a fraction of the rows, or a count).
    `residual_threshold` defaults to the median absolute deviation of `target` (as in sklearn), but
    is computed here and stored on the returned regressor, so `ransac_inliers` can apply it to new rows.
    Further keyword arguments go to `RANSACRegressor`, e.g. `loss` (default absolute error) or `max_trials`.
    """
    use_month, use_year = _calendar_usage(features)
    if estimator is None:
        estimator = make_poisson_grouped(columns_by_position=True, use_month=use_month, use_year=use_year)
    y = target.to_numpy()
    if residual_threshold is None:
        residual_threshold = float(np.median(np.abs(y - np.median(y))))
    ransac = RANSACRegressor(estimator, min_samples=min_samples, residual_threshold=residual_threshold,
                             random_state=random_state, **params)
    return ransac.fit(features.to_numpy(), y)


def ransac_inliers(ransac: RANSACRegressor, features: pl.DataFrame, target: pl.Series) -> np.ndarray:
    """Boolean mask of the rows a fitted `fit_ransac` regressor classifies as inliers.

    For rows RANSAC was not fitted on: the loss of the final RANSAC model (refitted on the inliers)
    against `target` is compared with the threshold from fitting, as RANSAC does during the fit.
    """
    _calendar_usage(features)
    loss = _RANSAC_LOSSES.get(ransac.loss, ransac.loss)
    residuals = loss(target.to_numpy(), ransac.predict(features.to_numpy()))
    return residuals <= ransac.residual_threshold


def split_features(
    hourly: pl.DataFrame,
    test_size: float = 0.2,
    random_state: int = 67,
    remove_outliers: bool = False,
    ransac_params: dict | None = None,
    use_month: bool = True,
    use_year: bool = True,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.Series, pl.Series, pl.DataFrame | None]:
    """Extract features from raw hourly data of one counter and split them into train and test.

    `hourly` needs the columns `datetime`, `channels_all`, `site_temperature` and
    `site_rain_accumulation` (as in `counters_hourly.csv`), for a single counter.
    The features are `feature_cols(use_month, use_year)`: `use_month=False` / `use_year=False`
    drop month / year (also for the RANSAC fit).

    With `remove_outliers`, RANSAC (`fit_ransac`, keyword arguments from `ransac_params`) is fitted
    on the train set only. Its inliers form the new train set; test rows are classified with the
    fitted RANSAC model and threshold (`ransac_inliers`), and the test outliers are dropped too.
    The split itself is the same as without outlier removal, so the remaining test rows are a
    subset of the full test set.

    Returns `features_train, features_test, target_train, target_test, outliers`, where `outliers`
    holds the removed rows (datetime, features, target and split) or is None without outlier removal.
    """
    if "counter_site_id" in hourly.columns and hourly["counter_site_id"].n_unique() > 1:
        raise ValueError("hourly must contain the data of a single counter")

    cols = feature_cols(use_month, use_year)
    data = extract_features(hourly).select("datetime", pl.col(cols).cast(pl.Float64), TARGET_COL)
    train, test = train_test_split(data, test_size=test_size, random_state=random_state)
    outliers = None
    if remove_outliers:
        ransac = fit_ransac(train.select(cols), train[TARGET_COL], **(ransac_params or {}))
        train = train.with_columns(pl.Series("inlier", ransac.inlier_mask_))
        test = test.with_columns(pl.Series("inlier", ransac_inliers(ransac, test.select(cols), test[TARGET_COL])))
        outliers = pl.concat([
            train.filter(~pl.col("inlier")).with_columns(split=pl.lit("train")),
            test.filter(~pl.col("inlier")).with_columns(split=pl.lit("test")),
        ]).drop("inlier").sort("datetime")
        train, test = train.filter(pl.col("inlier")), test.filter(pl.col("inlier"))
    return (train.select(cols), test.select(cols), train[TARGET_COL], test[TARGET_COL], outliers)


def train_poisson_grouped(
    hourly: pl.DataFrame,
    test_size: float = 0.2,
    random_state: int = 67,
    remove_outliers: bool = False,
    ransac_params: dict | None = None,
    use_month: bool = True,
    use_year: bool = True,
) -> ModelResult:
    """Extract features from raw hourly data of one counter, split 80/20 and fit the Poisson model.

    With `remove_outliers`, the model is trained and evaluated only on RANSAC inliers; see
    `split_features` for `remove_outliers` and `ransac_params`.
    `use_month=False` / `use_year=False` leave month / year out of the features.
    """
    *split, outliers = split_features(hourly, test_size, random_state, remove_outliers, ransac_params,
                                      use_month, use_year)
    features_train, features_test, target_train, target_test = split
    model = make_poisson_grouped(use_month=use_month, use_year=use_year).fit(features_train, target_train)
    return ModelResult(model, features_train, features_test, target_train, target_test, outliers)


def train_gbd(
    hourly: pl.DataFrame,
    test_size: float = 0.2,
    random_state: int = 67,
    remove_outliers: bool = False,
    ransac_params: dict | None = None,
    use_month: bool = True,
    use_year: bool = True,
    **params,
) -> ModelResult:
    """Extract features from raw hourly data of one counter, split 80/20 and fit a gbd model.

    `HistGradientBoostingRegressor` with Poisson loss on all features, month and year numeric
    (trees need no one-hot encoding or interaction terms). Uses `BEST_GBD_PARAMS`; keyword
    arguments override them.
    With `remove_outliers`, the model is trained and evaluated only on RANSAC inliers; see
    `split_features` for `remove_outliers` and `ransac_params`. The RANSAC estimator is the
    Poisson model unless `ransac_params` sets another `estimator`, so both trainers drop the same rows.
    `use_month=False` / `use_year=False` leave month / year out of the features.
    """
    *split, outliers = split_features(hourly, test_size, random_state, remove_outliers, ransac_params,
                                      use_month, use_year)
    features_train, features_test, target_train, target_test = split
    model = HistGradientBoostingRegressor(loss="poisson", random_state=random_state, **(BEST_GBD_PARAMS | params))
    model.fit(features_train, target_train)
    return ModelResult(model, features_train, features_test, target_train, target_test, outliers)


# --- plots -------------------------------------------------------------------------------

POSITIVE, NEGATIVE, NEUTRAL = "#257de0", "#f47230", "#9c9c9c"
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _style(ax: Axes, grid_axis: str = "both") -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=grid_axis, alpha=0.3)


def coefficients(model: Pipeline) -> pl.DataFrame:
    """Coefficients of a fitted `make_poisson_grouped` model, one row per term.

    Columns: `group` ("calendar" or "other"), `term` (factors joined by " × "), `coefficient`,
    and for calendar terms `month` and `year` (null where the term has no such factor).
    Terms that are constant in the training data are left out: products of two months, two
    years or two hours, and month × year combinations without data.
    Coefficients belong to standardized terms and act on the log of the expected count.
    """
    preprocess = model[0]
    names = preprocess.get_feature_names_out()
    # the last step of each group is a StandardScaler; zero variance means the term was constant
    variances = np.concatenate([preprocess.named_transformers_[group][-1].var_ for group, _, _ in preprocess.transformers_
                                if group != "remainder"])
    rows = []
    for name, coef, variance in zip(names, model[-1].coef_, variances, strict=True):
        if variance == 0:
            continue
        group, term = name.split("__", 1)
        factors = term.split(" ")
        row = {"group": group, "term": " × ".join(factors), "coefficient": coef, "month": None, "year": None}
        if group == "calendar":
            parsed = [f.split("_", 1) for f in factors]
            kinds = [kind for kind, _ in parsed]
            for kind, value in parsed:
                row[kind] = int(float(value))
            row["term"] = " × ".join(f"{kind}_{row[kind]}" for kind in kinds)
        rows.append(row)
    return pl.DataFrame(rows, schema_overrides={"month": pl.Int64, "year": pl.Int64})


METRIC_NAMES = {
    "root_mean_squared_error": "RMSE",
    "mean_absolute_error": "MAE",
    "mean_poisson_deviance": "Poisson deviance",
    "r2": "R²",
    "r2_score": "R²",
}


def _importance_label(scoring: str | Callable) -> str:
    """Axis label for an sklearn scorer: errors (`neg_*`) increase, scores decrease when shuffled."""
    if isinstance(scoring, str):
        name = scoring
    elif hasattr(scoring, "_score_func"):  # scorer from make_scorer; _sign is -1 for errors
        name = ("neg_" if getattr(scoring, "_sign", 1) < 0 else "") + scoring._score_func.__name__
    else:
        name = getattr(scoring, "__name__", "score")
    if name.startswith("neg_"):
        return f"increase in test {METRIC_NAMES.get(name[4:], name[4:])}"
    return f"decrease in test {METRIC_NAMES.get(name, name)}"


def permutation_importances(
    result: ModelResult,
    scoring: str | Callable = "neg_root_mean_squared_error",
    n_repeats: int = 20,
    random_state: int = 67,
) -> pl.DataFrame:
    """Permutation importance of each original feature on the test data (mean and std over `n_repeats`).

    `scoring` is any sklearn scorer: a name such as "neg_root_mean_squared_error", "r2",
    "neg_mean_absolute_error" or "neg_mean_poisson_deviance", or a callable from
    `sklearn.metrics.make_scorer`. The importance is the score without shuffling minus the
    score with the feature shuffled, so for `neg_*` errors it is the increase of the error and
    for r2 the decrease of R².
    Shuffling a feature also shuffles all one-hot columns and interaction terms built from it.
    """
    perm = permutation_importance(
        result.model, result.features_test.to_pandas(), result.target_test.to_numpy(),
        scoring=scoring, n_repeats=n_repeats, random_state=random_state, n_jobs=-1,
    )
    return pl.DataFrame({
        "feature": result.features_test.columns,
        "mean": perm.importances_mean,
        "std": perm.importances_std,
    }).sort("mean", descending=True)


def plot_permutation_importance(
    result: ModelResult,
    scoring: str | Callable = "neg_root_mean_squared_error",
    n_repeats: int = 20,
    random_state: int = 67,
    ax: Axes | None = None,
) -> Axes:
    """Bar plot of `permutation_importances` (mean ± std); see there for `scoring`."""
    importance = permutation_importances(result, scoring, n_repeats, random_state).reverse()

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 3.5))
    ax.barh(importance["feature"], importance["mean"], xerr=importance["std"], color=POSITIVE, height=0.6,
            error_kw={"ecolor": NEUTRAL, "lw": 1.5, "capsize": 3})
    ax.axvline(0, color=NEUTRAL, lw=1)
    ax.set_xlabel(f"{_importance_label(scoring)} when the feature is shuffled")
    ax.set_title("Permutation importance", loc="left")
    _style(ax, "x")
    return ax


def plot_other_coefficients(model: Pipeline, ax: Axes | None = None) -> Axes:
    """Coefficients of the non-calendar terms (main effects and their pairwise products)."""
    coefs = coefficients(model).filter(pl.col("group") == "other").sort(pl.col("coefficient").abs())

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4))
    ax.barh(coefs["term"], coefs["coefficient"], height=0.6,
            color=[POSITIVE if c > 0 else NEGATIVE for c in coefs["coefficient"]])
    ax.axvline(0, color=NEUTRAL, lw=1)
    ax.set_xlabel("coefficient (standardized term, log link)")
    ax.set_title("Non-date coefficients", loc="left")
    _style(ax, "x")
    return ax


def plot_date_coefficients(model: Pipeline) -> Figure:
    """Calendar coefficients: month and year main effects as bars, month × year products as a heatmap.

    The heatmap uses a diverging scale centred on 0 (blue positive, red negative).
    For a model fitted with only one of month and year, only that bar plot is drawn.
    """
    coefs = coefficients(model).filter(pl.col("group") == "calendar")
    if coefs.is_empty():
        raise ValueError("the model has no calendar features (fitted with use_month=False and use_year=False)")
    months = coefs.filter(pl.col("month").is_not_null() & pl.col("year").is_null()).sort("month")
    years = coefs.filter(pl.col("year").is_not_null() & pl.col("month").is_null()).sort("year")
    products = coefs.filter(pl.col("month").is_not_null() & pl.col("year").is_not_null())
    month_bars = (months, [MONTH_NAMES[m - 1] for m in months["month"]], "Month")
    year_bars = (years, [str(y) for y in years["year"]], "Year")

    if months.is_empty() or years.is_empty():
        fig, ax = plt.subplots(figsize=(8, 3.5))
        bars = [(ax, *(year_bars if months.is_empty() else month_bars))]
        heatmap = False
    else:
        fig = plt.figure(figsize=(13, 6))
        spec = fig.add_gridspec(2, 2, width_ratios=[1, 1.3], height_ratios=[1, 1])
        ax_month, ax_year, ax_heat = fig.add_subplot(spec[0, 0]), fig.add_subplot(spec[1, 0]), fig.add_subplot(spec[:, 1])
        bars = [(ax_month, *month_bars), (ax_year, *year_bars)]
        heatmap = True

    for ax, df, labels, title in bars:
        ax.bar(labels, df["coefficient"], width=0.7,
               color=[POSITIVE if c > 0 else NEGATIVE for c in df["coefficient"]])
        ax.axhline(0, color=NEUTRAL, lw=1)
        ax.set_ylabel("coefficient")
        ax.set_title(title, loc="left")
        _style(ax, "y")

    if heatmap:
        year_values = years["year"].to_list()
        grid = np.full((12, len(year_values)), np.nan)
        for month, year, coef in products.select("month", "year", "coefficient").iter_rows():
            grid[month - 1, year_values.index(year)] = coef
        limit = np.nanmax(np.abs(grid)) if np.isfinite(grid).any() else 1.0
        image = ax_heat.imshow(grid, cmap="RdBu", norm=TwoSlopeNorm(0, -limit, limit), aspect="auto")
        ax_heat.set_xticks(range(len(year_values)), [str(y) for y in year_values])
        ax_heat.set_yticks(range(12), MONTH_NAMES)
        ax_heat.set_title("Month × year (grey: no data)", loc="left")
        ax_heat.set_facecolor("#e6e6e6")
        for spine in ax_heat.spines.values():
            spine.set_visible(False)
        fig.colorbar(image, ax=ax_heat, label="coefficient")

    fig.suptitle("Date coefficients (standardized terms, log link)")
    fig.tight_layout()
    return fig
