"""
shap_feature_groups.py

Summarise SHAP values by group of features: which KIND of measurement does the
model rely on? (ADR-025)

A model trained on many features (for example 268 bag features built from 67
SFC channels, or 92 built from 23 TEM measures) is hard to read one feature at
a time, and a beeswarm only shows the top features. This module adds up the
SHAP values inside groups of features and shows, as stacked bars, how the
model's total attribution splits between the groups:

  - by family of measurement:
      TEM  — Size, Shape, Intensity, Cristae Orientation
             (TEM_FEATURE_SUBSETS in controlled_vocabulary.py);
      SFC  — scatter, then one family per laser
             (SFC_CHANNEL_FAMILY_BY_PREFIX in controlled_vocabulary.py);
      bags with cluster fractions — "Cluster composition".
  - by bag statistic (mean, SD, median, skew), when the features are bag
    features named "{measure}__{statistic}" (create_bags()).

How a group is scored (grouped SHAP, ADR-025):
  1. For each explained sample, add the SHAP values of the group's features
     WITH their sign. The result is the group's net push on that sample's
     prediction: two features of the group pushing in opposite directions
     cancel out instead of both being counted.
  2. Take the absolute value of that net push and average it over the samples.
  3. Divide by the sum over the groups, so that the groups of one bar add up
     to 100 %.

Public functions:
  assign_feature_groups(feature_names, feature_groups=None)
      Table giving the measure, the bag statistic and the family of each feature.
  compute_shap_group_shares(shap_values, feature_names, sample_labels=None, ...)
      Table of the share of the attribution carried by each group.
  plot_shap_feature_groups(shap_values, feature_names, sample_labels=None, ...)
      Stacked-bar figure of those shares, with reading notes; returns the table.

run_ml_analysis() calls plot_shap_feature_groups() automatically after the
SHAP beeswarm when ml_config["compute_shap"] is True.
"""

import re
import textwrap
from typing import Dict, List, Optional, Sequence, Tuple, Union

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from mito_marker.analysis.colors import sort_values_for_legend
from mito_marker.controlled_vocabulary import (
    SFC_CHANNEL_FAMILY_BY_PREFIX,
    SFC_CHANNEL_FAMILY_COLORS,
    SFC_CHANNEL_FAMILY_ORDER,
    SFC_SCATTER_FAMILY,
    TEM_FEATURE_CATEGORIES,
    TEM_FEATURE_CATEGORY_COLORS,
    TEM_FEATURE_CATEGORY_ORDER,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# The two ways of grouping features, as written in the "grouping" column of
# the shares table.
FAMILY_GROUPING = "family"
STATISTIC_GROUPING = "statistic"

# Group names that are not taken from the controlled vocabulary.
CLUSTER_COMPOSITION_FAMILY = "Cluster composition"
OTHER_GROUP = "Other"
NO_STATISTIC_GROUP = "No statistic"

# Row labels of the shares table (and of the figure).
ALL_SAMPLES_ROW = "All explained samples"
REFERENCE_ROW = "Reference: share of the features"
TRUE_CLASS_ROW_PREFIX = "True class: "

# Readable label of each bag statistic suffix. "fraction" is the suffix of the
# cluster-fraction columns ("cluster_3__fraction") added by create_bags().
BAG_STATISTIC_LABELS: Dict[str, str] = {
    "mean": "Mean",
    "std": "Spread (SD)",
    "median": "Median",
    "skew": "Asymmetry (skew)",
    "fraction": "Cluster fraction",
}

# Colors of the bag statistics. Mean and median (both "typical value") share
# a blue family; the spread and asymmetry get distinct hues (Okabe-Ito,
# readable by color-blind readers).
_STATISTIC_COLORS: Dict[str, str] = {
    "Mean": "#0072B2",
    "Spread (SD)": "#E69F00",
    "Median": "#56B4E9",
    "Asymmetry (skew)": "#CC79A7",
    "Cluster fraction": "#8c6d31",
    NO_STATISTIC_GROUP: "#999999",
}
_CLUSTER_COMPOSITION_COLOR = "#8c6d31"
_OTHER_COLOR = "#999999"

# Name patterns. A cluster-fraction column is "cluster_{k}__fraction".
# An SFC fluorescence channel is "{laser}{detector}-{A|H|W}" (UV3-A, YG10-H);
# a channel aggregated per laser by aggregate_sfc_channels_by_color() has no
# detector number ("UV-A"). Scatter channels start with FSC or SSC (SSC-B-A).
_CLUSTER_MEASURE_PATTERN = re.compile(r"^cluster_\d+$")
_SFC_SCATTER_PATTERN = re.compile(r"^(FSC|SSC)(-|$)")
_SFC_FLUORESCENCE_PATTERN = re.compile(r"^(UV|YG|V|B|R)\d*-[AHW]$")

# A segment narrower than this (in %) gets no percentage written inside it.
_MIN_SEGMENT_PERCENT_FOR_LABEL = 6.0

# Fallback colors for user-defined groups that have no color in the vocabulary.
_FALLBACK_PALETTE: List[str] = [mcolors.to_hex(color) for color in plt.get_cmap("tab10").colors]


# ---------------------------------------------------------------------------
# Public: assign_feature_groups
# ---------------------------------------------------------------------------


def assign_feature_groups(
    feature_names: Sequence[str],
    feature_groups: Optional[Dict[str, List[str]]] = None,
) -> pd.DataFrame:
    """
    Give the measure, the bag statistic and the family of each feature.

    The name of a bag feature is split into its measure and its statistic
    ("UV3-A__mean" -> measure "UV3-A", statistic "Mean"). A feature without a
    known statistic suffix keeps its full name as measure and has no statistic.

    The family is found automatically from the measure, unless feature_groups
    is given:
      - TEM measure listed in TEM_FEATURE_SUBSETS -> its category
        (Size, Shape, Intensity, Cristae Orientation);
      - SFC scatter channel (FSC..., SSC...) -> "Scatter (FSC, SSC)";
      - SFC fluorescence channel ("UV3-A", "YG10-H") -> its laser family;
      - cluster-fraction column of create_bags() -> "Cluster composition";
      - anything else -> "Other".

    Arguments:
        feature_names:  Feature names, in the column order of the SHAP values.
        feature_groups: Optional {group name: [names]} to impose your own
                        families, e.g. TEM_FEATURE_SUBSETS or the output of
                        get_sfc_feature_subsets(). A name may be a full feature
                        name ("Mito_Area__mean") or a measure ("Mito_Area", which
                        then covers all its bag statistics). Features listed in
                        no group go to "Other".

    Returns:
        DataFrame with one row per feature and the columns "feature",
        "measure", "statistic" (readable label, or None) and "family".

    Raises:
        ValueError: when feature_groups lists the same name in two groups.
    """
    group_of_name = _build_custom_group_lookup(feature_groups) if feature_groups else None

    rows = []
    for feature_name in feature_names:
        measure, statistic_suffix = _split_bag_feature_name(str(feature_name))
        if group_of_name is not None:
            family = group_of_name.get(str(feature_name), group_of_name.get(measure, OTHER_GROUP))
        else:
            family = _find_automatic_family(measure, statistic_suffix)
        rows.append({
            "feature": str(feature_name),
            "measure": measure,
            "statistic": BAG_STATISTIC_LABELS.get(statistic_suffix) if statistic_suffix else None,
            "family": family,
        })
    return pd.DataFrame(rows, columns=["feature", "measure", "statistic", "family"])


# ---------------------------------------------------------------------------
# Public: compute_shap_group_shares
# ---------------------------------------------------------------------------


def compute_shap_group_shares(
    shap_values: Union[np.ndarray, List[np.ndarray]],
    feature_names: Sequence[str],
    sample_labels: Optional[Sequence] = None,
    feature_groups: Optional[Dict[str, List[str]]] = None,
) -> pd.DataFrame:
    """
    Share of the model's attribution carried by each group of features.

    Grouped SHAP (ADR-025): for each sample, the SHAP values of a group's
    features are added with their sign (the group's net push on that
    prediction), made positive, then averaged over the samples. Shares divide
    this by the sum over the groups, so the groups of one row add up to 1.

    With several outputs (one SHAP array per class of a multiclass model), the
    absolute group contribution of a sample is averaged over the outputs before
    averaging over the samples.

    Rows of the table:
      - "All explained samples";
      - one "True class: <label>" row per value of sample_labels, computed on
        the samples of that class only (when sample_labels is given);
      - "Reference: share of the features" — number of features in the group
        divided by the total: the share each group would get if every feature
        weighed the same.

    Arguments:
        shap_values:    SHAP values, either a 2D array (n_samples, n_features),
                        a list of such arrays (one per class), or a 3D array
                        (n_samples, n_features, n_classes).
        feature_names:  Names of the n_features columns.
        sample_labels:  Optional true label of each sample (classification).
                        Leave None for regression.
        feature_groups: Optional custom families (see assign_feature_groups()).

    Returns:
        Long DataFrame with columns "grouping" ("family" or "statistic"),
        "row", "group", "share" (0 to 1), "grouped_mean_abs_shap" (NaN on the
        reference row), "n_features" and "n_samples" (NaN on the reference
        row). The "statistic" grouping is present only when at least one
        feature is a bag feature.

    Raises:
        ValueError: on inconsistent shapes or non-finite SHAP values.
    """
    class_arrays = _as_class_arrays(shap_values)
    n_samples, n_features = class_arrays[0].shape
    if n_features != len(feature_names):
        raise ValueError(
            f"shap_values has {n_features} feature columns but feature_names has "
            f"{len(feature_names)} names."
        )
    if sample_labels is not None and len(sample_labels) != n_samples:
        raise ValueError(
            f"sample_labels has {len(sample_labels)} values but shap_values has "
            f"{n_samples} samples."
        )

    groups_table = assign_feature_groups(feature_names, feature_groups)
    sample_label_array = None if sample_labels is None else np.asarray(sample_labels).astype(str)

    # Rows of the table: all samples first, then one row per true class.
    row_definitions: List[Tuple[str, np.ndarray]] = [(ALL_SAMPLES_ROW, np.arange(n_samples))]
    if sample_label_array is not None:
        for label in sort_values_for_legend(np.unique(sample_label_array)):
            row_definitions.append(
                (f"{TRUE_CLASS_ROW_PREFIX}{label}", np.where(sample_label_array == label)[0])
            )

    table_rows = []
    for grouping, group_names, group_of_feature in _groupings(groups_table, feature_groups):
        # Net push of each group on each sample, made positive, averaged over
        # the classes: matrix (n_samples, n_groups).
        group_magnitude = np.zeros((n_samples, len(group_names)))
        for class_array in class_arrays:
            for group_index, group_name in enumerate(group_names):
                columns = np.where(group_of_feature == group_name)[0]
                group_magnitude[:, group_index] += np.abs(class_array[:, columns].sum(axis=1))
        group_magnitude /= len(class_arrays)

        features_per_group = [int(np.sum(group_of_feature == name)) for name in group_names]

        for row_label, sample_positions in row_definitions:
            importance = group_magnitude[sample_positions].mean(axis=0)
            total_importance = float(importance.sum())
            # A model that ignores every feature (all SHAP values 0) has no
            # attribution to share: report 0 instead of dividing by zero.
            shares = importance / total_importance if total_importance > 0 else np.zeros_like(importance)
            for group_index, group_name in enumerate(group_names):
                table_rows.append({
                    "grouping": grouping,
                    "row": row_label,
                    "group": group_name,
                    "share": float(shares[group_index]),
                    "grouped_mean_abs_shap": float(importance[group_index]),
                    "n_features": features_per_group[group_index],
                    "n_samples": float(len(sample_positions)),
                })

        for group_index, group_name in enumerate(group_names):
            table_rows.append({
                "grouping": grouping,
                "row": REFERENCE_ROW,
                "group": group_name,
                "share": features_per_group[group_index] / n_features,
                "grouped_mean_abs_shap": np.nan,
                "n_features": features_per_group[group_index],
                "n_samples": np.nan,
            })

    return pd.DataFrame(table_rows, columns=[
        "grouping", "row", "group", "share", "grouped_mean_abs_shap", "n_features", "n_samples",
    ])


# ---------------------------------------------------------------------------
# Public: plot_shap_feature_groups
# ---------------------------------------------------------------------------


def plot_shap_feature_groups(
    shap_values: Union[np.ndarray, List[np.ndarray]],
    feature_names: Sequence[str],
    sample_labels: Optional[Sequence] = None,
    feature_groups: Optional[Dict[str, List[str]]] = None,
    explained_output: str = "",
    title_details: str = "",
) -> pd.DataFrame:
    """
    Plot how the model's SHAP attribution splits between groups of features.

    Panel A splits it by family of measurement (TEM: Size / Shape / Intensity /
    Cristae Orientation; SFC: scatter and one family per laser). Panel B splits
    it by bag statistic (mean, SD, median, skew) and is drawn only for bag
    features. Each panel shows one stacked bar for all the explained samples,
    one per true class (when sample_labels is given), and a pale reference bar
    giving each group's share of the features. A panel with a single group
    carries no information and is not drawn.

    The scores are grouped SHAP values (ADR-025, see
    compute_shap_group_shares()). The figure carries its own reading notes, and
    the console prints the method, the groups found and the table of shares.

    Arguments:
        shap_values:      SHAP values: 2D array (n_samples, n_features), list
                          of 2D arrays (one per class), or 3D array
                          (n_samples, n_features, n_classes).
        feature_names:    Names of the feature columns.
        sample_labels:    Optional true label of each sample (classification).
        feature_groups:   Optional custom families (see assign_feature_groups()).
        explained_output: What the SHAP values explain, shown in the title and
                          in the returned table (e.g. "Class: mutant").
        title_details:    Second title line: model, evaluation, target, …

    Returns:
        The shares table of compute_shap_group_shares(), with an extra column
        "explained_output".
    """
    class_arrays = _as_class_arrays(shap_values)
    n_samples = class_arrays[0].shape[0]
    shares_table = compute_shap_group_shares(class_arrays, feature_names, sample_labels, feature_groups)
    shares_table.insert(0, "explained_output", explained_output)
    groups_table = assign_feature_groups(feature_names, feature_groups)

    _print_group_console_block(
        shares_table, groups_table, n_samples, explained_output, len(class_arrays) > 1,
    )

    # A grouping with a single group always shows one 100 % segment: skip it.
    groupings_to_draw = [
        grouping for grouping in shares_table["grouping"].unique()
        if shares_table.loc[shares_table["grouping"] == grouping, "group"].nunique() >= 2
    ]
    if not groupings_to_draw:
        print(
            "  [SHAP] Feature-group figure skipped: every feature falls in the same group, "
            "so the split would be a single 100 % bar."
        )
        return shares_table

    _draw_group_figure(
        shares_table=shares_table,
        groupings_to_draw=groupings_to_draw,
        n_features=len(feature_names),
        is_multi_output=len(class_arrays) > 1,
        has_class_rows=sample_labels is not None,
        explained_output=explained_output,
        title_details=title_details,
    )
    return shares_table


# ---------------------------------------------------------------------------
# Internal: feature names and groups
# ---------------------------------------------------------------------------


def _split_bag_feature_name(feature_name: str) -> Tuple[str, Optional[str]]:
    """
    Split "measure__statistic" into its two parts.

    Arguments:
        feature_name: A feature name such as "UV3-A__mean" or "Mito_Area".

    Returns:
        (measure, statistic suffix) — the suffix is None when the name does not
        end with a known bag statistic ("__mean", "__std", "__median",
        "__skew", "__fraction").
    """
    if "__" in feature_name:
        measure, suffix = feature_name.rsplit("__", 1)
        if suffix in BAG_STATISTIC_LABELS:
            return measure, suffix
    return feature_name, None


def _find_automatic_family(measure: str, statistic_suffix: Optional[str]) -> str:
    """
    Family of one measure, from the controlled vocabulary.

    Arguments:
        measure:          Measure name, without bag statistic suffix.
        statistic_suffix: Bag statistic suffix, or None.

    Returns:
        A TEM category, an SFC channel family, "Cluster composition" or "Other".
    """
    if statistic_suffix == "fraction" and _CLUSTER_MEASURE_PATTERN.match(measure):
        return CLUSTER_COMPOSITION_FAMILY
    if measure in TEM_FEATURE_CATEGORIES:
        return TEM_FEATURE_CATEGORIES[measure]
    # Some SFC exports append the marker to the channel ("R1-A MitoTracker"):
    # the channel is the first word.
    channel_name = measure.split()[0] if measure.split() else measure
    if _SFC_SCATTER_PATTERN.match(channel_name):
        return SFC_SCATTER_FAMILY
    fluorescence_match = _SFC_FLUORESCENCE_PATTERN.match(channel_name)
    if fluorescence_match:
        return SFC_CHANNEL_FAMILY_BY_PREFIX[fluorescence_match.group(1)]
    return OTHER_GROUP


def _build_custom_group_lookup(feature_groups: Dict[str, List[str]]) -> Dict[str, str]:
    """
    Invert {group: [names]} into {name: group}, refusing names listed twice.

    Arguments:
        feature_groups: {group name: [feature or measure names]}.

    Returns:
        {name: group name}.

    Raises:
        ValueError: when a name appears in two groups.
    """
    group_of_name: Dict[str, str] = {}
    for group_name, names in feature_groups.items():
        for name in names:
            if name in group_of_name and group_of_name[name] != group_name:
                raise ValueError(
                    f"feature_groups lists '{name}' in two groups: "
                    f"'{group_of_name[name]}' and '{group_name}'. A feature must belong "
                    "to one group only."
                )
            group_of_name[name] = group_name
    return group_of_name


def _groupings(
    groups_table: pd.DataFrame,
    feature_groups: Optional[Dict[str, List[str]]],
) -> List[Tuple[str, List[str], np.ndarray]]:
    """
    List the groupings to compute, each with its ordered groups.

    Arguments:
        groups_table:   Output of assign_feature_groups().
        feature_groups: Custom families, or None (sets the family order).

    Returns:
        List of (grouping name, ordered group names, group of each feature).
        The statistic grouping is included only when at least one feature is a
        bag feature.
    """
    family_of_feature = groups_table["family"].to_numpy(dtype=object)
    if feature_groups:
        family_order = list(feature_groups) + [OTHER_GROUP]
    else:
        family_order = (
            list(TEM_FEATURE_CATEGORY_ORDER) + list(SFC_CHANNEL_FAMILY_ORDER)
            + [CLUSTER_COMPOSITION_FAMILY, OTHER_GROUP]
        )
    groupings = [(FAMILY_GROUPING, _present_in_order(family_order, family_of_feature), family_of_feature)]

    if groups_table["statistic"].notna().any():
        statistic_of_feature = groups_table["statistic"].fillna(NO_STATISTIC_GROUP).to_numpy(dtype=object)
        statistic_order = list(BAG_STATISTIC_LABELS.values()) + [NO_STATISTIC_GROUP]
        groupings.append(
            (STATISTIC_GROUPING, _present_in_order(statistic_order, statistic_of_feature), statistic_of_feature)
        )
    return groupings


def _present_in_order(preferred_order: List[str], values: np.ndarray) -> List[str]:
    """
    Groups present in values, in the preferred order; unknown groups last.

    Arguments:
        preferred_order: Display order of the known groups.
        values:          Group of each feature.

    Returns:
        Ordered list of the distinct groups found in values.
    """
    present = set(values.tolist())
    ordered = [name for name in preferred_order if name in present]
    ordered += sorted(present - set(ordered))
    return ordered


def _as_class_arrays(shap_values: Union[np.ndarray, List[np.ndarray]]) -> List[np.ndarray]:
    """
    Convert SHAP values into a list of 2D float arrays, one per output.

    Arguments:
        shap_values: 2D array, list of 2D arrays, or 3D array
                     (n_samples, n_features, n_outputs).

    Returns:
        List of arrays of shape (n_samples, n_features).

    Raises:
        ValueError: on an empty input, inconsistent shapes or non-finite values.
    """
    if isinstance(shap_values, (list, tuple)):
        class_arrays = [np.asarray(array, dtype=float) for array in shap_values]
    else:
        array = np.asarray(shap_values, dtype=float)
        if array.ndim == 3:
            class_arrays = [array[:, :, output_index] for output_index in range(array.shape[2])]
        else:
            class_arrays = [array]

    if not class_arrays or any(array.ndim != 2 for array in class_arrays):
        raise ValueError(
            "shap_values must be a 2D array (n_samples, n_features), a list of such "
            "arrays or a 3D array (n_samples, n_features, n_classes)."
        )
    if len({array.shape for array in class_arrays}) != 1:
        raise ValueError("Every per-class SHAP array must have the same shape.")
    if class_arrays[0].shape[0] == 0:
        raise ValueError("shap_values has no sample.")
    if not all(np.isfinite(array).all() for array in class_arrays):
        raise ValueError("shap_values contains NaN or infinite values.")
    return class_arrays


def _group_colors(group_names: List[str]) -> Dict[str, str]:
    """
    One color per group: vocabulary colors first, a fallback palette otherwise.

    The vocabulary dicts are read at call time so that a color changed in a
    notebook (TEM_FEATURE_CATEGORY_COLORS["Size"] = ...) is used at once.

    Arguments:
        group_names: Groups to color, in display order.

    Returns:
        {group name: hex color}.
    """
    known_colors: Dict[str, str] = {
        **TEM_FEATURE_CATEGORY_COLORS,
        **SFC_CHANNEL_FAMILY_COLORS,
        **_STATISTIC_COLORS,
        CLUSTER_COMPOSITION_FAMILY: _CLUSTER_COMPOSITION_COLOR,
        OTHER_GROUP: _OTHER_COLOR,
    }
    colors: Dict[str, str] = {}
    fallback_index = 0
    for group_name in group_names:
        if group_name in known_colors:
            colors[group_name] = known_colors[group_name]
        else:
            colors[group_name] = _FALLBACK_PALETTE[fallback_index % len(_FALLBACK_PALETTE)]
            fallback_index += 1
    return colors


# ---------------------------------------------------------------------------
# Internal: console output
# ---------------------------------------------------------------------------


def _print_paragraph(label: str, text: str, label_width: int = 18) -> None:
    """
    Print "label : text" wrapped at 100 characters (same layout as ml_pipeline).

    Arguments:
        label:       Short label on the left.
        text:        Explanation.
        label_width: Width of the label column.
    """
    prefix = f"    {label:<{label_width}}: "
    print(textwrap.fill(
        text, width=100, initial_indent=prefix, subsequent_indent=" " * len(prefix),
        break_on_hyphens=False,
    ))


def _print_group_console_block(
    shares_table: pd.DataFrame,
    groups_table: pd.DataFrame,
    n_samples: int,
    explained_output: str,
    is_multi_output: bool,
) -> None:
    """
    Print the method, the groups found, the shares and a sanity check.

    Arguments:
        shares_table:     Output of compute_shap_group_shares() (+ explained_output).
        groups_table:     Output of assign_feature_groups().
        n_samples:        Number of explained samples.
        explained_output: What the SHAP values explain.
        is_multi_output:  True when there is one SHAP array per class.
    """
    output_text = f" — {explained_output}" if explained_output else ""
    print()
    print(
        f"  [SHAP] Feature groups{output_text} — share of the model's attribution carried by "
        f"each group of features ({n_samples} explained samples)."
    )
    multi_output_text = (
        " With one SHAP array per class, the absolute group contribution is averaged over "
        "the classes first."
        if is_multi_output else ""
    )
    _print_paragraph(
        "Computed as",
        "for each sample, the SHAP values of the group's features are added with their sign "
        "(the group's net push on that prediction), made positive, then averaged over the "
        "samples; shares = divided by the sum over the groups (grouped SHAP, ADR-025)."
        + multi_output_text,
    )
    _print_paragraph(
        "How to read",
        "a group with a large share is one the model relies on. Compare it with the "
        "reference row (share of the features): a share clearly above the reference means the "
        "group weighs more than its number of features alone would give it. Random pushes "
        "cancel more inside big groups, so small groups sit a little above their reference "
        "even when no group matters: read only clear gaps.",
    )

    print("    Groups found:")
    for grouping in shares_table["grouping"].unique():
        column = "family" if grouping == FAMILY_GROUPING else "statistic"
        group_values = groups_table[column].fillna(NO_STATISTIC_GROUP)
        for group_name in shares_table.loc[shares_table["grouping"] == grouping, "group"].unique():
            members = groups_table.loc[group_values == group_name, "feature"].tolist()
            examples = ", ".join(members[:3]) + (", …" if len(members) > 3 else "")
            print(f"      {grouping:<9} | {group_name:<28} {len(members):>4} features ({examples})")

    other_features = groups_table.loc[groups_table["family"] == OTHER_GROUP, "feature"].tolist()
    if other_features:
        listed = ", ".join(other_features[:10]) + (", …" if len(other_features) > 10 else "")
        print(
            f"    WARNING: {len(other_features)} feature(s) matched no known family and were "
            f"put in '{OTHER_GROUP}': {listed}"
        )

    print("    Shares (% of the attribution, each row adds up to 100 %):")
    for grouping in shares_table["grouping"].unique():
        grouping_table = shares_table[shares_table["grouping"] == grouping]
        percent_table = (
            grouping_table.pivot(index="row", columns="group", values="share")
            .reindex(index=list(dict.fromkeys(grouping_table["row"])),
                     columns=list(dict.fromkeys(grouping_table["group"])))
            * 100
        )
        print(f"      By {grouping}:")
        for line in percent_table.round(1).to_string().splitlines():
            print(f"        {line}")

    # Sanity check: every row of shares must add up to 1 (or 0 when the model
    # gives no attribution at all).
    row_sums = shares_table.groupby(["grouping", "row"])["share"].sum()
    rows_ok = np.all(np.isclose(row_sums.to_numpy(), 1.0) | np.isclose(row_sums.to_numpy(), 0.0))
    status = "OK" if rows_ok else "FAILED — please report this"
    print(f"    Sanity check: shares add up to 100 % in every row — {status}")


# ---------------------------------------------------------------------------
# Internal: figure
# ---------------------------------------------------------------------------


def _text_color_on(background_hex: str) -> str:
    """
    Black or white, whichever reads better on the given background color.

    Arguments:
        background_hex: Hex color of the segment.

    Returns:
        "black" or "white".
    """
    red, green, blue = mcolors.to_rgb(background_hex)
    # Relative luminance (ITU-R BT.709 weights): light backgrounds get black text.
    luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
    return "black" if luminance > 0.5 else "white"


def _reading_notes(is_multi_output: bool, has_class_rows: bool) -> List[str]:
    """
    Reading notes printed under the figure, for a reader new to SHAP.

    Arguments:
        is_multi_output: True when there is one SHAP array per class.
        has_class_rows:  True when the figure has "True class" rows.

    Returns:
        List of paragraphs.
    """
    notes = [
        "Each bar splits 100 % of the model's attribution (its SHAP values) between groups of "
        "features. A wide segment means the model relies a lot on that group to make its "
        "predictions; the direction of the effect is not shown here (see the beeswarm).",
        "Grouped SHAP: for each sample, the SHAP values of a group's features are added with "
        "their sign (the group's net push on that prediction), made positive, then averaged "
        "over the samples (ADR-025).",
        "Pale bar (reference): the share each group would get if every feature weighed the same, "
        "i.e. its number of features divided by the total. A segment wider than in the reference "
        "means that the group weighs more than its size alone would suggest.",
    ]
    if has_class_rows:
        notes.append(
            "'True class' rows: the same calculation on the samples of one true class only. Rows "
            "that differ mean the model relies on different measurements for different classes."
        )
    if is_multi_output:
        notes.append(
            "Several classes: for each sample, the absolute group contribution is averaged over "
            "the classes."
        )
    notes.append(
        "Limits: SHAP explains the model, not the biology. A group can carry weight because it is "
        "correlated with another group, or with a technical effect (batch, session, image "
        "brightness). Random pushes partly cancel inside a group, more so in big groups: when no "
        "group really matters, small groups sit a little above their reference and big groups "
        "below it. Read only clear gaps."
    )
    return notes


def _draw_group_figure(
    shares_table: pd.DataFrame,
    groupings_to_draw: List[str],
    n_features: int,
    is_multi_output: bool,
    has_class_rows: bool,
    explained_output: str,
    title_details: str,
) -> None:
    """
    Draw the stacked-bar figure (one panel per grouping) and show it.

    Layout is computed in inches so that the panels, legends and reading notes
    never overlap, whatever the number of rows.

    Arguments:
        shares_table:      Output of compute_shap_group_shares() (+ explained_output).
        groupings_to_draw: Groupings with at least two groups.
        n_features:        Total number of features.
        is_multi_output:   True when there is one SHAP array per class.
        has_class_rows:    True when the table has "True class" rows.
        explained_output:  What the SHAP values explain.
        title_details:     Model / evaluation / target line.
    """
    panel_titles = {
        FAMILY_GROUPING: "By family of measurement",
        STATISTIC_GROUPING: "By bag statistic",
    }
    note_lines: List[str] = []
    for paragraph in _reading_notes(is_multi_output, has_class_rows):
        wrapped = textwrap.wrap(paragraph, width=150)
        note_lines.append("•  " + wrapped[0])
        note_lines.extend("    " + line for line in wrapped[1:])

    # Vertical layout, in inches from the top of the figure.
    row_height = 0.36
    header_height = 1.05
    panel_title_height = 0.35
    axis_label_height = 0.55
    gap_between_panels = 0.15
    notes_height = 0.35 + 0.165 * len(note_lines)
    figure_width = 11.0
    left_margin, axis_width = 3.1, 5.0

    panel_row_counts = []
    for grouping in groupings_to_draw:
        n_rows = shares_table.loc[shares_table["grouping"] == grouping, "row"].nunique()
        # The reference row sits a little apart from the data rows.
        panel_row_counts.append(n_rows + 0.4)
    panel_heights = [count * row_height for count in panel_row_counts]
    figure_height = (
        header_height + notes_height
        + sum(panel_title_height + height + axis_label_height for height in panel_heights)
        + gap_between_panels * (len(groupings_to_draw) - 1)
    )

    figure = plt.figure(figsize=(figure_width, figure_height))
    figure.suptitle(
        "Which kinds of measurement does the model rely on?",
        x=0.02, y=1 - 0.18 / figure_height, ha="left", va="top", fontsize=13, fontweight="bold",
    )
    subtitle_parts = [part for part in (explained_output, title_details) if part]
    subtitle = "\n".join(subtitle_parts) if subtitle_parts else ""
    subtitle += (
        ("\n" if subtitle else "")
        + f"Share of the model's SHAP attribution carried by each group of features "
        f"({n_features} features in total)"
    )
    figure.text(
        0.02, 1 - 0.50 / figure_height, subtitle, ha="left", va="top", fontsize=8.5, color="#333333",
    )

    cursor = header_height
    for panel_index, grouping in enumerate(groupings_to_draw):
        letter = f"{chr(ord('A') + panel_index)}. " if len(groupings_to_draw) > 1 else ""
        figure.text(
            0.02, 1 - (cursor + 0.05) / figure_height,
            f"{letter}{panel_titles.get(grouping, grouping)}",
            ha="left", va="top", fontsize=10, fontweight="bold",
        )
        cursor += panel_title_height
        panel_height = panel_heights[panel_index]
        axis = figure.add_axes([
            left_margin / figure_width,
            1 - (cursor + panel_height) / figure_height,
            axis_width / figure_width,
            panel_height / figure_height,
        ])
        _draw_group_panel(axis, shares_table[shares_table["grouping"] == grouping])
        cursor += panel_height + axis_label_height + gap_between_panels

    note_top = 1 - (cursor - gap_between_panels + 0.1) / figure_height
    figure.text(
        0.02, note_top, "How to read this figure", ha="left", va="top", fontsize=8.5, fontweight="bold",
    )
    figure.text(
        0.02, note_top - 0.22 / figure_height, "\n".join(note_lines),
        ha="left", va="top", fontsize=7.8, color="#333333", linespacing=1.35,
    )
    plt.show()


def _draw_group_panel(axis: plt.Axes, grouping_table: pd.DataFrame) -> None:
    """
    Draw one panel: one stacked horizontal bar per row, legend on the right.

    Arguments:
        axis:           Matplotlib axis to draw on.
        grouping_table: Rows of the shares table for one grouping.
    """
    row_labels = list(dict.fromkeys(grouping_table["row"]))
    group_names = list(dict.fromkeys(grouping_table["group"]))
    colors = _group_colors(group_names)
    data_rows = [row for row in row_labels if row != REFERENCE_ROW]

    # y positions: data rows 0, 1, 2, … from the top; the reference row a little apart.
    y_positions = {row: float(index) for index, row in enumerate(data_rows)}
    y_positions[REFERENCE_ROW] = len(data_rows) + 0.4

    tick_labels = []
    for row in data_rows + [REFERENCE_ROW]:
        row_table = grouping_table[grouping_table["row"] == row].set_index("group")
        is_reference = row == REFERENCE_ROW
        left = 0.0
        for group_name in group_names:
            percent = 100 * float(row_table.loc[group_name, "share"])
            axis.barh(
                y_positions[row], percent, left=left, height=0.72,
                color=colors[group_name], alpha=0.38 if is_reference else 1.0,
                edgecolor="white", linewidth=0.8,
            )
            if percent >= _MIN_SEGMENT_PERCENT_FOR_LABEL:
                text_color = "black" if is_reference else _text_color_on(colors[group_name])
                axis.text(
                    left + percent / 2, y_positions[row], f"{percent:.0f} %",
                    ha="center", va="center", fontsize=7.5, color=text_color,
                )
            left += percent
        if is_reference:
            n_features_total = int(row_table["n_features"].sum())
            tick_labels.append(f"Reference: share of the\n{n_features_total} features")
        else:
            n_samples = int(row_table["n_samples"].iloc[0])
            tick_labels.append(f"{row} (n = {n_samples})")

    # Dotted line separating the data rows from the reference row.
    axis.axhline(len(data_rows) - 0.3, color="#999999", linewidth=0.6, linestyle=":")
    axis.set_yticks([y_positions[row] for row in data_rows + [REFERENCE_ROW]])
    axis.set_yticklabels(tick_labels, fontsize=8)
    axis.set_ylim(y_positions[REFERENCE_ROW] + 0.55, -0.55)
    axis.set_xlim(0, 100)
    axis.set_xticks([0, 25, 50, 75, 100])
    axis.set_xticklabels(["0 %", "25 %", "50 %", "75 %", "100 %"], fontsize=7.5)
    axis.set_xlabel("% of the model's total attribution (grouped SHAP)", fontsize=8)
    axis.tick_params(axis="y", length=0)
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)

    features_per_group = grouping_table.drop_duplicates("group").set_index("group")["n_features"]
    legend_handles = [
        Patch(facecolor=colors[name], label=f"{name} ({int(features_per_group[name])})")
        for name in group_names
    ]
    axis.legend(
        handles=legend_handles, loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False,
        fontsize=8, title="Group (number of features)", title_fontsize=8, alignment="left",
    )
