"""
colors.py

Group color management for analysis visualizations.

The package figures that color observations by group (radar, UMAP, PCA,
distributions, age curves, channel intensities, time curves) give a group
value the same color, looked up in this order:

  1. .uns['group_colors'] — colors chosen in the notebook with
     set_group_colors(). They always win, also for subject_ID and for
     combined labels of group_by=[...] ("Control / Young").
  2. PREFERRED_CONDITION_COLORS from controlled_vocabulary.py — project-wide
     colors declared in the package.
  3. .uns['color_palette'] — automatic colors stored by assign_color_palette()
     (default matplotlib "Set2") for the filterable condition columns.
  4. Automatic colors drawn by the figure itself, in the order of the groups
     it shows. Only this step can change from one figure to the next, when two
     figures show different groups.

The MHI figures, the AMHI UMAP, the MIL attention plots and the
phylogenetic tree read step 1, then step 3, then their own fallback. The other
AMHI figures follow steps 1 to 4.

Subject IDs are NOT given fixed colors by assign_color_palette() — they are
auto-assigned at plot time from "tab10" since the number of subjects varies
too much between projects. set_group_colors() can still fix them.

Typical usage:
    from mito_marker.analysis import assign_color_palette, set_group_colors
    sfc_subset = assign_color_palette(sfc_subset)
    sfc_subset = set_group_colors(sfc_subset, {"Young": "#2410c0", "Old": "#a90e15"})
"""

from typing import Any, Dict, List, Optional

import anndata
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mito_marker.controlled_vocabulary import (
    FILTERABLE_OBS_COLUMNS,
    PREFERRED_CONDITION_COLORS,
)

# .uns key where the condition→color mapping is stored.
COLOR_PALETTE_KEY = "color_palette"

# .uns key where the colors chosen with set_group_colors() are stored.
GROUP_COLORS_KEY = "group_colors"

# Separator used by the plot functions to build combined labels for
# group_by=[column_a, column_b] ("Control / Young").
_COMBINED_LABEL_SEPARATOR = " / "

# set_group_colors() reports in which .obs column each value was found. Columns
# with more distinct values than this (mitochondrion IDs, event indices) cannot
# be grouping columns of a readable figure, and converting millions of values
# to text would be slow, so they are not searched.
_MAX_DISTINCT_VALUES_SEARCHED = 1000

# Default matplotlib colormap used for auto-assignment.
_DEFAULT_PALETTE = "Set2"

# Columns that are not condition labels — excluded from the color palette.
# subject_ID has too many possible values and is colored at plot time.
_NON_CONDITION_COLUMNS = {"subject_ID"}


def assign_color_palette(
    anndata_object: anndata.AnnData,
    palette: str = _DEFAULT_PALETTE,
) -> anndata.AnnData:
    """
    Assign a consistent color to every unique condition value in the AnnData.

    Iterates over all filterable .obs columns that are present in the AnnData
    (excluding subject_ID). For each unique value, checks PREFERRED_CONDITION_COLORS
    first; falls back to the automatic palette for unspecified values.

    The result is written to .uns['color_palette'] as a flat dict:
        {"Diluted": "#66c2a5", "Not_Diluted": "#fc8d62", "AL": "#8da0cb", ...}

    Already-existing entries in .uns['color_palette'] are preserved: calling
    this function twice with the same AnnData is idempotent.

    Only the columns of FILTERABLE_OBS_COLUMNS are colored here, and float
    columns (age) are skipped. Columns created by hand in the notebook (an
    age_group column) and ages therefore get automatic colors at plot time,
    which can differ between two figures that show different groups. Columns
    made with bin_obs_column(), split_obs_by_threshold() or map_obs_values()
    are colored when they are created.

    Choosing your own colors (works in Google Colab, where the package source
    cannot be edited): use set_group_colors().

        sfc_subset = set_group_colors(sfc_subset, {"AL": "#4daf4a", "Young": "#2410c0"})

    Those colors win over PREFERRED_CONDITION_COLORS and over this palette in
    every package figure. Editing .uns['color_palette'] by hand is not enough
    for a value that PREFERRED_CONDITION_COLORS already declares ("Young",
    "Old", "AL", "IF", species): the figures read PREFERRED_CONDITION_COLORS
    before .uns['color_palette'].

    Arguments:
        anndata_object: SFC AnnData produced by select_sfc_subset() or earlier
                        pipeline steps.
        palette: Matplotlib colormap name used for automatic assignment
                 (default "Set2"). Only values not in PREFERRED_CONDITION_COLORS
                 receive auto-assigned colors.

    Returns:
        The same AnnData object with .uns['color_palette'] populated.
    """
    # Collect all unique condition values across relevant .obs columns.
    condition_values = _collect_condition_values(anndata_object)

    # Load any existing partial palette (idempotency: don't overwrite).
    existing_palette: Dict[str, str] = anndata_object.uns.get(COLOR_PALETTE_KEY, {})

    # Determine which values still need a color assignment.
    unassigned_values = [
        value
        for value in condition_values
        if value not in existing_palette and value not in PREFERRED_CONDITION_COLORS
    ]

    auto_colors = _generate_auto_colors(len(unassigned_values), palette)
    auto_color_map = dict(zip(unassigned_values, auto_colors))

    # Build the final palette: existing entries take precedence, then PREFERRED,
    # then auto-assigned — so a pre-seeded color is never overwritten.
    final_palette: Dict[str, str] = dict(existing_palette)
    for value in condition_values:
        if value in existing_palette:
            pass  # already set — preserve the caller's value
        elif value in PREFERRED_CONDITION_COLORS:
            final_palette[value] = PREFERRED_CONDITION_COLORS[value]
        elif value not in final_palette:
            final_palette[value] = auto_color_map[value]

    anndata_object.uns[COLOR_PALETTE_KEY] = final_palette

    print("=" * 60)
    print("COLOR PALETTE ASSIGNED")
    print("=" * 60)
    for value, color in sorted(final_palette.items()):
        source = (
            "custom (PREFERRED_CONDITION_COLORS)"
            if value in PREFERRED_CONDITION_COLORS
            else "auto"
        )
        print(f"  {value:<30} {color}  [{source}]")
    print(f"\n=> {len(final_palette)} condition values mapped.")
    print(f"=> Stored in .uns['{COLOR_PALETTE_KEY}'].")
    print("=" * 60)

    return anndata_object


def set_group_colors(
    anndata_object: anndata.AnnData,
    group_colors: Dict[Any, Any],
) -> anndata.AnnData:
    """
    Fix the color of chosen group values for every package figure.

    Use it when the same group (a condition, an age group, an age, a subject)
    must keep the same color from one figure to the next: radar, UMAP, PCA
    (2D and 3D), distributions, age curves, channel intensities, time curves,
    MHI, AMHI and MIL figures. Without it, values that are neither in
    PREFERRED_CONDITION_COLORS nor stored in .uns['color_palette']
    (assign_color_palette(), bin_obs_column(), ...) get automatic colors in
    the order of the groups each figure shows, so a figure with one group
    fewer shifts every color.

    The colors are stored in .uns['group_colors'] and win over
    PREFERRED_CONDITION_COLORS and .uns['color_palette']. They follow the
    AnnData through subsetting (anndata_object[mask].copy(),
    select_sfc_subset()) and .h5ad files. Calling the function again adds or
    replaces colors; to remove all of them: del anndata_object.uns['group_colors'].

    Keys are matched with the text form of the .obs value, as the legend shows
    it: an age stored as 3.0 is "3.0" (or the number 3.0), not "3". For
    group_by=[column_a, column_b], a combined group is written
    "value_a / value_b" (e.g. "Control / Young"). The console lists the .obs
    column where each value was found and warns about values found nowhere.

    Example (Google Colab):
        sfc_subset = set_group_colors(
            sfc_subset,
            {"Control": "#377eb8", "KO": "#e41a1c", "Young": "#2410c0", "Old": "#a90e15"},
        )

    Arguments:
        anndata_object: AnnData whose figures should use these colors.
        group_colors: Mapping {group value: color}. A color is any color
                      matplotlib understands: a hex string ("#e41a1c"), a
                      name ("red", "tab:blue") or an RGB tuple. It is stored
                      as a hex string.

    Returns:
        The same AnnData object with .uns['group_colors'] updated.

    Raises:
        TypeError: If group_colors is not a dict.
        ValueError: If one of the colors is not a valid matplotlib color.
    """
    if not isinstance(group_colors, dict):
        raise TypeError(
            "group_colors must be a dict {group value: color}, "
            f"got {type(group_colors).__name__}."
        )

    invalid_colors = {
        str(group_value): color
        for group_value, color in group_colors.items()
        if not mcolors.is_color_like(color)
    }
    if invalid_colors:
        raise ValueError(
            f"Invalid color(s): {invalid_colors}. Use a hex string such as "
            "'#e41a1c', a matplotlib color name such as 'red', or an RGB tuple."
        )

    # Keys are stored as text because every figure looks groups up by str(value).
    new_colors = {
        str(group_value): mcolors.to_hex(color)
        for group_value, color in group_colors.items()
    }
    existing_colors: Dict[str, str] = dict(anndata_object.uns.get(GROUP_COLORS_KEY, {}))
    replaced_values = [
        value for value in new_colors
        if value in existing_colors and existing_colors[value] != new_colors[value]
    ]
    final_colors = {**existing_colors, **new_colors}
    anndata_object.uns[GROUP_COLORS_KEY] = final_colors

    columns_by_value = _find_obs_columns_with_values(anndata_object, list(final_colors))
    values_found_nowhere = [value for value, columns in columns_by_value.items() if not columns]

    print("=" * 60)
    print("GROUP COLORS SET")
    print("=" * 60)
    print(f"Observations: {anndata_object.n_obs}, Variables: {anndata_object.n_vars}")
    print(f"Colors given in this call: {len(new_colors)}")
    if replaced_values:
        print(f"Colors replaced from a previous call: {replaced_values}")
    print()
    print(f"  {'value':<30} {'color':<9}  found in .obs column(s)")
    for value, color in final_colors.items():
        columns = columns_by_value[value]
        location = ", ".join(columns) if columns else "NOT FOUND"
        print(f"  {value:<30} {color:<9}  {location}")
    print(f"\n=> {len(final_colors)} group value(s) with a fixed color.")
    print(f"=> Stored in .uns['{GROUP_COLORS_KEY}'].")
    print(
        "=> These colors win over PREFERRED_CONDITION_COLORS and "
        f".uns['{COLOR_PALETTE_KEY}'] in every package figure."
    )
    if values_found_nowhere:
        print(
            f"\nWARNING: {len(values_found_nowhere)} value(s) match no value of "
            f"any .obs column: {values_found_nowhere}. Check the spelling and "
            "the text form of numbers (an age stored as 3.0 is '3.0'). "
            "To list the values of a column: "
            "sorted(anndata_object.obs['<column>'].dropna().astype(str).unique())"
        )
    print("=" * 60)

    return anndata_object


def get_color_for_value(
    anndata_object: anndata.AnnData,
    condition_value: str,
    fallback_color: str = "#999999",
) -> str:
    """
    Return the hex color for a condition value from the stored colors.

    Looks in .uns['group_colors'] (set_group_colors()) first, then in
    .uns['color_palette'] (assign_color_palette()).

    Arguments:
        anndata_object: AnnData with .uns['group_colors'] and/or
                        .uns['color_palette'] populated.
        condition_value: The condition label to look up.
        fallback_color: Color returned when the value is in neither.

    Returns:
        Hex color string (e.g. "#66c2a5").
    """
    key = str(condition_value)
    user_colors = anndata_object.uns.get(GROUP_COLORS_KEY, {})
    if key in user_colors:
        return user_colors[key]
    palette = anndata_object.uns.get(COLOR_PALETTE_KEY, {})
    return palette.get(key, fallback_color)


def _build_group_color_map(
    anndata_object: anndata.AnnData,
    group_values: List[Any],
    auto_palette: str = "Set2",
) -> Dict[str, str]:
    """
    Map each group value to the color every package figure uses for it.

    Fixed colors come first, in the order of the module docstring:
    .uns['group_colors'], then PREFERRED_CONDITION_COLORS, then
    .uns['color_palette']. Values with none of them get automatic colors
    from auto_palette, in the order of group_values.

    Arguments:
        anndata_object: AnnData that may carry .uns['group_colors'] and
                        .uns['color_palette'].
        group_values: Group values shown by the figure, in legend order.
        auto_palette: Matplotlib colormap for values without a fixed color
                      ("Set2" for conditions, "tab10" for subjects, "tab20"
                      for combined groups).

    Returns:
        Dict {str(group value): hex color} covering every group value.
    """
    color_map: Dict[str, str] = {}
    values_without_color: List[str] = []
    for group_value in group_values:
        key = str(group_value)
        fixed_color = _lookup_fixed_group_color(anndata_object, key)
        if fixed_color is None:
            values_without_color.append(key)
        else:
            color_map[key] = fixed_color

    if values_without_color:
        color_map.update(get_subject_colors(values_without_color, palette=auto_palette))

    return color_map


def _lookup_fixed_group_color(
    anndata_object: anndata.AnnData,
    group_value: Any,
) -> Optional[str]:
    """
    Return the fixed color of one group value, or None when it has none.

    Order: .uns['group_colors'] (set_group_colors()), then
    PREFERRED_CONDITION_COLORS, then .uns['color_palette']
    (assign_color_palette()).

    Arguments:
        anndata_object: AnnData that may carry .uns['group_colors'] and
                        .uns['color_palette'].
        group_value: Group value; compared through its text form.

    Returns:
        Hex color string, or None if no source declares this value.
    """
    key = str(group_value)
    user_colors = anndata_object.uns.get(GROUP_COLORS_KEY, {})
    if key in user_colors:
        return user_colors[key]
    if key in PREFERRED_CONDITION_COLORS:
        return PREFERRED_CONDITION_COLORS[key]
    stored_palette = anndata_object.uns.get(COLOR_PALETTE_KEY, {})
    if key in stored_palette:
        return stored_palette[key]
    return None


def _get_stored_group_colors(anndata_object: anndata.AnnData) -> Dict[str, str]:
    """
    Return the colors stored in the AnnData, set_group_colors() ones winning.

    For figures that read only the stored colors (MHI figures, AMHI UMAP,
    MIL attention plots), not PREFERRED_CONDITION_COLORS:
    .uns['color_palette'] overlaid with .uns['group_colors'].

    Arguments:
        anndata_object: AnnData that may carry .uns['group_colors'] and
                        .uns['color_palette'].

    Returns:
        Dict {group value as text: hex color}; empty when neither is set.
    """
    return {
        **anndata_object.uns.get(COLOR_PALETTE_KEY, {}),
        **anndata_object.uns.get(GROUP_COLORS_KEY, {}),
    }


def get_subject_colors(
    subject_ids: List[str],
    palette: str = "tab10",
) -> Dict[str, str]:
    """
    Generate a color mapping for subject IDs at plot time.

    Subject colors are not stored in .uns because the subject list changes
    with each select_sfc_subset() call. This function generates them fresh
    from the given list.

    Arguments:
        subject_ids: List of unique subject ID strings (order determines color).
        palette: Matplotlib colormap name (default "tab10").

    Returns:
        Dict mapping each subject_id to a hex color string.
    """
    colors = _generate_auto_colors(len(subject_ids), palette)
    return dict(zip(subject_ids, colors))


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _find_obs_columns_with_values(
    anndata_object: anndata.AnnData,
    group_values: List[str],
) -> Dict[str, List[str]]:
    """
    Find the .obs columns in which each group value appears (text comparison).

    A combined label "value_a / value_b" (group_by=[...]) counts as found when
    each of its parts appears in some column; it is then reported as
    "combined label".

    Arguments:
        anndata_object: AnnData whose .obs is searched.
        group_values: Group values as text.

    Returns:
        Dict {group value: list of column names}; an empty list means the
        value appears nowhere.
    """
    values_by_column: Dict[str, set] = {}
    for column_name in anndata_object.obs.columns:
        distinct_values = pd.unique(anndata_object.obs[column_name].dropna())
        if len(distinct_values) > _MAX_DISTINCT_VALUES_SEARCHED:
            continue
        values_by_column[column_name] = {str(value) for value in distinct_values}

    def columns_containing(text_value: str) -> List[str]:
        return [
            column_name
            for column_name, column_values in values_by_column.items()
            if text_value in column_values
        ]

    columns_by_value: Dict[str, List[str]] = {}
    for group_value in group_values:
        columns = columns_containing(group_value)
        if not columns and _COMBINED_LABEL_SEPARATOR in group_value:
            label_parts = group_value.split(_COMBINED_LABEL_SEPARATOR)
            if all(columns_containing(part) for part in label_parts):
                columns = ["combined label"]
        columns_by_value[group_value] = columns
    return columns_by_value


def _collect_condition_values(anndata_object: anndata.AnnData) -> List[str]:
    """
    Collect all unique non-missing condition values from relevant .obs columns.

    Only considers columns in FILTERABLE_OBS_COLUMNS that are:
      - Present in the AnnData's .obs
      - Not in _NON_CONDITION_COLUMNS (subject_ID is excluded)
      - Not a float column (numerical cols like age are not conditions)
      - Not a boolean column (FlowAI_Pass values become "True"/"False" strings)

    Arguments:
        anndata_object: AnnData to inspect.

    Returns:
        Sorted list of unique condition value strings.
    """
    import pandas as pd

    all_values = set()
    for column_name in FILTERABLE_OBS_COLUMNS:
        if column_name in _NON_CONDITION_COLUMNS:
            continue
        if column_name not in anndata_object.obs.columns:
            continue

        column = anndata_object.obs[column_name]

        # Float columns (age) are numerical, not categorical conditions.
        if pd.api.types.is_float_dtype(column):
            continue

        # Collect non-missing unique string representations.
        for raw_val in column.dropna().unique():
            as_string = str(raw_val)
            if as_string and as_string not in ("", "nan"):
                all_values.add(as_string)

    return sorted(all_values)


def sort_values_for_legend(values: Any) -> List:
    """
    Sort a collection of values numerically when all can be cast to float, alphabetically otherwise.

    Use this wherever unique group / label values are sorted for display in legends,
    axes, or color maps — so that numeric class labels (e.g. age bins "0", "1", "10")
    appear in natural numeric order instead of lexicographic order.

    Arguments:
        values: Any iterable of values (strings, ints, floats, or mixed).

    Returns:
        Sorted list — numeric order if all values are numeric, alphabetical otherwise.
    """
    values_list = list(values)
    try:
        return sorted(values_list, key=lambda x: float(x))
    except (ValueError, TypeError):
        return sorted(values_list, key=str)


# Chained qualitative palettes used when a group count exceeds a single
# palette's swatches (e.g. 17 age values vs. Set2's 8). Each is a discrete,
# maximally-distinct ListedColormap — chaining them (the same convention
# scanpy/AnnData tooling uses for many-category data) gives 20+20+20 = 60
# genuinely distinct colors before any two groups must share a hue family.
# Preferred over a continuous colormap (e.g. viridis) because a smooth ramp
# makes visually neighboring values (close ages) hard to tell apart by eye.
_QUALITATIVE_OVERFLOW_CHAIN = ["tab20", "tab20b", "tab20c"]

# Last-resort fallback once even the chained qualitative palettes run out.
_CONTINUOUS_OVERFLOW_PALETTE = "viridis"


def _generate_auto_colors(n_colors: int, palette: str) -> List[str]:
    """
    Generate n_colors distinct hex color strings from a matplotlib colormap.

    Arguments:
        n_colors: Number of colors to generate. If 0, returns an empty list.
        palette: Matplotlib colormap name (e.g. "Set2", "tab10").

    Returns:
        List of hex color strings.
    """
    if n_colors == 0:
        return []

    colormap = plt.get_cmap(palette)

    # ListedColormap (qualitative palettes) has a finite `.N` swatches. Sampling
    # more points than that (e.g. 17 age values from Set2's 8 colors) wraps
    # multiple groups onto the same swatch. Chain in bigger discrete palettes
    # first so every group still gets its own clearly distinct color.
    if isinstance(colormap, mcolors.ListedColormap) and n_colors > colormap.N:
        chained_colors = []
        for chain_palette_name in _QUALITATIVE_OVERFLOW_CHAIN:
            chained_colors.extend(plt.get_cmap(chain_palette_name).colors)
        if n_colors <= len(chained_colors):
            return [mcolors.to_hex(color) for color in chained_colors[:n_colors]]
        # More groups than even the chained palettes can cover distinctly —
        # only then fall back to a continuous colormap.
        colormap = plt.get_cmap(_CONTINUOUS_OVERFLOW_PALETTE)

    # Sample colors evenly across the colormap range [0, 1].
    sample_points = np.linspace(0, 1, n_colors, endpoint=False)
    hex_colors = []
    for point in sample_points:
        r, g, b, _ = colormap(point)
        hex_colors.append(f"#{int(r * 255):02x}{int(g * 255):02x}{int(b * 255):02x}")

    return hex_colors
