"""
test_analysis_colors.py

Unit tests for mito_marker.analysis.colors.

Tests verify:
  - All condition values present in the AnnData get a color assignment.
  - subject_ID values are excluded from the condition palette.
  - Float columns (age) are excluded from the condition palette.
  - Bool columns (FlowAI_Pass) — their string representations are included.
  - PREFERRED_CONDITION_COLORS overrides take precedence over auto-assigned colors.
  - assign_color_palette() is idempotent: calling it twice does not change existing assignments.
  - get_color_for_value() returns the correct color from the stored palette.
  - get_color_for_value() returns the fallback color for unknown values.
  - get_subject_colors() returns one color per subject ID.
  - Colors are valid hex strings (e.g. "#rrggbb").
  - Empty AnnData (no filterable columns) produces an empty palette.
  - set_group_colors() stores hex colors in .uns['group_colors'], converts
    names and RGB tuples, stores numeric keys as text, merges successive calls,
    rejects invalid colors, reports where each value is found, and survives
    subsetting and an .h5ad round trip.
  - Colors set with set_group_colors() win over PREFERRED_CONDITION_COLORS and
    .uns['color_palette'], also for subject_ID and combined labels.
  - Every group figure keeps a group's color when it shows fewer groups.
"""

import re

import anndata
import numpy as np
import pandas as pd
import pytest

from mito_marker.analysis import age_plot as age_plot_module
from mito_marker.analysis import channel_intensity_plot as channel_intensity_module
from mito_marker.analysis import distribution_plots as distribution_module
from mito_marker.analysis import pca_plot as pca_module
from mito_marker.analysis import radar_plot as radar_module
from mito_marker.analysis import time_curve as time_curve_module
from mito_marker.analysis import umap_plot as umap_module
from mito_marker.analysis.colors import (
    COLOR_PALETTE_KEY,
    GROUP_COLORS_KEY,
    _get_stored_group_colors,
    _lookup_fixed_group_color,
    assign_color_palette,
    get_color_for_value,
    get_subject_colors,
    set_group_colors,
)
from mito_marker.controlled_vocabulary import PREFERRED_CONDITION_COLORS


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_HEX_COLOR_PATTERN = re.compile(r"^#[0-9a-f]{6}$", re.IGNORECASE)


def _is_valid_hex_color(color: str) -> bool:
    return bool(_HEX_COLOR_PATTERN.match(color))


def _make_test_anndata(
    n_obs: int = 60,
    include_diet: bool = True,
    include_dilution: bool = True,
    include_flowai: bool = True,
    include_age: bool = True,
    include_subject: bool = True,
) -> anndata.AnnData:
    """
    Build a minimal AnnData with a subset of FILTERABLE_OBS_COLUMNS populated.

    diet: "AL" / "IF"
    dilution: "Diluted" / "Not_Diluted"
    FlowAI_Pass: bool True/False
    age: float (10.0 or 20.0)
    subject_ID: "S001"/"S002"/"S003"
    """
    np.random.seed(42)
    x_matrix = np.random.randn(n_obs, 5).astype(np.float32)
    obs_dict = {}

    if include_subject:
        subjects = ["S001", "S002", "S003"]
        obs_dict["subject_ID"] = np.tile(subjects, n_obs // len(subjects) + 1)[:n_obs]

    if include_diet:
        obs_dict["diet"] = np.where(np.arange(n_obs) % 2 == 0, "AL", "IF")

    if include_dilution:
        dilution_values = ["Diluted", "Not_Diluted"]
        obs_dict["dilution"] = np.tile(dilution_values, n_obs // 2 + 1)[:n_obs]

    if include_flowai:
        obs_dict["FlowAI_Pass"] = np.tile([True, False], n_obs // 2 + 1)[:n_obs].astype(bool)

    if include_age:
        obs_dict["age"] = np.tile([10.0, 20.0], n_obs // 2 + 1)[:n_obs].astype(np.float32)

    obs = pd.DataFrame(obs_dict)
    var = pd.DataFrame(index=[f"CH{i}" for i in range(5)])
    return anndata.AnnData(X=x_matrix, obs=obs, var=var)


# ---------------------------------------------------------------------------
# Tests: assign_color_palette — basic palette coverage
# ---------------------------------------------------------------------------


class TestAssignColorPaletteBasic:
    """Test that condition values receive colors and non-condition values are excluded."""

    def test_returns_anndata_object(self):
        adata = _make_test_anndata()
        result = assign_color_palette(adata)
        assert isinstance(result, anndata.AnnData)

    def test_returns_same_object(self):
        """assign_color_palette() modifies in-place and returns the same object."""
        adata = _make_test_anndata()
        result = assign_color_palette(adata)
        assert result is adata

    def test_uns_key_created(self):
        adata = _make_test_anndata()
        assign_color_palette(adata)
        assert COLOR_PALETTE_KEY in adata.uns

    def test_uns_palette_is_dict(self):
        adata = _make_test_anndata()
        assign_color_palette(adata)
        assert isinstance(adata.uns[COLOR_PALETTE_KEY], dict)

    def test_diet_values_get_colors(self):
        adata = _make_test_anndata()
        assign_color_palette(adata)
        palette = adata.uns[COLOR_PALETTE_KEY]
        assert "AL" in palette
        assert "IF" in palette

    def test_dilution_values_get_colors(self):
        adata = _make_test_anndata()
        assign_color_palette(adata)
        palette = adata.uns[COLOR_PALETTE_KEY]
        assert "Diluted" in palette
        assert "Not_Diluted" in palette

    def test_flowai_pass_values_get_colors(self):
        """FlowAI_Pass is bool — its string representations 'True'/'False' should be in palette."""
        adata = _make_test_anndata()
        assign_color_palette(adata)
        palette = adata.uns[COLOR_PALETTE_KEY]
        assert "True" in palette
        assert "False" in palette

    def test_subject_id_excluded_from_palette(self):
        """subject_ID values must NOT appear in the condition color palette."""
        adata = _make_test_anndata()
        assign_color_palette(adata)
        palette = adata.uns[COLOR_PALETTE_KEY]
        assert "S001" not in palette
        assert "S002" not in palette
        assert "S003" not in palette

    def test_float_age_excluded_from_palette(self):
        """Numerical float columns (age) must NOT be in the condition palette."""
        adata = _make_test_anndata()
        assign_color_palette(adata)
        palette = adata.uns[COLOR_PALETTE_KEY]
        # Age values are 10.0 and 20.0 → their string representations should not be present
        assert "10.0" not in palette
        assert "20.0" not in palette
        assert "10" not in palette
        assert "20" not in palette

    def test_all_colors_are_valid_hex(self):
        adata = _make_test_anndata()
        assign_color_palette(adata)
        palette = adata.uns[COLOR_PALETTE_KEY]
        for value, color in palette.items():
            assert _is_valid_hex_color(color), (
                f"Color '{color}' for value '{value}' is not a valid #rrggbb hex string"
            )

    def test_palette_size_matches_condition_values(self):
        """Palette should contain exactly the condition values: AL, IF, Diluted, Not_Diluted, True, False."""
        adata = _make_test_anndata()
        assign_color_palette(adata)
        palette = adata.uns[COLOR_PALETTE_KEY]
        # These are the expected condition values from the test AnnData
        expected_condition_values = {"AL", "IF", "Diluted", "Not_Diluted", "True", "False"}
        assert set(palette.keys()) == expected_condition_values


# ---------------------------------------------------------------------------
# Tests: idempotency
# ---------------------------------------------------------------------------


class TestAssignColorPaletteIdempotency:
    """Calling assign_color_palette() twice must not change existing assignments."""

    def test_second_call_does_not_change_colors(self):
        adata = _make_test_anndata()
        assign_color_palette(adata)
        first_palette = dict(adata.uns[COLOR_PALETTE_KEY])

        assign_color_palette(adata)
        second_palette = adata.uns[COLOR_PALETTE_KEY]

        assert first_palette == second_palette

    def test_second_call_preserves_all_keys(self):
        adata = _make_test_anndata()
        assign_color_palette(adata)
        keys_after_first = set(adata.uns[COLOR_PALETTE_KEY].keys())

        assign_color_palette(adata)
        keys_after_second = set(adata.uns[COLOR_PALETTE_KEY].keys())

        assert keys_after_first == keys_after_second

    def test_pre_existing_palette_entry_is_preserved(self):
        """If a color is already stored in .uns['color_palette'], it must not be overwritten."""
        adata = _make_test_anndata()
        # Pre-seed a custom color before calling assign_color_palette
        adata.uns[COLOR_PALETTE_KEY] = {"AL": "#aabbcc"}

        assign_color_palette(adata)
        assert adata.uns[COLOR_PALETTE_KEY]["AL"] == "#aabbcc"


# ---------------------------------------------------------------------------
# Tests: PREFERRED_CONDITION_COLORS override
# ---------------------------------------------------------------------------


class TestPreferredConditionColorsOverride:
    """PREFERRED_CONDITION_COLORS from controlled_vocabulary must take precedence."""

    def test_preferred_color_overrides_auto(self, monkeypatch):
        """When PREFERRED_CONDITION_COLORS contains a value, that hex must be used."""
        import mito_marker.analysis.colors as colors_module

        # Temporarily inject an override for "AL"
        monkeypatch.setattr(
            colors_module,
            "PREFERRED_CONDITION_COLORS",
            {"AL": "#123456"},
        )
        adata = _make_test_anndata()
        assign_color_palette(adata)
        assert adata.uns[COLOR_PALETTE_KEY]["AL"] == "#123456"

    def test_non_overridden_values_get_auto_colors(self, monkeypatch):
        """Values NOT in PREFERRED_CONDITION_COLORS still receive a valid auto color."""
        import mito_marker.analysis.colors as colors_module

        monkeypatch.setattr(
            colors_module,
            "PREFERRED_CONDITION_COLORS",
            {"AL": "#123456"},
        )
        adata = _make_test_anndata()
        assign_color_palette(adata)
        palette = adata.uns[COLOR_PALETTE_KEY]
        # "IF" is not overridden — should still have a valid color
        assert "IF" in palette
        assert _is_valid_hex_color(palette["IF"])
        # And the override must not bleed into "IF"
        assert palette["IF"] != "#123456"

    def test_preferred_color_survives_second_call(self, monkeypatch):
        """After two calls, the preferred color must remain unchanged."""
        import mito_marker.analysis.colors as colors_module

        monkeypatch.setattr(
            colors_module,
            "PREFERRED_CONDITION_COLORS",
            {"IF": "#fedcba"},
        )
        adata = _make_test_anndata()
        assign_color_palette(adata)
        assign_color_palette(adata)
        assert adata.uns[COLOR_PALETTE_KEY]["IF"] == "#fedcba"


# ---------------------------------------------------------------------------
# Tests: edge cases
# ---------------------------------------------------------------------------


class TestAssignColorPaletteEdgeCases:
    """Edge cases: empty AnnData, only subject column, only float column."""

    def test_no_condition_columns_produces_empty_palette(self):
        """If the only column is subject_ID (excluded), the palette should be empty."""
        adata = _make_test_anndata(
            include_diet=False,
            include_dilution=False,
            include_flowai=False,
            include_age=False,
            include_subject=True,
        )
        assign_color_palette(adata)
        assert adata.uns[COLOR_PALETTE_KEY] == {}

    def test_only_float_column_produces_empty_palette(self):
        """A float age column alone yields no condition values."""
        adata = _make_test_anndata(
            include_diet=False,
            include_dilution=False,
            include_flowai=False,
            include_age=True,
            include_subject=False,
        )
        assign_color_palette(adata)
        assert adata.uns[COLOR_PALETTE_KEY] == {}

    def test_diet_only_palette(self):
        """Only diet column → palette contains exactly 'AL' and 'IF'."""
        adata = _make_test_anndata(
            include_diet=True,
            include_dilution=False,
            include_flowai=False,
            include_age=False,
            include_subject=False,
        )
        assign_color_palette(adata)
        palette = adata.uns[COLOR_PALETTE_KEY]
        assert set(palette.keys()) == {"AL", "IF"}

    def test_anndata_without_any_filterable_columns(self):
        """AnnData with no FILTERABLE_OBS_COLUMNS present → empty palette."""
        x_matrix = np.random.randn(20, 3).astype(np.float32)
        obs = pd.DataFrame({"custom_column": ["A"] * 20})
        var = pd.DataFrame(index=["CH0", "CH1", "CH2"])
        adata = anndata.AnnData(X=x_matrix, obs=obs, var=var)
        assign_color_palette(adata)
        assert adata.uns[COLOR_PALETTE_KEY] == {}


# ---------------------------------------------------------------------------
# Tests: get_color_for_value
# ---------------------------------------------------------------------------


class TestGetColorForValue:
    """Unit tests for get_color_for_value() lookup helper."""

    def test_returns_stored_color(self):
        adata = _make_test_anndata()
        assign_color_palette(adata)
        color = get_color_for_value(adata, "AL")
        assert _is_valid_hex_color(color)
        assert color == adata.uns[COLOR_PALETTE_KEY]["AL"]

    def test_returns_fallback_for_unknown_value(self):
        adata = _make_test_anndata()
        assign_color_palette(adata)
        color = get_color_for_value(adata, "NonExistentValue")
        assert color == "#999999"

    def test_custom_fallback_color(self):
        adata = _make_test_anndata()
        assign_color_palette(adata)
        color = get_color_for_value(adata, "UnknownCondition", fallback_color="#ff0000")
        assert color == "#ff0000"

    def test_returns_fallback_when_no_palette_in_uns(self):
        """If .uns has no color_palette at all, must return the fallback."""
        x_matrix = np.random.randn(10, 3).astype(np.float32)
        obs = pd.DataFrame({"subject_ID": ["S001"] * 10})
        var = pd.DataFrame(index=["CH0", "CH1", "CH2"])
        adata = anndata.AnnData(X=x_matrix, obs=obs, var=var)
        color = get_color_for_value(adata, "AL")
        assert color == "#999999"

    def test_condition_value_cast_to_string(self):
        """Condition values are cast to str before lookup, so passing True looks up 'True'."""
        adata = _make_test_anndata()
        assign_color_palette(adata)
        # FlowAI_Pass stores 'True'/'False' in the palette
        color_via_string = get_color_for_value(adata, "True")
        color_via_bool = get_color_for_value(adata, True)
        assert color_via_string == color_via_bool


# ---------------------------------------------------------------------------
# Tests: get_subject_colors
# ---------------------------------------------------------------------------


class TestGetSubjectColors:
    """Unit tests for get_subject_colors() — colors generated at plot time."""

    def test_returns_one_color_per_subject(self):
        subject_ids = ["S001", "S002", "S003", "S004"]
        result = get_subject_colors(subject_ids)
        assert len(result) == 4

    def test_all_subject_colors_are_valid_hex(self):
        subject_ids = ["S001", "S002", "S003"]
        result = get_subject_colors(subject_ids)
        for sid, color in result.items():
            assert _is_valid_hex_color(color), (
                f"Color '{color}' for subject '{sid}' is not valid hex"
            )

    def test_subject_ids_are_keys(self):
        subject_ids = ["SubjectA", "SubjectB"]
        result = get_subject_colors(subject_ids)
        assert set(result.keys()) == {"SubjectA", "SubjectB"}

    def test_empty_list_returns_empty_dict(self):
        result = get_subject_colors([])
        assert result == {}

    def test_single_subject_returns_one_color(self):
        result = get_subject_colors(["OnlyOne"])
        assert len(result) == 1
        assert _is_valid_hex_color(result["OnlyOne"])

    def test_different_palettes_produce_different_colors(self):
        subject_ids = ["S001", "S002"]
        result_tab10 = get_subject_colors(subject_ids, palette="tab10")
        result_set2 = get_subject_colors(subject_ids, palette="Set2")
        # Different palettes should typically yield different colors
        assert result_tab10 != result_set2


# ---------------------------------------------------------------------------
# Tests: set_group_colors — colors chosen in the notebook
# ---------------------------------------------------------------------------


def _make_group_anndata() -> anndata.AnnData:
    """
    Build an AnnData with a condition, a notebook-made age_group column, a float
    age, and subject IDs: the columns a colleague colors figures by.
    """
    n_obs = 12
    obs = pd.DataFrame(
        {
            "condition": np.tile(["Control", "KO"], n_obs // 2),
            "age_group": np.repeat(["Adult", "Middle", "Aged"], n_obs // 3),
            "age": np.repeat([3.0, 12.0, 24.0], n_obs // 3),
            "subject_ID": np.repeat(["S1", "S2", "S3", "S4"], n_obs // 4),
        },
        index=[f"event_{index}" for index in range(n_obs)],
    )
    var = pd.DataFrame(index=[f"CH{index}" for index in range(3)])
    data_matrix = np.random.default_rng(0).normal(size=(n_obs, 3)).astype(np.float32)
    return anndata.AnnData(X=data_matrix, obs=obs, var=var)


class TestSetGroupColors:
    """Unit tests for set_group_colors()."""

    def test_stores_hex_colors_in_uns_and_returns_same_object(self):
        group_anndata = _make_group_anndata()
        returned = set_group_colors(group_anndata, {"Adult": "#1B9E77", "Aged": "#7570b3"})
        assert returned is group_anndata
        assert group_anndata.uns[GROUP_COLORS_KEY] == {"Adult": "#1b9e77", "Aged": "#7570b3"}

    def test_color_names_and_rgb_tuples_become_hex(self):
        group_anndata = _make_group_anndata()
        set_group_colors(group_anndata, {"Control": "red", "KO": (0.0, 0.0, 1.0)})
        assert group_anndata.uns[GROUP_COLORS_KEY] == {"Control": "#ff0000", "KO": "#0000ff"}

    def test_numeric_keys_are_stored_as_text(self):
        group_anndata = _make_group_anndata()
        set_group_colors(group_anndata, {3.0: "#fee391"})
        assert group_anndata.uns[GROUP_COLORS_KEY] == {"3.0": "#fee391"}

    def test_second_call_adds_and_replaces(self):
        group_anndata = _make_group_anndata()
        set_group_colors(group_anndata, {"Adult": "#111111", "Aged": "#222222"})
        set_group_colors(group_anndata, {"Aged": "#333333", "Middle": "#444444"})
        assert group_anndata.uns[GROUP_COLORS_KEY] == {
            "Adult": "#111111",
            "Aged": "#333333",
            "Middle": "#444444",
        }

    def test_invalid_color_raises_and_leaves_uns_untouched(self):
        group_anndata = _make_group_anndata()
        with pytest.raises(ValueError, match="Adult"):
            set_group_colors(group_anndata, {"Adult": "not-a-color", "Aged": "#7570b3"})
        assert GROUP_COLORS_KEY not in group_anndata.uns

    def test_non_dict_raises_type_error(self):
        group_anndata = _make_group_anndata()
        with pytest.raises(TypeError):
            set_group_colors(group_anndata, [("Adult", "#1b9e77")])

    def test_console_reports_columns_and_warns_for_unknown_values(self, capsys):
        group_anndata = _make_group_anndata()
        set_group_colors(group_anndata, {"Adult": "#1b9e77", "12.0": "#fe9929", "3": "#000000"})
        console_output = capsys.readouterr().out
        adult_line = next(line for line in console_output.splitlines() if "Adult" in line)
        assert "age_group" in adult_line
        age_line = next(line for line in console_output.splitlines() if "12.0" in line)
        assert "age" in age_line
        assert "WARNING" in console_output
        assert "['3']" in console_output

    def test_combined_label_is_recognised(self, capsys):
        group_anndata = _make_group_anndata()
        set_group_colors(group_anndata, {"Control / Adult": "#1b9e77"})
        console_output = capsys.readouterr().out
        assert "combined label" in console_output
        assert "WARNING" not in console_output

    def test_colors_follow_subsetting_and_h5ad_round_trip(self, tmp_path):
        group_anndata = _make_group_anndata()
        set_group_colors(group_anndata, {"Adult": "#1b9e77", "3.0": "#fee391"})
        subset_anndata = group_anndata[group_anndata.obs["condition"] == "KO"].copy()
        assert subset_anndata.uns[GROUP_COLORS_KEY]["Adult"] == "#1b9e77"

        h5ad_path = tmp_path / "group_colors.h5ad"
        subset_anndata.write_h5ad(h5ad_path)
        reloaded_anndata = anndata.read_h5ad(h5ad_path)
        assert dict(reloaded_anndata.uns[GROUP_COLORS_KEY]) == {
            "Adult": "#1b9e77",
            "3.0": "#fee391",
        }


class TestGroupColorPriority:
    """set_group_colors() > PREFERRED_CONDITION_COLORS > .uns['color_palette']."""

    def test_group_colors_win_over_preferred_and_palette(self):
        group_anndata = _make_group_anndata()
        preferred_value = "AL"
        assert preferred_value in PREFERRED_CONDITION_COLORS
        group_anndata.uns[COLOR_PALETTE_KEY] = {preferred_value: "#000000"}
        assert _lookup_fixed_group_color(group_anndata, preferred_value) == (
            PREFERRED_CONDITION_COLORS[preferred_value]
        )
        set_group_colors(group_anndata, {preferred_value: "#123456"})
        assert _lookup_fixed_group_color(group_anndata, preferred_value) == "#123456"

    def test_palette_used_when_no_other_source(self):
        group_anndata = _make_group_anndata()
        group_anndata.uns[COLOR_PALETTE_KEY] = {"Adult": "#abcdef"}
        assert _lookup_fixed_group_color(group_anndata, "Adult") == "#abcdef"
        assert _lookup_fixed_group_color(group_anndata, "Middle") is None

    def test_numeric_group_value_matches_text_key(self):
        group_anndata = _make_group_anndata()
        set_group_colors(group_anndata, {"12.0": "#fe9929"})
        assert _lookup_fixed_group_color(group_anndata, 12.0) == "#fe9929"

    def test_get_color_for_value_reads_group_colors_first(self):
        group_anndata = _make_group_anndata()
        group_anndata.uns[COLOR_PALETTE_KEY] = {"Control": "#000000"}
        set_group_colors(group_anndata, {"Control": "#377eb8"})
        assert get_color_for_value(group_anndata, "Control") == "#377eb8"

    def test_stored_group_colors_overlay_the_palette(self):
        group_anndata = _make_group_anndata()
        group_anndata.uns[COLOR_PALETTE_KEY] = {"Control": "#000000", "KO": "#111111"}
        set_group_colors(group_anndata, {"Control": "#377eb8"})
        assert _get_stored_group_colors(group_anndata) == {
            "Control": "#377eb8",
            "KO": "#111111",
        }


# Each entry builds the color map one figure module uses for a single
# condition-like column, given the group values that figure shows.
_FIGURE_COLOR_BUILDERS = {
    "radar": lambda anndata_object, column, values: radar_module._build_color_map(
        anndata_object, column, pd.Series(values)
    ),
    "umap": lambda anndata_object, column, values: umap_module._build_color_map_umap(
        anndata_object, column, values
    ),
    "pca": lambda anndata_object, column, values: pca_module._build_color_map(
        anndata_object, column, values
    ),
    "distribution": lambda anndata_object, column, values: (
        distribution_module._build_color_map(anndata_object, pd.Series(values))
    ),
    "age_plot": lambda anndata_object, column, values: age_plot_module._build_color_map(
        anndata_object, values
    ),
    "channel_intensity": lambda anndata_object, column, values: (
        channel_intensity_module._build_color_map(anndata_object, values)
    ),
    "time_curve": lambda anndata_object, column, values: (
        time_curve_module._build_group_color_map(anndata_object, values)
    ),
}


class TestGroupColorsAcrossFigures:
    """A group keeps its color in every figure, whatever groups the figure shows."""

    @pytest.mark.parametrize("figure_name", sorted(_FIGURE_COLOR_BUILDERS))
    def test_without_fixed_colors_a_missing_group_shifts_colors(self, figure_name):
        # Documents the problem set_group_colors() solves: "Middle" changes
        # color when "Aged" is not shown.
        build_color_map = _FIGURE_COLOR_BUILDERS[figure_name]
        group_anndata = _make_group_anndata()
        three_groups = build_color_map(group_anndata, "age_group", ["Adult", "Aged", "Middle"])
        two_groups = build_color_map(group_anndata, "age_group", ["Adult", "Middle"])
        assert three_groups["Middle"] != two_groups["Middle"]

    @pytest.mark.parametrize("figure_name", sorted(_FIGURE_COLOR_BUILDERS))
    def test_fixed_colors_stay_the_same_when_a_group_is_missing(self, figure_name):
        build_color_map = _FIGURE_COLOR_BUILDERS[figure_name]
        group_anndata = _make_group_anndata()
        chosen_colors = {"Adult": "#1b9e77", "Middle": "#d95f02", "Aged": "#7570b3"}
        set_group_colors(group_anndata, chosen_colors)
        three_groups = build_color_map(group_anndata, "age_group", ["Adult", "Aged", "Middle"])
        two_groups = build_color_map(group_anndata, "age_group", ["Adult", "Middle"])
        assert three_groups == chosen_colors
        assert two_groups == {"Adult": "#1b9e77", "Middle": "#d95f02"}

    @pytest.mark.parametrize("figure_name", ["radar", "umap", "pca"])
    def test_subject_colors_can_be_fixed(self, figure_name):
        build_color_map = _FIGURE_COLOR_BUILDERS[figure_name]
        group_anndata = _make_group_anndata()
        set_group_colors(group_anndata, {"S2": "#e41a1c"})
        subject_colors = build_color_map(group_anndata, "subject_ID", ["S1", "S2", "S3"])
        assert subject_colors["S2"] == "#e41a1c"
        assert len(set(subject_colors.values())) == 3

    @pytest.mark.parametrize("figure_name", ["umap", "pca"])
    def test_combined_labels_can_be_fixed(self, figure_name):
        build_color_map = _FIGURE_COLOR_BUILDERS[figure_name]
        group_anndata = _make_group_anndata()
        set_group_colors(group_anndata, {"KO / Aged": "#e41a1c"})
        combined_colors = build_color_map(
            group_anndata, ["condition", "age_group"], ["Control / Aged", "KO / Aged"]
        )
        assert combined_colors["KO / Aged"] == "#e41a1c"
        assert combined_colors["Control / Aged"] != "#e41a1c"

    def test_radar_combined_labels_can_be_fixed(self):
        group_anndata = _make_group_anndata()
        set_group_colors(group_anndata, {"KO / Aged": "#e41a1c"})
        group_labels = radar_module._get_group_labels(group_anndata, ["condition", "age_group"])
        combined_colors = radar_module._build_color_map(
            group_anndata, ["condition", "age_group"], group_labels
        )
        assert combined_colors["KO / Aged"] == "#e41a1c"
