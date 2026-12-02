"""
test_analysis_shap_feature_groups.py

Unit tests for mito_marker.analysis.shap_feature_groups (ADR-025).

Covers:
  assign_feature_groups():
    - TEM measures go to their category (Size, Shape, Intensity, Cristae Orientation).
    - Bag feature names are split into measure + statistic label.
    - SFC channels go to scatter or to their laser family (raw, aggregated,
      with a marker word appended); names that only start like a channel do not.
    - Cluster-fraction columns go to "Cluster composition"; unknown names to "Other".
    - Custom feature_groups: a measure covers all its bag statistics;
      a name listed twice raises ValueError.

  compute_shap_group_shares():
    - Grouped SHAP: opposite SHAP values inside one group cancel (hand-computed).
    - Shares of every row add up to 1; the reference row = features per group / total.
    - "True class" rows use the samples of that class only.
    - Several outputs: absolute group contributions averaged over the outputs;
      a 3D array gives the same table as the equivalent list.
    - The statistic grouping exists only for bag features.
    - Inconsistent shapes and non-finite values raise ValueError.

  plot_shap_feature_groups():
    - Draws a figure and returns the table with an explained_output column.
    - Skips the figure when every feature falls in one group.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from mito_marker.analysis.shap_feature_groups import (  # noqa: E402
    ALL_SAMPLES_ROW,
    CLUSTER_COMPOSITION_FAMILY,
    FAMILY_GROUPING,
    OTHER_GROUP,
    REFERENCE_ROW,
    STATISTIC_GROUPING,
    assign_feature_groups,
    compute_shap_group_shares,
    plot_shap_feature_groups,
)
from mito_marker.controlled_vocabulary import SFC_SCATTER_FAMILY  # noqa: E402


@pytest.fixture(autouse=True)
def _close_figures(monkeypatch):
    """Keep figures open during a test (plt.show is a no-op), close them afterwards."""
    monkeypatch.setattr(plt, "show", lambda *args, **kwargs: None)
    yield
    plt.close("all")


def _share(table: pd.DataFrame, grouping: str, row: str, group: str) -> float:
    """Read one share from the long shares table."""
    selected = table[(table["grouping"] == grouping) & (table["row"] == row) & (table["group"] == group)]
    assert len(selected) == 1, f"expected one row for {grouping}/{row}/{group}, got {len(selected)}"
    return float(selected["share"].iloc[0])


# ---------------------------------------------------------------------------
# assign_feature_groups
# ---------------------------------------------------------------------------


class TestAssignFeatureGroups:
    def test_tem_measures_get_their_category(self):
        table = assign_feature_groups(
            ["Mito_Area", "Mito_Solidity", "Mito_MeanInt", "CristaeOrientation_Major"]
        ).set_index("feature")
        assert table.loc["Mito_Area", "family"] == "Size"
        assert table.loc["Mito_Solidity", "family"] == "Shape"
        assert table.loc["Mito_MeanInt", "family"] == "Intensity"
        assert table.loc["CristaeOrientation_Major", "family"] == "Cristae Orientation"
        assert table["statistic"].isna().all()

    def test_bag_names_are_split_into_measure_and_statistic(self):
        table = assign_feature_groups(
            ["Mito_Area__mean", "Mito_Area__std", "Mito_AR__median", "Mito_AR__skew"]
        ).set_index("feature")
        assert table.loc["Mito_Area__std", "measure"] == "Mito_Area"
        assert table.loc["Mito_Area__std", "family"] == "Size"
        assert table.loc["Mito_AR__skew", "family"] == "Shape"
        assert table["statistic"].tolist() == ["Mean", "Spread (SD)", "Median", "Asymmetry (skew)"]

    @pytest.mark.parametrize("channel, expected_family", [
        ("FSC-A", SFC_SCATTER_FAMILY),
        ("SSC-B-A", SFC_SCATTER_FAMILY),
        ("UV3-A", "UV laser (355 nm)"),
        ("V12-H", "Violet laser (405 nm)"),
        ("B7-W", "Blue laser (488 nm)"),
        ("YG10-A", "Yellow-green laser (561 nm)"),
        ("R8-A", "Red laser (640 nm)"),
        ("UV-A", "UV laser (355 nm)"),            # aggregate_sfc_channels_by_color() output
        ("R1-A MitoTracker", "Red laser (640 nm)"),  # marker word appended to the channel
        ("Roundness", OTHER_GROUP),                # starts with R but is not a channel
        ("B_cells", OTHER_GROUP),
        ("feature_0", OTHER_GROUP),
    ])
    def test_sfc_channel_families(self, channel, expected_family):
        table = assign_feature_groups([f"{channel}__mean"])
        assert table["family"].iloc[0] == expected_family

    def test_cluster_fraction_goes_to_cluster_composition(self):
        table = assign_feature_groups(["cluster_0__fraction", "cluster_12__fraction"])
        assert (table["family"] == CLUSTER_COMPOSITION_FAMILY).all()
        assert (table["statistic"] == "Cluster fraction").all()

    def test_unknown_suffix_is_not_a_statistic(self):
        table = assign_feature_groups(["Mito_Area__zscore"])
        assert table["measure"].iloc[0] == "Mito_Area__zscore"
        assert table["statistic"].iloc[0] is None

    def test_custom_groups_cover_all_statistics_of_a_measure(self):
        table = assign_feature_groups(
            ["Mito_Area__mean", "Mito_Area__std", "Mito_AR__mean", "UV1-A__mean"],
            feature_groups={"Morpho": ["Mito_Area", "Mito_AR__mean"]},
        ).set_index("feature")
        assert table.loc["Mito_Area__mean", "family"] == "Morpho"
        assert table.loc["Mito_Area__std", "family"] == "Morpho"
        assert table.loc["Mito_AR__mean", "family"] == "Morpho"
        assert table.loc["UV1-A__mean", "family"] == OTHER_GROUP

    def test_custom_groups_refuse_a_name_listed_twice(self):
        with pytest.raises(ValueError, match="two groups"):
            assign_feature_groups(["Mito_Area"], feature_groups={"A": ["Mito_Area"], "B": ["Mito_Area"]})


# ---------------------------------------------------------------------------
# compute_shap_group_shares
# ---------------------------------------------------------------------------


class TestComputeShapGroupShares:
    def test_opposite_values_inside_a_group_cancel(self):
        """Grouped SHAP (ADR-025): Size pushes +1 and -1 → net 0; Shape alone carries everything.

        Summing |SHAP| per feature (the rejected alternative) would instead give
        Size (1 + 1 + 2 + 2) / (6 + 0.5 + 0.5) = 6/7.
        """
        shap_values = np.array([
            [1.0, -1.0, 0.5],
            [2.0, -2.0, -0.5],
        ])
        table = compute_shap_group_shares(shap_values, ["Mito_Area", "Mito_Perimeter", "Mito_AR"])
        assert _share(table, FAMILY_GROUPING, ALL_SAMPLES_ROW, "Size") == pytest.approx(0.0)
        assert _share(table, FAMILY_GROUPING, ALL_SAMPLES_ROW, "Shape") == pytest.approx(1.0)

    def test_hand_computed_shares_and_reference(self):
        # Size net push per sample: 0.3, 0.1 → mean 0.2; Shape: 0.2, 0.6 → mean 0.4.
        shap_values = np.array([
            [0.2, 0.1, -0.2],
            [-0.1, 0.2, 0.6],
        ])
        table = compute_shap_group_shares(shap_values, ["Mito_Area", "Mito_Perimeter", "Mito_AR"])
        assert _share(table, FAMILY_GROUPING, ALL_SAMPLES_ROW, "Size") == pytest.approx(0.2 / 0.6)
        assert _share(table, FAMILY_GROUPING, ALL_SAMPLES_ROW, "Shape") == pytest.approx(0.4 / 0.6)
        assert _share(table, FAMILY_GROUPING, REFERENCE_ROW, "Size") == pytest.approx(2 / 3)
        assert _share(table, FAMILY_GROUPING, REFERENCE_ROW, "Shape") == pytest.approx(1 / 3)

    def test_every_row_adds_up_to_one(self):
        rng = np.random.default_rng(0)
        names = [f"{measure}__{statistic}" for measure in ("Mito_Area", "Mito_AR", "Skewness", "UV1-A")
                 for statistic in ("mean", "std")]
        labels = rng.choice(["Old", "Young"], 40)
        table = compute_shap_group_shares(rng.normal(size=(40, len(names))), names, labels)
        row_sums = table.groupby(["grouping", "row"])["share"].sum()
        assert np.allclose(row_sums.to_numpy(), 1.0)
        assert set(table["grouping"]) == {FAMILY_GROUPING, STATISTIC_GROUPING}

    def test_true_class_rows_use_their_samples_only(self):
        # Sample 0 (class A) only uses Size; sample 1 (class B) only uses Shape.
        shap_values = np.array([[0.5, 0.0], [0.0, 0.5]])
        table = compute_shap_group_shares(shap_values, ["Mito_Area", "Mito_AR"], sample_labels=["A", "B"])
        assert _share(table, FAMILY_GROUPING, "True class: A", "Size") == pytest.approx(1.0)
        assert _share(table, FAMILY_GROUPING, "True class: B", "Shape") == pytest.approx(1.0)
        assert _share(table, FAMILY_GROUPING, ALL_SAMPLES_ROW, "Size") == pytest.approx(0.5)
        n_samples = table.loc[table["row"] == "True class: A", "n_samples"].iloc[0]
        assert n_samples == 1

    def test_several_outputs_are_averaged_in_absolute_value(self):
        # Class 0: Size +0.4, Shape 0; class 1: Size -0.4, Shape +0.2.
        # Absolute values averaged over classes: Size 0.4, Shape 0.1 → shares 0.8 / 0.2.
        class_0 = np.array([[0.4, 0.0]])
        class_1 = np.array([[-0.4, 0.2]])
        names = ["Mito_Area", "Mito_AR"]
        table = compute_shap_group_shares([class_0, class_1], names)
        assert _share(table, FAMILY_GROUPING, ALL_SAMPLES_ROW, "Size") == pytest.approx(0.8)
        table_3d = compute_shap_group_shares(np.stack([class_0, class_1], axis=2), names)
        pd.testing.assert_frame_equal(table, table_3d)

    def test_no_statistic_grouping_without_bag_features(self):
        table = compute_shap_group_shares(np.ones((3, 2)), ["Mito_Area", "Mito_AR"])
        assert set(table["grouping"]) == {FAMILY_GROUPING}

    def test_all_zero_shap_gives_zero_shares(self):
        table = compute_shap_group_shares(np.zeros((3, 2)), ["Mito_Area", "Mito_AR"])
        data_rows = table[table["row"] != REFERENCE_ROW]
        assert (data_rows["share"] == 0).all()

    def test_wrong_number_of_names_raises(self):
        with pytest.raises(ValueError, match="feature_names"):
            compute_shap_group_shares(np.ones((3, 2)), ["Mito_Area"])

    def test_wrong_number_of_labels_raises(self):
        with pytest.raises(ValueError, match="sample_labels"):
            compute_shap_group_shares(np.ones((3, 2)), ["Mito_Area", "Mito_AR"], sample_labels=["A"])

    def test_nan_raises(self):
        with pytest.raises(ValueError, match="NaN"):
            compute_shap_group_shares(np.array([[np.nan, 1.0]]), ["Mito_Area", "Mito_AR"])


# ---------------------------------------------------------------------------
# plot_shap_feature_groups
# ---------------------------------------------------------------------------


class TestPlotShapFeatureGroups:
    def test_draws_figure_and_returns_table(self, capsys):
        rng = np.random.default_rng(1)
        names = [f"{measure}__{statistic}" for measure in ("Mito_Area", "Mito_AR", "FSC-A", "R1-A")
                 for statistic in ("mean", "skew")]
        table = plot_shap_feature_groups(
            rng.normal(size=(20, len(names))), names, rng.choice(["Old", "Young"], 20),
            explained_output="Class: Old", title_details="RandomForest | LOGO",
        )
        assert (table["explained_output"] == "Class: Old").all()
        figure = plt.gcf()
        # One axis per panel: family and statistic.
        assert len(figure.axes) == 2
        all_text = " ".join(text.get_text() for text in figure.texts)
        assert "Which kinds of measurement does the model rely on?" in figure.get_suptitle()
        assert "How to read this figure" in all_text
        assert "Sanity check: shares add up to 100 % in every row — OK" in capsys.readouterr().out

    def test_single_group_skips_figure(self, capsys):
        plt.close("all")
        table = plot_shap_feature_groups(np.ones((4, 2)), ["Mito_Area", "Mito_Perimeter"])
        assert plt.get_fignums() == []
        assert "Feature-group figure skipped" in capsys.readouterr().out
        assert set(table["group"]) == {"Size"}

    def test_unknown_names_are_reported(self, capsys):
        plot_shap_feature_groups(np.ones((4, 2)), ["Mito_Area", "mystery_feature"])
        assert "matched no known family" in capsys.readouterr().out
