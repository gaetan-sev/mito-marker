# Changelog

All notable changes to `mito-marker` are listed here, newest first.
Install a release with `pip install git+https://github.com/gaetan-sev/mito-marker.git@vX.Y.Z`
(see README, section 10). Lines starting with **Breaking** require updating your notebooks.

## [Unreleased]

### Changed
- **Breaking** (SHAP values change; no code change needed): SHAP with KernelExplainer
  (MLP, SVM, GaussianNB, KNeighbors), in LOGO and StandardCV, now estimates every
  feature. shap's default `l1_reg="num_features(10)"` kept only the 10 strongest
  features of each explained sample and set all others to 0, which hid most of the
  model's use of bag features (hundreds of columns) and biased the feature-group
  sums. The coalition sampling is now seeded (`[random_state, fold index]` in LOGO,
  `random_state` in StandardCV), so the same run gives the same SHAP values;
  numpy's global random state is restored afterwards. Tree and linear explainers
  are unchanged (ADR-027).

## [0.7.0] — 2026-12-02

Multiclass SHAP figures no longer draw the "Global" beeswarm, the mean over
classes of the signed SHAP values: for class probabilities it is 0 (ADR-026).
The all-classes bar chart stacks one segment per class, every class keeps its
own beeswarm with the direction of each feature (ρ), and ordered classes can
get a beeswarm of the expected class rank with `ml_config["shap_class_order"]`.
No breaking change; binary and regression figures are unchanged.

### Added
- `ml_config["shap_class_order"]` (default `None`): for ordered classes (age
  groups, stages), the class names from lowest to highest, e.g.
  `["Young", "Middle", "Old"]`. Adds a SHAP beeswarm of the expected class rank,
  sum over classes of rank × probability: right of 0 = pushes toward a higher
  class. Computed from the per-class SHAP values (no extra SHAP run), for models
  explained on probabilities (RandomForest, ExtraTrees, MLP, SVM, KNeighbors,
  GaussianNB); skipped with a console note for log-odds models (XGBoost,
  GradientBoosting, ElasticNet). StandardCV prints a check that baseline + sum of
  its SHAP values equals the predicted expected rank. A name that is not a class
  of the target stops `run_ml_analysis()` before training (ADR-026).
- Multiclass SHAP beeswarms: each feature label ends with its direction, the
  Spearman correlation between the feature's value and its SHAP value over the
  dots, e.g. `FSC-A__mean (ρ +0.81)`; `(ρ n/a)` for a constant feature or SHAP
  value. Binary and regression beeswarms are unchanged.

### Changed
- LOGO multiclass SHAP bar chart: the single-colour "Global" bar becomes one
  stacked bar per feature, one segment per class. The bar length and the
  feature ranking are unchanged (mean of the per-class importances).
- StandardCV multiclass SHAP bar chart: the classes are stacked in class order
  (or `shap_class_order`) instead of by importance, so a class keeps the same
  colour in every chart.
- `ml_config["shap_per_class_plots"]` now documents what it does: it adds one
  bar chart and one feature-group figure per class. The per-class beeswarms
  were and stay always drawn: they are the only signed view of a multiclass
  model.

### Fixed
- Multiclass SHAP: the "Global" beeswarm, the mean over classes of the signed
  SHAP values, is no longer drawn (LOGO and StandardCV). For class
  probabilities, the exact SHAP values of one feature add up to 0 over the
  classes, so this beeswarm showed 0 or approximation error; for log-odds, a
  signed mean over classes has no meaning (ADR-026). The console texts that
  described it are corrected.

## [0.6.0] — 2026-12-02

Group colors chosen once in the notebook with `set_group_colors()` stay the
same in every figure (radar, UMAP, PCA and the other group figures), also in
Google Colab. No breaking change: without `set_group_colors()`, figures keep
their colors.

### Added
- `set_group_colors()`: fix the color of chosen group values (conditions, age
  groups, ages, subjects, combined groups such as `"Control / Young"`) once in
  the notebook, for every package figure: radar, UMAP, PCA (2D and 3D),
  distributions, age curves, channel intensities, time curves, MHI, AMHI and
  MIL. Colors are stored in `.uns['group_colors']`, win over
  `PREFERRED_CONDITION_COLORS` and `.uns['color_palette']`, follow subsets and
  `.h5ad` files, and need no package edit (Google Colab). The console lists the
  `.obs` column where each value was found and warns about values found
  nowhere (e.g. `"3"` for an age stored as `3.0`). Before, a value without a
  fixed color, such as an `age_group` column made by hand in the notebook, got its
  color from the groups each figure showed, so a figure with one group fewer
  shifted the colors.

### Changed
- The group figures look colors up through one shared function in `colors.py`
  instead of seven copies of the same code. Without `set_group_colors()`,
  colors are unchanged.
- `get_color_for_value()` reads `.uns['group_colors']` before
  `.uns['color_palette']`.

### Fixed
- `assign_color_palette()` docstring: it suggested editing
  `.uns['color_palette']` by hand, which has no effect for a value that
  `PREFERRED_CONDITION_COLORS` declares (`"Young"`, `"Old"`, `"AL"`, `"IF"`,
  species). It now points to `set_group_colors()`.

## [0.5.0] — 2026-12-02

TEM grey levels analysed by default again (ADR-020, **Breaking**); SFC
filename words declared as `.obs` columns from the notebook (ADR-021); SFC
preprocessing in Python before ingestion — flowAI, P1, DR+ and FlowJo gates
replayed (ADR-022 to ADR-024); SHAP figures draw the top features with no
"Sum of N other features" row, plus a summary by family of measurement and
by bag statistic (ADR-025).

### Added
- SFC preprocessing before ingestion, one function per step, `.fcs` files in
  and `.fcs` files out that FlowJo can reopen (ADR-022, ADR-023, ADR-024;
  mito-marker-lab EXP-067):
  - `run_flowai()` / `compute_flowai_quality()`: flowAI quality control ported
    from the R code of the FlowJo plugin, with the plugin defaults; same label
    as the plugin for every event in 464 of 468 tubes (no R needed). Each event
    gets its own label, also when the Time channel goes back (the plugin + FlowJo
    shift labels there; `match_flowjo_plugin_order=True` reproduces it). Writes
    `<tube>_FlowAIGoodEvents.fcs` with a `FlowAI` channel, a summary table and
    one QC figure per tube.
  - `gate_p1()` / `compute_p1_mask()`: P1 as FSC-A > 1 and SSC-A > 1,
    unsaturated (99.9 % of the events of the hand-drawn P1).
  - `pair_stained_unstained()` and `gate_deep_red()`: DR+ = R2-A above the
    99.9th percentile of the paired unstained (NM) tube, with two alerts asking
    for a human look (NM bright tail, threshold sensitivity); several NM tubes
    can be pooled with `;`.
  - `read_flowjo_gates()` / `apply_flowjo_gates()`: apply the gates of a FlowJo
    workspace in Python (exact for rectangles, within 0.09 % for polygons on
    log axes, biexponential polygons approximated and flagged).
  - `read_fcs_events()` / `write_fcs_events()` (`sfc/fcs_io.py`): every channel
    and TEXT keyword kept when writing.
  - `output_mode="all_events_flagged"` writes every event with a `FlowAI`,
    `P1_Gate` or `DR_Gate` channel (2000 inside, 6000 outside); these channels
    and the filename words `FlowAIFlagged`, `P1Flagged`, `DRFlagged` are
    declared in `controlled_vocabulary.py`.
- `ingest_sfc_folder(..., filename_columns=…)` and
  `annotate_sfc_filename_columns()` (ADR-021): declare in the notebook an
  `.obs` column and the value each filename word gives, e.g.
  `filename_columns={"smurf_status": {"S": "Smurf", "NonS": "Non_Smurf"}}`.
  A file without a word of the column gets NaN; a filename giving two values
  to one column stops the ingestion before any `.fcs` file is read. The column
  can be new, or `diet` / `age_group` / `treatment` to add words to the
  built-in ones. The declaration is saved in `.uns["sfc_filename_columns"]`
  and reused in append mode. `annotate_sfc_filename_columns()` works on a
  `.h5ad` already ingested, without reading the `.fcs` files again.

- SHAP summary by group of features (ADR-025): `plot_shap_feature_groups()`,
  drawn automatically by `run_ml_analysis()` after the SHAP beeswarm
  (StandardCV and LOGO). Stacked bars show the share of the model's attribution
  carried by each family of measurement (TEM: Size, Shape, Intensity, Cristae
  Orientation; SFC: scatter and one family per laser; cluster fractions) and,
  for bag features, by bag statistic (mean, SD, median, skew); one bar for all
  the explained samples, one per true class, and a reference bar (share of the
  features). Explicit title and reading notes for non-specialists. The table is
  returned as `results["shap_group_shares"]`; `compute_shap_group_shares()` and
  `assign_feature_groups()` give the table and the groups without a figure;
  `feature_groups=` imposes custom groups.
- `ml_config["shap_max_display"]` (default 15): number of top features drawn in
  the SHAP bar charts, beeswarms and waterfall. Not asked by `configure_ml()`:
  set it in the config dict (`config["shap_max_display"] = 25`).
- `SFC_CHANNEL_FAMILY_BY_PREFIX`, `SFC_CHANNEL_FAMILY_ORDER`,
  `SFC_CHANNEL_FAMILY_COLORS` and `SFC_SCATTER_FAMILY` in
  `controlled_vocabulary.py`: the family of each SFC channel (scatter, UV,
  violet, blue, yellow-green, red laser) and its color.

### Changed
- SHAP bar charts, beeswarms and waterfall no longer end with a "Sum of N other
  features" / "N other features" row: they draw the top
  `ml_config["shap_max_display"]` features (15 real features by default, instead
  of 14 + the sum row), and their title says how many are drawn ("Top 15 of 268
  features"). The waterfall is now drawn by the package; the sum of the features
  not drawn is written under it. The feature-group figure covers every feature.
- The `UnrecognisedFilenameTokenWarning` of the SFC ingestion now shows two
  ways of declaring an unknown filename word: as a product (`condition_tokens`)
  or as the value of an `.obs` column (`filename_columns`). Words of the
  declared columns are no longer reported.
- `parse_condition_from_filename()` takes an optional
  `filename_column_tokens`: those words are skipped instead of reported as
  unrecognised.
- **Breaking** (changed default): the 10 TEM grey-level columns are analysed
  by default again (ADR-020, superseding the grey-level part of ADR-018).
  Only the 5 image-referenced features stay excluded: `Mito_CentroidX/Y`,
  `Mito_FeretX/Y` and `CristaeOrientation_Angle`.
  - `TEM_NON_ANALYTICAL_FEATURES` lists 5 features instead of 15, so 23 TEM
    features are analysed by default instead of 13.
  - `TEM_UNVALIDATED_FEATURES` still lists the 10 grey-level columns with
    their known limits, but no longer excludes them.
  - `TEM_FEATURE_SUBSETS["Intensity"]` lists 12 features again (the 10
    grey-level columns, `Skewness`, `Kurtosis`).
  - `refresh_tem_non_analytical_flags()` names in the console the analysed
    features that are not validated.
  - Migration: after `anndata.read_h5ad()`, call
    `refresh_tem_non_analytical_flags()` so a `.h5ad` saved by 0.3.0 or 0.4.0
    gets the new default. To keep the 0.4.0 behaviour (no grey levels), add
    `tem_morphology_anndata.var.loc[list(TEM_UNVALIDATED_FEATURES), "is_non_analytical"] = True`
    after that call.
- `create_bags(n_clusters=…)`, and therefore `ml_config["bag_n_clusters"]` in
  `run_ml_analysis()`, now emits a `UserWarning`. Its KMeans is fitted
  once on every subject, including the subjects the cross-validation later
  holds out. No label is used, but the test subjects shape the clusters that
  describe them, so a held-out score computed with the `cluster_k__fraction`
  columns is not a clean out-of-sample estimate. Results are unchanged: this
  only documents a known limitation (docstrings, configuration wizard, README).
  A fix (KMeans fitted on the training subjects of each fold) is planned.

### Fixed
- SHAP waterfall (StandardCV) was silently skipped for tree-based regression
  models (their explainer gives one expected value, read as the second one) and
  is now drawn. Multiclass models still get no waterfall, now with a console
  message instead of silence.

## [0.4.0] — 2026-10-28

SFC experimental conditions (products added to the tube, waiting times) read
from the filename, with products declared in the notebook (ADR-019); unknown
filename words now raise a warning instead of being ignored.

### Added
- SFC experimental conditions read from the filename (ADR-019): products added
  to the tube one after another, and the waiting time before acquisition.
  Name each tube with every product present, in order of addition, and the
  waiting time right after its product: `WORM_001_D08_AL_PGM_ADP_30min_DR`.
  - `ingest_sfc_folder(..., condition_tokens={"PGM": "...", "ADP": "..."})`:
    the products are declared in the notebook, so a new product needs no
    change to the package.
  - New `.obs` columns: `condition` (e.g. `PGM_ADP_30min`, `No_addition` when
    no product; categories in protocol order), `number_of_additions`,
    `minutes_after_last_addition`, and one `with_<product>` column per product.
    The declared products are saved in `.uns["sfc_condition_tokens"]`.
  - `annotate_sfc_conditions()` (exported from `mito_marker` and
    `mito_marker.sfc`) does the same on an AnnData already loaded, without
    reading the `.fcs` files again.
  - In append mode, the products saved in the existing `.h5ad` are kept and
    every event, old and new, is annotated again.
  - `controlled_vocabulary.py`: `SFC_FILENAME_TOKENS_WITHOUT_METADATA`,
    `SFC_PRODUCT_TOKEN_PATTERN`, `SFC_ADDITION_TIME_TOKEN_PATTERN`,
    `SFC_ADDITION_TIME_UNIT_TO_MINUTES`, `SFC_CONDITION_OBS_FIELDS`,
    `SFC_CONDITION_WITHOUT_ADDITION`, `SFC_PRODUCT_PRESENCE_OBS_COLUMN_PREFIX`,
    `SFC_CONDITION_TOKENS_UNS_KEY`, and bounds for the two numerical columns.

### Changed
- A word of an SFC filename that no rule recognises is no longer ignored
  silently: `UnrecognisedFilenameTokenWarning` (a `UserWarning`) lists it with
  an example file and shows how to declare a product. The words FlowJo adds
  (`export`, `expor`, `DR+`, `P1`, `bis`, `BIS`) stay silent. None of the 889
  filenames ingested so far triggers the warning.

### Fixed
- `goodevents` is recognised as a FlowAI tag. No effect on existing files,
  which also carry `FlowAIGoodEvents`.

## [0.3.0] — 2026-10-13

TEM cristae angle and grey-level columns excluded by default (ADR-018, **Breaking**);
random rows for LOGO KernelExplainer SHAP, and a console explanation of every SHAP figure.

### Added
- `refresh_tem_non_analytical_flags()` (exported from `mito_marker` and
  `mito_marker.tem`) re-stamps `.var['is_non_analytical']` on a TEM AnnData
  loaded from a `.h5ad` saved by an older version, so the current default
  exclusions apply. It prints the features newly excluded or included.
- `TEM_IMAGE_REFERENCED_FEATURES` and `TEM_UNVALIDATED_FEATURES` (with the
  reason for each feature) in `controlled_vocabulary.py`.

### Changed
- **Breaking** (changed default): the cristae angle and the 10 grey-level
  columns are excluded from analysis by default, like the centroid coordinates
  (ADR-018). That is `CristaeOrientation_Angle`, `Mito_MeanInt`,
  `Mito_MedianInt`, `Mito_TotalInt`, `Intensity_SD`, their four `_CORR`
  variants, and both `Intensity_SD_percent` columns.
  - `TEM_NON_ANALYTICAL_FEATURES` lists 15 features instead of 4, so 13 TEM
    features are analysed by default.
  - `TEM_FEATURE_SUBSETS` no longer lists them: Intensity keeps `Skewness` and
    `Kurtosis`, and Cristae Orientation keeps 3 features.
  - Migration: after `anndata.read_h5ad()`, call
    `refresh_tem_non_analytical_flags()`.
  - To analyse one of these features (for example, grey levels compared within
    one image), set `.var.loc[feature_name, "is_non_analytical"] = False`.
    Code that read them from `TEM_FEATURE_SUBSETS` must name them explicitly.
- SHAP figures are preceded by a console block stating what they show and how
  they are computed, for every model and both evaluation strategies: explainer
  and its algorithm, explained output and its unit, meaning and sign of a SHAP
  value, meaning of a class figure (output of that class, computed on samples
  of every true class), which samples are explained, and how folds are
  combined. Each figure adds how it is aggregated and how to read it.

### Fixed
- LOGO SHAP with KernelExplainer (MLP, SVM, GaussianNB, KNeighbors) explained
  the first 20 rows of each left-out fold, in AnnData order (often the
  acquisition order; in LAVO folds, the first subject only). It now explains
  20 rows drawn at random, seeded by `[random_state, fold index]`. SHAP
  figures of these models change; TreeExplainer and LinearExplainer, which
  explain every row, are unchanged.
- LOGO regression SHAP figures no longer show a class: the bar chart and the
  beeswarm were titled with the second target value (e.g. `Class: 1.0`) and
  the console described a binary classification.

## [0.2.1] — 2026-09-28

PCA loadings panel on every PCA plot and a single loading contribution formula (ADR-016).

### Added
- Every PCA plot shows a loadings panel in its right-hand column, below the color
  legend: for each PC (PC1–PC3 in 2D, the three displayed axes in 3D) its explained
  variance and its top 5 features with their % contribution to the axis
  (loading² × 100, ADR-016). Applies to `plot_pca_scatter()`, `plot_pca_biplot()`,
  `plot_pca_trajectory()`, `plot_pca_3d_scatter()`, `plot_pca_3d_biplot()` and
  `plot_pca_3d_trajectory()`. New parameters `show_loadings` (default `True`) and
  `loadings_top_n` (default 5), plus `loadings_n_components` (default 3) on the 2D plots.
- Every function that shows PCA loadings prints how they were computed (standard or
  weighted PCA, input layer, contribution formula). The `PCALoadings` feature selection
  prints its scoring formula.

### Changed
- **Changed values**: `plot_pca_loadings_bar()` and the AMHI console now report
  contributions as loading² × 100 instead of |loading| / Σ|loading| × 100, the standard
  of FactoMineR / factoextra (ADR-016). The ranking of features within a PC is unchanged;
  the percentages are not comparable with figures made before. The cross-component
  "Total" is now weighted by each PC's explained variance (sums to 100%).
- `plot_pca_trajectory()` places its legend in the right-hand column instead of inside
  the plot, to make room for the loadings panel.

### Fixed
- With more than 15 groups, the legend placed below `plot_pca_scatter()` and
  `plot_pca_biplot()` no longer covers the x-axis label.

## [0.2.0] — 2026-09-27

First release from this dedicated repository. The package code is the development
state of 2026-09-25; only its home changed.

### Changed
- The package now lives in its own repository. Research material (experiments,
  studies, bibliography, exploratory notebooks) moved to a separate private repository.
- Demonstration notebooks moved from `notebooks/` to `examples/`, with outputs stripped.
- Installation instructions pin a release tag instead of `main`.

### Added
- Continuous integration: `pytest` and `ruff` run on every push to `main` and on pull requests.
- This changelog.

### Fixed
No behaviour change: the full test suite passes with both anndata 0.12 and 0.13.
- Compatibility with anndata 0.13, which exposes `.X` as `layers[None]`. The AllMitoMean
  reference row (`compute_all_mito_mean()` and every AMHI function built on it) no
  longer fails, and the inspector, report and subset QC list named layers only.
- Lint: `ruff check src/` passes (import order, unused imports and variables,
  f-strings without placeholders, lambda assignments, type-only `torch` import).
- CI: `actions/checkout@v5` and `actions/setup-python@v6` (Node 20 deprecation).
