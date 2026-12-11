---
title: Architecture Decision Records
status: draft
owner: gaetan
created: 2026-04-28
updated: 2026-09-28
tags: [decisions, ADR, architecture, methodology]
related: [docs/PROJECT.md, docs/GLOSSARY.md]
priority: P1
---

# Architecture Decision Records (DECISIONS.md)

Append-only log of architectural and methodological decisions.
Never modify past ADRs — supersede them with a new entry that references the older one.
Before re-debating any choice, check this file first.

---

## ADR-001 — AnnData as primary data container

**Date**: <to be confirmed — backfill with actual adoption date>
**Status**: accepted

**Context**: The project needed a structured container for measurement matrices
combined with per-observation metadata, supporting thousands to millions of
observations (mitochondria). The container also needed native support for
multiple versions of the data matrix (raw vs normalised) and dimensionality
reduction results.

**Decision**: Use `AnnData` (from the `anndata` library) as the single primary
data container for all datasets. Measurements go in `.X`, metadata in `.obs`/`.var`,
normalised versions in `.layers`, embeddings in `.obsm`, configuration and ML
outputs in `.uns`.

**Alternatives considered**:
- pandas DataFrames: no native support for multi-resolution data + metadata in
  a single object; no `.obsm` / `.uns` equivalent.
- Custom dataclass: would reinvent the wheel; no ecosystem support (no `.h5ad`
  serialisation, no scanpy compatibility).

**Consequences**: All code assumes AnnData structure. Switching would require
rewriting every module. The `.h5ad` format handles large datasets efficiently
with HDF5 compression.

---

## ADR-002 — Controlled vocabulary for `.obs` validation

**Date**: <to be confirmed>
**Status**: accepted

**Context**: Early versions used hardcoded strings for condition names, staining
labels, and timepoints. Silent typos (e.g. `"deepred"` vs `"DeepRed"`) caused
silent errors in downstream comparisons and grouping.

**Decision**: Every `.obs` field must be declared in `controlled_vocabulary.py`
before use. Categorical fields use string-keyed dicts (keys = allowed values,
values = descriptions). Numerical fields use `NUMERICAL_OBS_BOUNDS` with unit,
min, and max. Validation is done via `assert value in ALLOWED_X_VALUES` before
assignment.

**Alternatives considered**:
- Runtime type checking with pydantic: heavier dependency, harder to read for
  a beginner audience.
- No validation: accepted early on, abandoned after first silent bugs.

**Consequences**: Adding a new `.obs` field requires a one-line declaration in
`controlled_vocabulary.py` first. This creates a single source of truth for the
data schema.

---

## ADR-003 — Two pipelines, one shared analysis stack

**Date**: <to be confirmed>
**Status**: accepted

**Context**: The project handles two acquisition modalities (SFC and TEM) with
very different raw formats but overlapping analytical goals (heterogeneity,
ML, visualisation). Maintaining two separate analysis stacks would double
maintenance burden.

**Decision**: Both pipelines produce AnnData objects in the same structural
shape (same `.obs` column semantics, same `.X` convention, same `.layers`
naming). All downstream analysis modules operate on AnnData and are modality-agnostic.

**Alternatives considered**:
- Separate analysis stacks per modality: more flexibility but 2× code to maintain.
- Single unified ingestion: rejected because the raw formats are too different
  (binary FCS vs tab-separated TXT, different metadata structures).

**Consequences**: Any new analysis module is immediately available for both TEM
and SFC data. Ingestion modules own the complexity of translating modality-specific
formats into the common AnnData shape.

---

## ADR-004 — Per-individual aggregation before group-level summary (MHI)

**Date**: <to be confirmed — approximately 2025>
**Status**: accepted

**Context**: An early version of the MHI computation pooled all mitochondria from
all individuals of a species/group before computing the heterogeneity index.
This conflates intra-individual variance (the target signal, reflecting individual
health state) with inter-individual variance (noise from biological diversity
across subjects).

**Decision**: MHI is computed per individual first (each subject's mitochondria
independently), then group-level summaries are computed as median ± SD of the
per-individual values. The `individual_by` parameter in `compute_mhi_d()` /
`compute_all_mhi()` controls the two-level aggregation.

**Alternatives considered**:
- Pooling across individuals: simpler code, but statistically incorrect.
- Per-image aggregation (for TEM): rejected because images from the same subject
  should be treated as replicates, not independent units.

**Consequences**: Effective n for statistical tests = number of subjects, not
number of mitochondria. Group differences are more conservative but more valid.

---

## ADR-005 — Drop MHI-E (entropy) from the core MHI framework

**Date**: <to be confirmed>
**Status**: accepted (possible future revision)

**Context**: MHI-E aimed to quantify distributional entropy of mitochondrial
morphology. Two estimators were tried:
- KNN estimator: unstable below n=100 mitochondria (high variance, frequent
  numerical errors).
- Binning estimator: consistent but compresses signal too strongly — fails to
  distinguish genuinely heterogeneous from homogeneous populations.
Neither variant produced a usable signal across the tested sample sizes.

**Decision**: MHI = MHI-D + MHI-S only. MHI-E is removed from the default
pipeline (`compute_all_mhi()` does not compute it). The code is retained but not
exported.

**Alternatives considered**:
- Keep MHI-E as optional: creates confusion about which metrics to use in reports.
- Replace with mutual information estimator: not attempted yet.

**Consequences**: MHI reports and publications use only D and S components.
Reintroduction requires a new ADR referencing this one.

---

## ADR-006 — Stabilisation threshold: CV < 5% at realistic n

**Date**: <to be confirmed>
**Status**: accepted

**Context**: MHI-D and MHI-S have been shown to stabilise (i.e. converge to a
stable value) as the number of mitochondria per individual increases. Below a
minimum n, estimates are dominated by sampling noise. A principled threshold
was needed to define "enough mitochondria."

**Decision**: A metric is considered stable when its coefficient of variation
(CV = SD / mean across bootstrap resamples) drops below 5%. Empirically, this
corresponds to:
- ~n=40–60 mitochondria for simpler distributions (e.g. mouse)
- ~n=60–80 for higher-complexity distributions (e.g. KFish)

**Alternatives considered**:
- Fixed threshold (e.g. n=50): arbitrary.
- Bootstrap confidence interval width: equivalent but harder to communicate.

**Consequences**: Acquisition protocols must target at least 60–80 events per
subject. Subjects below threshold are flagged, not silently included.

---

## ADR-007 — MIL with attention model for subject-level prediction

**Date**: <to be confirmed>
**Status**: accepted

**Context**: The relevant prediction unit is the subject (e.g. biological age),
but the input is thousands of per-mitochondrion feature vectors. Naive averaging
(mean-aggregated bag features) loses the heterogeneity information that is the
core signal of this project.

**Decision**: Implement Multiple Instance Learning with an attention pooling layer
(ABMIL architecture). Each mitochondrion receives an attention weight; the
subject-level representation is the weighted sum. Implemented in `ml_mil.py`
alongside the standard ElasticNet + bags pipeline. Supports both classification
and regression tasks.

**Alternatives considered**:
- Mean-aggregated features only: loses heterogeneity signal.
- Per-mitochondrion prediction + vote: ignores subject-level label structure.
- Transformer-based pooling: more expressive but requires much larger n.

**Consequences**: MIL adds a PyTorch dependency (`torch`). Training requires
GPU for reasonable speed (GPU-accelerated attention). ABMIL attention weights
are interpretable (per-mitochondrion contribution to prediction).

---

## ADR-008 — Effective n = number of subjects, not number of bags

**Date**: <to be confirmed>
**Status**: accepted

**Context**: Bagging creates many pseudo-observations (bags) from a small number
of subjects (e.g. 139 subjects × 10 bags = 1390 "observations"). Reporting
cross-validation performance at the bag level inflates apparent statistical power
and is methodologically incorrect.

**Decision**: Cross-validation always uses LOGO (Leave-One-Group-Out) at the
subject level. Bag count is never reported as the effective sample size. Model
performance metrics are reported per subject (OOF predictions averaged over
bags of the same subject).

**Alternatives considered**:
- Standard k-fold on bags: computationally convenient but introduces data leakage
  (bags from the same subject can appear in both train and test).

**Consequences**: Model evaluation is more conservative (fewer folds = higher
variance of estimates). This is the correct approach given the subject-level
label structure.

---

## ADR-009 — Clinical data enrichment via separate CSV join

**Date**: <to be confirmed>
**Status**: accepted

**Context**: Clinical metadata (age, BMI, activity scores, lab values, etc.)
is available for MNMS subjects in a separate CSV. An earlier approach considered
embedding this information in `.fcs` filenames or in a companion sidecar file
per acquisition.

**Decision**: Clinical data is joined to AnnData post-ingestion via
`enrich_with_clinical_data(anndata, csv_path)`. The CSV is joined on `subject_ID`.
Column names are sanitised to ASCII snake_case. Missing values are encoded as
`np.nan`.

**Alternatives considered**:
- Encode clinical data in filenames: filenames freeze a snapshot; clinical data
  evolves independently (updated lab results, corrected values).
- Embed in FCS keywords: non-standard, instrument-dependent, hard to update.

**Consequences**: Clinical CSV must be maintained separately (lives on Google
Drive, git-ignored). The join is explicit and auditable. New clinical variables
can be added without modifying any acquisition files.

---

## ADR-010 — AMHI_D as the single composite heterogeneity scalar; no new composite index

**Date**: 2026-05-02
**Status**: accepted

**Context**: The AMHI framework produces three metrics per subject/group, each
capturing a distinct biological dimension:

- `AMHI_offset` — positional shift: distance of the group centroid from the
  pan-species mean (AllMitoMean). Captures inter-group divergence, independent
  of internal spread.
- `MHI_D_absolute` — within-group dispersion: median distance of individual
  mitochondria to their own group centroid, computed in the frozen reference
  space. Captures intra-subject heterogeneity, independent of where the group
  sits relative to AllMitoMean.
- `AMHI_D` — total deviation: median distance of individual mitochondria to the
  AllMitoMean origin. Combines both effects above.

The question was raised: should these three metrics be collapsed into a single
composite scalar index for simplicity and standardizability?

**Decision**: No new composite index is created. `AMHI_D_median` already serves
as the natural single-scalar composite. It integrates both AMHI_offset and
MHI_D_absolute in one geometrically principled Euclidean norm:

    AMHI_D² ≈ AMHI_offset² + MHI_D_absolute²

This is a Pythagorean decomposition analogous to total/explained/residual
variance in ANOVA. The relationship is approximate (not exact) because
aggregation uses the median of distances rather than the mean of squared
distances; the exact identity `E[‖x_i‖²] = ‖centroid‖² + E[‖x_i − centroid‖²]`
holds for means of squares, not medians.

Cross-experiment standardizability is guaranteed by the frozen reference space:
the StandardScaler and PCA fitted on AllMitoMean are stored in
`.uns['amhi_reference']` and applied via `transform()` only (never refitted)
for any new subject or dataset.

See `docs/notes/amhi-metrics-design.md` for full conceptual note.

**Alternatives considered**:
- Weighted sum of z-scored metrics (equal weights): rejected — arbitrary equal
  weighting is mathematically unprincipled for orthogonal dimensions (FDA 2017
  guidance on composite endpoints; Krzanowski 1988).
- PCA-derived composite (PC1 of the 4-metric matrix): valid in principle but
  data-dependent weights would need to be frozen separately from the AMHI
  reference; adds complexity without benefit given AMHI_D already exists.
- Rename MHI_D_absolute to MHI_D_frozen or MHI_D_ref: deferred — would be more
  precise (the "absolute" qualifier refers to the frozen space, not the distance
  reference point), but breaks existing API and notebooks. Current docstrings now
  explain the distinction explicitly.

**Consequences**: `AMHI_D_median` is the recommended primary summary metric when
a single number is needed. The three-metric decomposition (offset + internal
spread + total) must always be reported alongside it — the scalar alone
conceals which component drives the heterogeneity.

---

## ADR-011 — Handling unbalanced species/subject/event counts (multi-species Aging paper)

**Date**: 2026-07-23
**Status**: accepted

**Context**

The multi-species Aging paper compares mitochondrial morphology (TEM) across
6 species (Droso, Human, KFish, Mouse, Worm, ZFish). Two levels of imbalance
exist at once and neither is a data-quality problem — both simply reflect how
each species was sampled:

1. **Between species**: subject count ranges 6–12, total mitochondria events
   per species range from ~3,000 (Worm) to ~15,900 (Mouse).
2. **Between subjects within a species**: e.g. within Worm, individual
   subjects range from 99 events (Worm_04) to 423 events (Worm_02) — a >4×
   spread.

In plain terms: if you dump every mitochondrion from every subject of every
species into one pile and compute a statistic on the pile, the subjects (and
species) that happened to yield the most mitochondria will dominate that
statistic — not because they are more biologically important, but purely
because they contributed more rows of data. This is the same problem the
project already solved for MHI in [[ADR-004]] ("per-individual aggregation
before group-level summary") — this ADR extends that same principle to PCA
and to the radar plot, and adds guidance for UMAP.

Three different analyses were being debated (email thread "Pour le papier
Aging", 2026-07-15/23, Séverac/Foulon/Monsarrat/Pradère), and each one reacts
differently to this imbalance, so no single fix ("balance the dataset") works
for all three:

- **UMAP**: an early attempt duplicated events per subject ("remise au pot")
  to force every subject up to the same count (e.g. 99 → 1000). This broke
  the UMAP embedding (console warnings, points collapsing into an
  undifferentiated blob — see attached figure "UMPA - Worm — Young vs Old").
  Running UMAP on the raw, unbalanced data worked normally.
- **PCA**: computed across all species at once, so a species with more total
  events pulls the shared axes of variation toward itself, and the
  loadings — the very thing being used to compare species — become biased
  toward whichever species was sampled the most.
- **Radar plot**: currently draws the mean of every raw mitochondrion in a
  group. A subject with 1,612 events (Human_016) drowns out a subject with
  268 events (Human_027) in that mean, even though both subjects should count
  equally as one biological replicate.

**Decision**

Three different, purpose-matched rules — one per analysis. None of them
invent a new statistical idea; each is the standard fix used in the
single-cell / ecology literature for exactly this situation.

1. **UMAP → use the raw, unbalanced data. Do not resample.**

   *Why oversampling broke it*: UMAP works by asking, for every point, "who
   are my nearest neighbors?" and building a map that keeps neighbors close
   together. If a mitochondrion is copy-pasted 10 times to pad a
   under-sampled subject up to a target count, those 10 copies sit at
   *exactly* zero distance from each other. UMAP has no real neighborhood to
   learn from a stack of identical copies, which is exactly the "no
   neighbors found" warning and the collapsed cloud that were observed.
   Duplicating data does not add information — it just tells the algorithm a
   lie about how many mitochondria actually look a certain way.

   *Why raw data is fine*: UMAP is being used here to answer a qualitative
   question — "do Old and Young occupy different regions of the map, or do
   they overlap?" — not a quantitative one about cluster size or density.
   Reading cluster *size* or *density* as if it were a biological
   measurement is a well-documented trap in single-cell biology, discussed
   in Chari & Pachter 2023 ("The specious art of single-cell genomics",
   PLOS Comp. Biol.) — already flagged in the email thread. The fix is not a
   resampling trick, it's a sentence in the Methods/Figure legend: *"UMAP is
   computed on all available events per species/subject without
   resampling; group sizes are unequal (see Table X); only relative
   position, not cluster density or size, should be interpreted."*

   Non-goal: SMOTE / ADASYN / Tomek links (suggested in the same thread) are
   explicitly rejected for this pipeline, for any of the three analyses.
   Those tools were built to balance classes for a supervised classifier —
   here they would invent mitochondria that were never observed under a
   microscope, which is worse than the duplication problem above, not a fix
   for it. If a supervised classifier is trained later in this project and
   its training-set class balance becomes a real problem, that is a separate
   decision to make at that time, on its own merits.

2. **PCA → weighted covariance, not a fixed subsampling threshold.**

   Undersampling every subject down to a fixed number of events (the
   500-vs-100-vs-1000 question raised in the thread) is workable but has two
   downsides: the choice of threshold is arbitrary and hard to defend to a
   reviewer, and for species with 10,000+ events per subject it throws away
   almost all of the collected data.

   Instead, PCA is computed with a **weight per mitochondrion** so that:
   - every species contributes equally to the shared axes, regardless of how
     many total events it has, and
   - within a species, every subject contributes equally, regardless of how
     many events that particular subject has.

   Concretely, each mitochondrion's weight is:

       weight = 1 / (number of subjects in its species × number of events
                      recorded for its own subject)

   A worked example makes this concrete: Worm has 12 subjects; Worm_04 has
   99 events and Worm_02 has 423. Each of Worm_04's 99 mitochondria gets
   weight 1/(12 × 99); each of Worm_02's 423 mitochondria gets the smaller
   weight 1/(12 × 423). The two subjects end up contributing the *same total
   weight* to the Worm group, and Worm as a whole contributes the same total
   weight as any other species, no matter how many mitochondria were imaged.
   This is the "weighted covariance" approach to PCA (Delchambre 2015) — a
   standard, published technique, not an experimental one. It changes how
   the PCA axes are *fit*; every individual mitochondrion is still plotted
   as its own point afterwards, exactly as before.

   Threshold-sweeping subsampling (already planned: re-running PCA at n=100,
   500, 1000 events/subject) is kept, but repositioned as a **robustness
   check** ("do the loadings still tell the same story at different sample
   sizes?"), not as the primary method.

3. **Radar plot (and any other "one mean line per group" figure) → nested
   mean, mirroring [[ADR-004]].**

   Compute the mean profile for each *subject* first, then average those
   per-subject means together to get the group's line — instead of
   averaging every raw mitochondrion together directly. Every subject then
   counts as exactly one vote in the group average, whether it contributed
   99 mitochondria or 1,612. This is precisely the "per-individual
   aggregation before group-level summary" rule [[ADR-004]] already
   established for MHI, applied here to the radar plot for consistency
   across the paper. It also matches the "pseudobulk" convention recommended
   for single-cell RNA-seq (Squair et al. 2021, *Nature Communications*,
   "Confronting false discoveries in single-cell differential expression"):
   average within each biological replicate first, and only then compare
   replicate-level averages — pooling raw cells/events directly makes a
   study look like it has far more statistical power than it really does,
   because the true sample size is the number of subjects, not the number
   of mitochondria.

   Inverse-variance ("reliability") weighting of subjects — giving a subject
   with a more stable internal signal more say in the group mean, the way a
   meta-analysis weights studies — was considered and is **not** adopted as
   the default. With as few as 6–12 subjects per species and some subjects
   at only ~100 events, the reliability estimate for a given subject would
   itself be noisy, so this would trade one arbitrary choice (which events
   get more weight) for another (how reliability is defined) without a clear
   benefit. It remains available as an optional supplementary sensitivity
   check, not the headline method.

**Alternatives considered**

- Oversampling every subject to a common target count (SMOTE / ADASYN /
  duplication with replacement) for all three analyses: rejected — fabricates
  observations that were never measured, and actively breaks UMAP's
  neighbor-graph assumptions (see Decision §1).
- Fixed-threshold undersampling (drop down to a single n for every subject,
  e.g. 100 or 500) as the *primary* method for PCA: rejected as the primary
  method — arbitrary threshold choice, discards most of the data for
  data-rich species — but kept as a secondary robustness check.
- Simple mean/median of raw pooled events (current radar behavior): rejected
  as the default — lets whichever subject was sampled most heavily dominate
  the group profile, contradicting [[ADR-004]].
- Reliability/inverse-variance weighting of subjects in the radar mean:
  considered, not adopted as default — see Decision §3. Available as an
  optional sensitivity analysis.

**Consequences**

- `compute_pca()` gains an opt-in `weight_by` argument (list of `.obs`
  columns from coarsest to finest, e.g. `["species", "subject_ID"]`) that
  switches to the weighted-covariance PCA described above. Default behavior
  (`weight_by=None`) is unchanged — existing notebooks and reports are not
  affected unless a researcher explicitly opts in.
- `plot_radar()` gains an opt-in `individual_by` argument (name of the
  `.obs` column identifying each subject) that switches the group profile
  line, and the optional global mean/median reference lines, to the nested
  (per-subject-then-per-group) average described above. Default behavior
  (`individual_by=None`) is unchanged.
- The Aging paper's Methods section must state, for each figure, which mode
  was used (raw UMAP; weighted or subsampled PCA; pooled or nested-mean
  radar) and why — this ADR is the reference to cite.
- This is a general convention, not specific to the Aging paper: any future
  multi-species or multi-cohort comparison in this project with unequal
  subject/event counts should default to `weight_by` / `individual_by`
  rather than re-debating the imbalance question from scratch.

---

## ADR-012 — Rename `individual_by` to `nest_aggregate_by`

**Date**: 2026-07-26
**Status**: accepted

**Context**: [[ADR-004]] and [[ADR-011]] introduced the `individual_by` parameter
(`compute_mhi_d()` / `compute_all_mhi()` and friends in `mhi.py`, `plot_radar()`
in `radar_plot.py`, and the per-individual centroid mode of `plot_pca_scatter()`
in `pca_plot.py`) to name the `.obs` column used to nest an aggregate one level
deeper — compute per individual first, then aggregate across individuals —
instead of pooling raw events/mitochondria directly. The name `individual_by`
only states *which column* is used, following the `group_by`-style naming
idiom, but does not convey *why* the argument exists: that setting it switches
the aggregation strategy. This made the argument's purpose unclear from the
function signature alone, without reading the docstring.

**Decision**: Rename `individual_by` to `nest_aggregate_by` everywhere it
appears in the codebase (`mhi.py`, `pca_plot.py`, `radar_plot.py`, their
tests, README.md, and example notebooks). The renamed argument keeps the
exact same semantics, position, and default (`None`) described in
[[ADR-004]] and [[ADR-011]] — only the name changes, so that "nest the
aggregate by this column" is legible from the call site itself.

**Alternatives considered**:
- `subject_id_by` / `individual_id_by`: clearer that the column is an ID
  column, but still silent on the nesting mechanism, which was the actual
  source of confusion.
- Keeping `individual_by` and only clarifying it in docstrings: rejected —
  the ambiguity is at the call-site signature, which docstrings don't fix
  for a reader who doesn't open them.

**Consequences**: Any code written against the old name (`individual_by=...`)
raises `TypeError: unexpected keyword argument` after this change and must be
updated to `nest_aggregate_by=...` — there is no backward-compatible alias.
Historical text in [[ADR-004]] and [[ADR-011]] still refers to `individual_by`
by design (append-only log); read those entries as describing the parameter
under its pre-2026-07-26 name. While touching `mhi.py`'s
`_aggregate_individual_to_group()` for this rename, an unrelated pre-existing
`F821` undefined-name bug in a dead `... if False else ...` branch (line ~497)
was also fixed, since it referenced this exact identifier.

---

## ADR-013 — Hierarchical (multi-level) `nest_aggregate_by` in `plot_radar()`

**Date**: 2026-07-26
**Status**: accepted

**Context**: [[ADR-011]] fixed one imbalance in `plot_radar()`'s aggregate
profile line — a heavily-sampled *subject* outweighing a lightly-sampled one
— via single-level `nest_aggregate_by` (renamed in [[ADR-012]]). A residual,
one-level-coarser version of the same problem surfaces whenever `group_by`
cuts across a variable that `nest_aggregate_by` does not: e.g.
`group_by="condition"` pools subjects from every species together, and
`nest_aggregate_by="unique_subject_ID"` alone gives every *subject* one vote,
but a species with more sampled subjects (e.g. Worm, 6 individuals in the
"Old" group) still gets proportionally more say in the group profile than a
species with fewer (e.g. Droso or Mouse, 3 individuals) — the exact
imbalance ADR-011 already describes as the general rule, just one hierarchy
level up. This was found from a real console-log comparison on the SFC
multi-species Aging dataset: the "specie" grouping was visually unaffected
by nesting (individuals per species are sampled at comparable depth), while
the "condition" grouping changed substantially (species are sampled at very
unequal depth) — and even after nesting by subject, species with more
subjects remained overrepresented.

**Decision**: `plot_radar()`'s `nest_aggregate_by` argument accepts either a
single `.obs` column name (unchanged, single-level behavior) or a list of
column names ordered COARSEST to FINEST — e.g.
`nest_aggregate_by=["specie", "unique_subject_ID"]` — using the exact same
ordering convention already established for `compute_pca(weight_by=...)`
([[ADR-011]]). `_nested_group_aggregate()` (`radar_plot.py`) now averages at
the finest level first, then re-averages at each coarser level in turn, so
every group at every hierarchy level counts equally, regardless of how many
rows/children it has. `mhi.py` and `pca_plot.py`'s `nest_aggregate_by` are
NOT extended by this decision — they keep single-column semantics; only
`plot_radar()` had a concrete need for this today.

**Alternatives considered**:
- A weight-vector approach mirroring `_compute_nested_equal_weights()` in
  `pca_plot.py`: rejected for `plot_radar()` specifically because
  `group_aggregate` can be `"median"`, and medians don't compose through a
  per-row weight vector the way a weighted mean/covariance does — the
  step-by-step nested-means recursion generalizes to both `"mean"` and
  `"median"` without a separate code path per aggregate.
- Requiring the caller to pre-aggregate to one row per subject before
  calling `plot_radar()`: rejected — it would silently drop the raw-event
  scatter cloud, which `nest_aggregate_by` is documented to leave untouched.

**Consequences**: `nest_aggregate_by` is now `Optional[Union[str, List[str]]]`
in `plot_radar()`; existing single-string call sites are unaffected
(identical output, verified by the existing single-level test suite).
`_nested_group_aggregate()`'s second argument changed from a 1-D array to a
1-D-or-2-D array — an internal, non-breaking change since it is a private
(`_`-prefixed) helper.

---

## ADR-014 — One 4-way TEM feature categorization (`TEM_FEATURE_SUBSETS`) for every figure

**Date**: 2026-08-31
**Status**: accepted

**Context**: TEM morphological features were grouped three different ways, in
three separate constants in `controlled_vocabulary.py`, each maintained by
hand:

- `TEM_FEATURE_SUBSETS` — 3 categories (`Morphology`, `Intensity`, `Cristae`),
  used by `run_feature_subset_challenge()` to ask which feature group carries
  the most predictive signal.
- `TEM_RADAR_FEATURE_CATEGORIES` + `TEM_RADAR_CATEGORY_COLORS` — 2 categories
  (`Morphology`, `Ultrastructure`), used by `plot_radar()` for spoke-block
  grouping and spoke-label colour.
- `TEM_FEATURE_CATEGORIES` + `_ORDER` + `_COLORS` — 4 categories (`Size`,
  `Shape`, `Intensity`, `Cristae`), used by `plot_phylo_tanglegram()` for the
  heatmap column strip. This split separates `Morphology` into `Size`
  (scale-dependent, pixels/pixels²) and `Shape` (dimensionless outline ratios)
  because in a cross-species comparison absolute size and outline shape are
  expected to behave very differently.

The three groupings had drifted apart, could contradict each other, and a new
feature had to be added to all three. The 2-way radar split in particular was
coarser than the biology supports.

**Decision**: A single 4-way categorization is the source of truth for every
figure that groups TEM features:

- `Size` — Mito_Area, Mito_Perimeter, AreaPerimeter_Ratio, Mito_Feret_Diameter
- `Shape` — Mito_Circularity, Mito_Roundness, Mito_Solidity, Mito_AR
- `Intensity` — the 12 intensity/distribution features (unchanged)
- `Cristae Orientation` — the 4 CristaeOrientation_* features (renamed from
  `Cristae` for precision — the features measure orientation, not cristae
  count or density)

`TEM_FEATURE_SUBSETS` holds this mapping (category → feature list).
`TEM_FEATURE_CATEGORY_ORDER` (= `list(TEM_FEATURE_SUBSETS)`) and
`TEM_FEATURE_CATEGORIES` (the inverse feature → category map) are DERIVED from
it in `controlled_vocabulary.py`, so they cannot fall out of sync.
`TEM_FEATURE_CATEGORY_COLORS` carries one hex colour per category (+ an
`Other` fallback) and is the single place to recolour these blocks in any
figure. `TEM_RADAR_FEATURE_CATEGORIES` and `TEM_RADAR_CATEGORY_COLORS` are
deleted; `plot_radar()` now reads the shared constants and draws 4 coloured
spoke-blocks / a 4-entry category legend / up to 4 boundary lines instead of
2. `TEM_RADAR_FEATURE_ABBREVIATIONS` (spoke-label shortening only, orthogonal
to categorization) is kept.

**Alternatives considered**:
- Keep the 2-way radar split ("two categories are easier to read at a glance
  in a legend"): rejected — the reader loses the Size/Shape and
  Intensity/Cristae distinctions that the other figures make, and a
  publication using both figures would show inconsistent groupings.
- Keep `TEM_FEATURE_CATEGORIES` as a second hand-maintained dict: rejected —
  duplicated mappings are exactly what drifted before; deriving it removes the
  failure mode.
- Keep the name `Cristae`: rejected — `Cristae Orientation` states what the
  four features actually measure.

**Consequences**: `run_feature_subset_challenge(tem_anndata,
TEM_FEATURE_SUBSETS)` now compares 4 subsets, not 3 — any saved result table
or figure from the old 3-way call must be regenerated. Code importing
`TEM_RADAR_FEATURE_CATEGORIES` / `TEM_RADAR_CATEGORY_COLORS` breaks (there is
no alias) and must switch to `TEM_FEATURE_CATEGORIES` /
`TEM_FEATURE_CATEGORY_COLORS`. The Size/Shape split itself is not new — it was
already the tanglegram's grouping (unversioned); this ADR promotes it to the
package-wide convention and records it.

---

## ADR-015 — Reusable cluster models in one frozen reference space (fit once, predict without refit)

**Date**: 2026-09-23
**Status**: accepted

**Context**: The team needs to learn mitochondrial "types" on one population
(e.g. the 25% smallest mitochondria of Young animals), keep that model under a
name, and later re-apply it to another population (Old animals, IF vs AL, a new
experiment) to compare how the types are distributed. Until now nothing in the
package allowed it: `transform_and_normalize()` / `run_preprocessing()` refit a
`StandardScaler` on every dataset and discarded it, `compute_pca()` did not keep
its centring mean, `compute_umap()` discarded its reducer, and the existing
clustering functions (`run_hdbscan`, `cluster_shap_values`) returned labels only.
Z-scoring the Old dataset with its own means would erase precisely the Young/Old
difference the comparison is looking for.

**Decision**:
1. **One frozen reference space, built by the existing functions.** The
   normalization, the PCA and (optionally) the UMAP are fitted ONCE on an
   explicit reference dataset — by default the full dataset (Young + Old) BEFORE
   any subset — and are only ever re-applied with `transform()` afterwards. The
   functions now keep what they fit: `.uns['layer_parameters'][layer]`
   (means / SDs / bounds, h5ad-safe arrays), `.uns['pca_mean']` +
   `.uns['pca_fingerprint']`, and `compute_umap(keep_reducer=True,
   embed_all_events=True)`. Each fitted transformation carries a 12-character
   SHA-256 fingerprint, so the QC can prove two datasets share the same scaler.
2. **Subsets inherit the space.** `subset_by_obs_values()` /
   `subset_by_feature_values()` return copies that keep `.layers`, `.obsm` and
   `.uns`, and record every step (thresholds applied, counts per subject) in
   `.uns['analysis_config']['subset_history']`. The scaler is therefore fitted
   on the reference, NOT on the training subset: z-scoring the 25% smallest
   mitochondria on themselves would stretch the compressed `Mito_Area` range
   back to unit variance and make values incomparable with the full dataset.
3. **`fit_cluster_model()` computes no space.** It reads the scaled layer,
   `X_pca` or the UMAP coordinates, fits KMeans (k = 2…`max_clusters`, chosen
   by silhouette) or a Gaussian mixture (chosen by BIC), names clusters
   `Cluster_1…k` by decreasing training size, and copies the frozen chain into a
   `MitoClusterModel`, saved as a self-contained `.joblib` file.
4. **`predict_cluster_model()` never refits.** It reuses the stored coordinates
   when the dataset's fingerprints match the model (a subset of the reference),
   otherwise it projects from raw `.X` (`project_to_reference_space()`).
5. **Statistics on subjects.** `compare_cluster_proportions()` tests per-subject
   cluster proportions (Mann-Whitney / Kruskal-Wallis, BH across clusters),
   n = subjects (ADR-004, ADR-008).

**Alternatives considered**:
- Refit the scaler on each dataset (current behaviour of the normalization):
  rejected — it removes between-group location differences by construction.
- Fit the scaler on the training subset only: rejected as default (see Decision
  §2); still possible by building the space on the subset, and the fit QC then
  warns that the space was probably computed after subsetting.
- Let `fit_cluster_model()` compute its own PCA/UMAP: rejected — duplicates
  `compute_pca()` / `compute_umap()` and hides which space was used; the user
  asked to reuse the existing functions.
- HDBSCAN / agglomerative clustering: not in v1 — no native `predict()`;
  assignment of new points would be an approximation (nearest core point).
- Leiden / graph clustering (single-cell standard): rejected for this use —
  no out-of-sample assignment, extra dependencies.
- Weighted GMM: scikit-learn's `GaussianMixture` has no sample weights, and
  resampling subjects to equal size is rejected by ADR-011; `weight_by` is
  therefore KMeans-only and raises an explicit error with GMM.

**Consequences**:
- New modules `feature_subset.py`, `cluster_model.py`, `cluster_plots.py`.
- `transform_and_normalize()`, `run_preprocessing()`, `compute_pca()` and
  `compute_umap()` write extra `.uns` keys; default behaviour and outputs are
  unchanged. Layers / PCAs computed with an older version have no frozen
  parameters and cannot serve as a reference space: they must be recomputed
  (explicit error message).
- A model is only reusable on data projected into its reference space; the
  `.joblib` file contains that space. Loading a `.joblib` executes code — only
  load files produced by the team.
- Clustering in UMAP space is supported but warned against (distorted
  distances, Chari & Pachter 2023, cf. ADR-011); `pca` is the recommended space.
- The per-subject fraction option (`within_group`) makes
  `pct_of_total_population` redundant (= `pct_of_subset × fraction`); it is
  informative only for absolute-threshold subsets.

---

## ADR-016 — PCA loading contribution = squared loading (FactoMineR / factoextra convention)

**Date**: 2026-09-28
**Status**: accepted

**Context**: The package reported "% contribution of a feature to a PC" with
two different formulas. `plot_pca_loadings_bar()` and the AMHI console used
|loading| / Σ|loadings| × 100; `plot_pca_biplot()` and `plot_pca_trajectory()`
printed loading² × 100. For the same feature and the same PC the two numbers
differ widely (synthetic 11-feature example: 56.7% vs 31.9% for the top
feature of a PC; the top 5 features sum to 96% vs 80%). The ranking of
features within one PC is identical (both are increasing functions of
|loading|), but the values, and any ranking of totals across several PCs,
are not. The new loadings panel on every PCA plot needed one formula.

**Decision**:
1. **Contribution of feature j to PC k = loading_jk² × 100**, where the
   loadings are the unit-norm eigenvectors stored in `.uns['pca_loadings']`.
   On each PC the contributions of all features sum to 100%. This is the
   definition of FactoMineR (`PCA()$var$contrib`) and factoextra
   (`fviz_contrib()`), the most used PCA toolkits in the life sciences, and of
   Abdi & Williams (2010, *WIREs Comput Stat* 2:433): since the squared
   coefficients of a unit eigenvector sum to 1, each squared coefficient is
   the share of the axis carried by that variable. On standardized data it is
   also the share of the PC's variance attributable to the variable.
2. **Total contribution over several PCs is weighted by their variance**:
   Σ_k(contribution_jk × variance_k) / Σ_k variance_k — factoextra's
   `fviz_contrib(axes = 1:n)`. A PC that explains little variance weighs
   little, and totals still sum to 100%.
3. **Every function that shows loadings states the method in the console**:
   standard or weighted PCA (ADR-011), input layer, and this formula.
4. Implemented once in `pca_plot._compute_loading_contributions()` and
   `_compute_total_contributions()`; used by the loadings panel of all PCA
   plots, `plot_pca_loadings_bar()` and the AMHI console.

**Alternatives considered**:
- |loading| / Σ|loadings| × 100 (previous `plot_pca_loadings_bar()`): no
  variance or geometric interpretation; it compresses differences (a dominant
  feature looks smaller, negligible features look larger). Not used by any
  reference library.
- Raw signed loadings only (scanpy `pl.pca_loadings`, Bioconductor PCAtools
  `plotloadings`): keeps the sign but is not a percentage, which is what the
  panels are meant to show. The sign is kept in the panel as "+"/"-".
- Unweighted sum of contributions across PCs (previous cross-component
  "Total"): lets a low-variance PC count as much as PC1; totals range 0–n×100%.

**Consequences**:
- `plot_pca_loadings_bar()` and the AMHI console print different percentages
  than before; the ranking of features within a PC does not change, the
  cross-component total and its ordering may. Figures produced before this
  ADR are not comparable number-for-number.
- The `PCALoadings` feature-selection score (`_score_pca_loadings`,
  Σ_k variance_ratio_k × |loading_jk|) is a ranking score, not a percentage,
  and is left unchanged so that feature selections already run stay
  reproducible; the console now prints its formula. Aligning it on squared
  loadings would change which features are selected and needs its own decision.

---

## ADR-018 — Default TEM feature exclusions: image-referenced and unvalidated features

**Date**: 2026-10-12
**Status**: superseded in part by ADR-020 (grey-level columns analysed by default)

(ADR-017, TEM pixel scale, is on the unmerged branch `feat/tem-pixel-scale`.)

**Context**: several TEM features produced artefacts in mito-marker-lab
experiments and were excluded by hand, experiment by experiment:

- `CristaeOrientation_Angle` is measured against the image frame and is
  circular (0° = 180°). It split ZFish P1 at 23° vs 158°, with most images on
  one side of 90° (EXP-031). It is still reported, with any value, when no
  cristae orientation is found (EXP-032 step 5c). Like the centroid
  coordinates, it describes the image, not the mitochondrion.
- The grey-level columns carry a strong imaging and staining batch effect.
  - KMeans on ZFish P1 split whole animals by grey level, `Mito_MedianInt`
    first (EXP-031).
  - Six of the seven processed TEM files hold per-image standardized grey
    levels, and one holds raw grey levels (EXP-032 step 5f).
  - In the raw export, image means range from 73 to 201 grey levels
    (EXP-034).
  - Brightness differs between animals even within one batch: in the ZFish
    Young/Old images, 4 fish are near 110 grey levels and 6 near 150–164,
    unrelated to age (EXP-032 step 5f).
  - Raw grey levels are therefore comparable within one image only, and no
    normalization has been validated.
- The `_CORR` columns are centred on 0, uncorrelated with the uncorrected
  column within an image, and poorly reproduced between two segmentations of
  the same images. Their definition is unknown (EXP-032 step 5f).
- `Intensity_SD_percent` and `Intensity_SD_percent_CORR` are coefficients of
  variation (SD / mean). They explode when the mean is close to 0, which is the
  case for the standardized files and for every `_CORR` mean (EXP-032 step 5d).
  The computation is not validated.
- `Skewness` and `Kurtosis` are unchanged by a per-image linear rescaling, so
  they are comparable across files (EXP-032 step 5f).

**Decision**:

- `controlled_vocabulary.py` lists the default exclusions in two constants,
  one per reason:
  - `TEM_IMAGE_REFERENCED_FEATURES`: `Mito_CentroidX/Y`, `Mito_FeretX/Y`,
    `CristaeOrientation_Angle`. For spatial studies only.
  - `TEM_UNVALIDATED_FEATURES` (`{feature: reason}`): the 10 grey-level
    columns, i.e. `Mito_MeanInt`, `Mito_MedianInt`, `Mito_TotalInt`,
    `Intensity_SD`, their four `_CORR` variants, and both
    `Intensity_SD_percent` columns. A feature leaves this dict, through a new
    ADR, once its computation or normalization is validated.
- `Skewness` and `Kurtosis` stay analysed by default.
- `TEM_NON_ANALYTICAL_FEATURES` is the union of the two lists (15 features).
  It is still the list stamped into `.var['is_non_analytical']`, so every
  analysis function excludes them with no change of its own.
- `TEM_FEATURE_SUBSETS` (ADR-014) lists analysed features only. The excluded
  features leave their categories, as the coordinates already did, and an
  opted-in feature falls back to `Other`. The four categories of ADR-014 are
  unchanged: Intensity keeps `Skewness` and `Kurtosis`, and Cristae
  Orientation keeps 3 features.
- `refresh_tem_non_analytical_flags()` re-stamps the flag on an AnnData saved
  by an older version. The flag is written at ingestion, so without this call
  the `.h5ad` files already on disk would keep the four-feature list.
- Opting a feature back in stays explicit:
  `.var.loc[feature_name, "is_non_analytical"] = False`. Grey levels are
  opted in for within-image comparisons (for example, pale vs dark
  mitochondria of the same image), and for within-batch comparisons once a
  normalization is validated.

**Alternatives considered**:

- One list, with every excluded feature called non-analytical: rejected. It
  hides why each feature is excluded. The unvalidated features are meant to
  return once validated; the image-referenced ones are not.
- Excluding `Mito_MeanInt` alone: rejected. `Mito_MedianInt`, `Mito_TotalInt`
  and `Intensity_SD` are rescaled per image in the same way, and
  `Mito_MedianInt` separated the batches most strongly (EXP-031).
- Keeping the grey levels in the default until a batch effect is shown in each
  analysis: rejected. A batch effect would enter generic analyses (PCA,
  clustering, radar) without any warning. An exclusion is visible, and is
  undone in one line.
- A second `.var` column (for example `is_unvalidated`) read by every analysis
  function: rejected. About ten modules each carry their own copy of the mask
  helper, and all of them would need the change. The reason is already
  recorded in `TEM_UNVALIDATED_FEATURES`.
- Re-ingesting the processed `.h5ad` files: rejected as the only path. The
  files live on Google Drive and are shared, so the refresh function is the
  safe way to apply the default to any copy.
- Encoding the angle as cos 2θ / sin 2θ: deferred. The angle stays relative
  to the image frame, and it is undefined for the mitochondria where no
  orientation is found.

**Consequences**:

- PCA, UMAP, radar, clustermap, feature selection and group comparison
  analyse 13 TEM features by default instead of 24: Size (4), Shape (4),
  Intensity (`Skewness`, `Kurtosis`) and Cristae Orientation (3). Results
  produced before this ADR are not comparable feature-for-feature.
- `run_feature_subset_challenge(tem_anndata, TEM_FEATURE_SUBSETS)` compares a
  two-feature Intensity subset and a three-feature Cristae Orientation subset.
- Code that reads `TEM_FEATURE_SUBSETS["Intensity"]` to study the grey levels
  must now name them explicitly.
- Validating an intensity normalization on the raw export (EXP-034) is the
  condition for bringing grey levels back into the default.

---

## ADR-019 — SFC experimental conditions: products declared in the notebook, read from the filename

**Date**: 2026-10-28
**Status**: accepted

**Context**: Colleagues test incremental conditions on SFC samples: products
are added to the same sample one after another (the substrates PGM, then ADP),
with a waiting time before each acquisition (1 min, 30 min). New products come
with new experiments. Under ADR-002 every allowed value is declared in
`controlled_vocabulary.py`, so every new product would need a package change
and a release. The SFC filename parser also ignored unknown words silently:
`PGM`, `ADP`, `1min` and `30min` disappeared, and the four tubes of one sample
received identical `.obs` metadata.

**Decision**:
- Naming: each filename lists every product present in the tube, in order of
  addition, with the waiting time (whole number + `s`, `min` or `h`) right
  after the product it refers to: `WORM_001_D08_AL_PGM_ADP_30min_DR`.
- The products are declared in the notebook,
  `ingest_sfc_folder(..., condition_tokens={token: description})`, checked
  (token form, no existing meaning in SFC filenames, non-empty description)
  and saved in `.uns["sfc_condition_tokens"]`. The fixed rules (time pattern,
  words without metadata, column names, bounds) stay in
  `controlled_vocabulary.py`. This amends ADR-002 for SFC product tokens only:
  the values of `condition` are checked by these rules and the declaration,
  not by a dict in `controlled_vocabulary.py`.
- `.obs` receives `condition` (categorical, categories in protocol order:
  fewer additions first, then shorter waiting time), `number_of_additions`,
  `minutes_after_last_addition` and one `with_<product>` boolean per product.
- A word that no rule recognises raises one
  `UnrecognisedFilenameTokenWarning` listing the words and showing how to
  declare a product; it is never stored. The words FlowJo adds are listed in
  `SFC_FILENAME_TOKENS_WITHOUT_METADATA` and skipped silently.
- Conditions are computed from `.obs["source_filename"]` by
  `annotate_sfc_conditions()`, once on the combined AnnData, so they can also
  be recomputed on a `.h5ad` loaded later. In append mode the saved products
  are read before concatenation, because `anndata.concat()` drops `.uns`.

**Alternatives considered**:
- Declare every product in `controlled_vocabulary.py` (ADR-002 unchanged): a
  package change and a release for every new product.
- Treat every unrecognised word as a product, without declaration: the 889
  filenames ingested so far contain `export`, `expor`, `DR+`, `P1`, `bis` and
  `BIS`, which would become products, and a typo would create a new condition
  without notice.
- A sample sheet (one row per tube, joined on the filename, as for clinical
  data in ADR-009): the cytometry standard (e.g. the CATALYST/diffcyt metadata
  table), and the right tool when doses or other parameters vary, but one more
  file to keep consistent with the tubes. Kept for when doses vary.
- Stop the ingestion on an unknown word: rejected by Gaëtan (2026-10-28) in
  favour of a warning, so that a FlowJo gate name does not block it.

**Consequences**:
- A new product is one line in the notebook; no release is needed.
- Two notebooks may describe one token differently; each `.h5ad` records the
  description it was built with.
- The SFC `condition` column holds products and times, whereas the TEM one
  holds groups such as `Young`/`Old`; both are read by `group_by="condition"`.
- The steps of one sample are repeated measures: comparisons pair them by
  `specie` + `subject_ID`, and the effective n is the number of samples
  (ADR-008).
- Not covered yet: doses and the acquisition start time (`$BTIM`).

---

## ADR-020 — TEM grey-level columns analysed by default again; only the image-referenced features are excluded

**Date**: 2026-11-09
**Status**: accepted

(Supersedes the grey-level part of ADR-018. The image-referenced part of
ADR-018 stands.)

**Context**:

- ADR-018 excluded 15 TEM features by default: the 5 image-referenced
  features and the 10 grey-level columns (`TEM_UNVALIDATED_FEATURES`), so 13
  features were analysed.
- Gaëtan decided on 2026-11-09 that, for now, every TEM measurement except
  the 5 image-referenced ones is analysed by default (23 features). Analyses
  were already opting the grey levels back in by hand (mito-marker-lab,
  EXP-052).
- No intensity normalization has been validated since ADR-018. The evidence
  of ADR-018 stands, and a new observation adds to it: on the mouse Take2
  data, PC2 is made of grey-level features and separates the 8 samples first
  acquired in 16-bit from the 13 others, with no overlap (mito-marker-lab,
  EXP-052, reference run).

**Decision**:

- `TEM_NON_ANALYTICAL_FEATURES` is `TEM_IMAGE_REFERENCED_FEATURES` only:
  `Mito_CentroidX/Y`, `Mito_FeretX/Y`, `CristaeOrientation_Angle` (5
  features). Every other TEM feature is analysed by default (23 features).
- `TEM_UNVALIDATED_FEATURES` keeps the 10 grey-level columns and the known
  limit of each. It no longer excludes them: it records that they are not
  validated, and gives the list for leaving them out in one line:
  `.var.loc[list(TEM_UNVALIDATED_FEATURES), "is_non_analytical"] = True`.
- `TEM_FEATURE_SUBSETS["Intensity"]` lists the 12 features it held before
  ADR-018: the 10 grey-level columns, `Skewness` and `Kurtosis`.
- `refresh_tem_non_analytical_flags()` applies the new default to `.h5ad`
  files saved by 0.3.0 or 0.4.0 (which flag 15 features), and names in the
  console the analysed features that are not validated.

**Alternatives considered**:

- Keep the ADR-018 default and opt the grey levels in per analysis: rejected
  by Gaëtan (2026-11-09) for now. This is what EXP-052 did.
- Empty `TEM_UNVALIDATED_FEATURES`: rejected. The features are still not
  validated, the reasons would be lost from the code, and analyses that read
  the dict to build a control without grey levels (EXP-052) would get an
  empty list.
- A warning in every analysis function when grey levels are analysed:
  rejected for now. About ten modules carry their own copy of the mask helper
  (ADR-018); the console note of the refresh function is the one place every
  `.h5ad` goes through.

**Consequences**:

- PCA, UMAP, radar, clustermap, feature selection and group comparison
  analyse 23 TEM features by default instead of 13. Results produced with
  0.3.0 or 0.4.0 defaults are not comparable feature-for-feature.
- Imaging and staining batch effects carried by the grey levels can enter
  default PCA, clustering and ML results. A grey-level-driven result must be
  checked against a run without them.
- `run_feature_subset_challenge(tem_anndata, TEM_FEATURE_SUBSETS)` compares a
  12-feature Intensity subset again.
- Code that computes "the default features without grey levels" from
  `.var['is_non_analytical']` (e.g. the EXP-052 control run) must remove
  `TEM_UNVALIDATED_FEATURES` itself.
- Validating an intensity normalization (EXP-034) remains the condition for
  removing a feature from `TEM_UNVALIDATED_FEATURES`.

---

## ADR-021 — SFC .obs columns declared in the notebook, read from filename words

**Date**: 2026-11-19
**Status**: accepted

(Amends ADR-002 for the SFC columns declared in the notebook, as ADR-019 did
for SFC products.)

**Context**: A colleague's FLY filenames carry a word that the package does
not know: `S` for Smurf flies and `NonS` for non-Smurf flies (Smurf = flies
whose gut lets a blue dye leak out). The word was ignored with an
`UnrecognisedFilenameTokenWarning`, and no `.obs` column recorded it. The only
way to declare a word from the notebook was `condition_tokens` (ADR-019), which
treats the word as a product added to the tube: `S` would count as one
addition, and `S_PGM_ADP_30min` would mix the fly's phenotype with the
products. Under ADR-002, a new sample description needs a new field in
`controlled_vocabulary.py`, a package change and a release.

**Decision**:
- The notebook declares `.obs` columns and the value each filename word gives:
  `ingest_sfc_folder(..., filename_columns={"smurf_status": {"S": "Smurf",
  "NonS": "Non_Smurf"}})`. `annotate_sfc_filename_columns()` does the same on
  an AnnData already ingested, from `.obs["source_filename"]`, without reading
  the `.fcs` files again.
- A word matches only as a whole word between `_`, and case matters. A file
  without a word of the column gets NaN. Several words may give the same value
  (aliases). A filename whose words give two values to one column raises a
  `ValueError` that lists every such file; `ingest_sfc_folder()` checks every
  filename before reading any `.fcs` file.
- Checks (`_validate_filename_columns`): a column name starts with a letter and
  holds letters, digits or `_`. A column computed by the ingestion cannot be
  declared (`SFC_OBS_COLUMNS_RESERVED_FROM_FILENAME_DECLARATION`, the
  `with_<product>` and `fcs_*` columns). A word has the form of a product token,
  has no meaning in SFC filenames yet, fills one column only, and is not a
  declared product. A value is a non-empty string.
- `diet`, `age_group` and `treatment` accept declared words
  (`SFC_OBS_COLUMNS_EXTENDABLE_FROM_FILENAME`): the built-in words keep their
  value and the declared words add values (e.g. `{"diet": {"CR":
  "Caloric_Restriction"}}`). Any other existing column is replaced.
- Each declared column is categorical: built-in values first, then the
  declared values in alphabetical order. Alphabetical, because `.h5ad` stores
  the `.uns` dicts sorted by key, so the declaration order would change once
  the file is saved and annotated again.
- The declaration is saved in `.uns["sfc_filename_columns"]`, merged word by
  word with a saved one, and read back in append mode (`anndata.concat()`
  drops `.uns`).
- `annotate_sfc_conditions()` reads the saved declaration: the declared words
  are recognised and never reported. Its `UnrecognisedFilenameTokenWarning`
  now shows both ways of declaring a word, as a product (`condition_tokens`) or
  as the value of a column (`filename_columns`), with the unknown words already
  written into both code examples. During ingestion the columns are written
  first, then the conditions.

**Alternatives considered**:
- Declare `S` and `NonS` as products (`condition_tokens`): works today, but
  counts a phenotype as an addition and mixes it into `condition`.
- One field per new description in `controlled_vocabulary.py` (ADR-002
  unchanged): a package change and a release each time.
- A sample sheet joined on `subject_ID` with `enrich_with_clinical_data()`
  (ADR-009): the cytometry standard, already available, and the right tool for
  numeric values or many variables per subject; but one more file to keep
  consistent with the tubes, and it cannot describe two tubes of one subject
  differently.
- Numeric values (e.g. a temperature): not covered; values are text. A sample
  sheet or `map_obs_values()` handles them.

**Consequences**:
- A new sample description is one dict in the notebook; no release is needed.
- Two notebooks may map one word differently; each `.h5ad` records the mapping
  it was built with.
- When `age_group` or `treatment` is extended, it becomes categorical and a
  missing value is NaN instead of the empty string `""`.
- A word that is a product in one dataset cannot be a column value in the same
  dataset.
- A typo in the declaration (a word found in no filename) is reported by the QC
  block (`CHECK` line), not raised.

---

## ADR-022 — SFC preprocessing in the package: flowAI ported to Python, one step per call, .fcs in and .fcs out

**Date**: 2026-11-21
**Status**: accepted

**Context**: Before ingestion, every SFC tube goes through three steps done by
hand in FlowJo: the flowAI plugin (quality control of the acquisition), a P1 gate
on FSC-A / SSC-A, and a DR+ gate on a red channel. mito-marker-lab EXP-067
studied them on 12 experiments (443 gated samples, 469 tubes with the plugin's
per-event labels). The order in the workspaces is flowAI, then P1, then DR+.
The plugin runs R code shipped with it (flowAI 1.x and mFilter's cffilter); R is
not installed on the lab machines and not wanted as a dependency of the package.
The colleague must be able to reopen every intermediate result in FlowJo.

**Decision**:
- flowAI is ported to Python (`sfc/flowai.py`) from the R code shipped with the
  plugin, with the plugin defaults (0.1 s bins, alpha 0.01, Christiano–Fitzgerald
  decomposition, binary segmentation with penalty 200 and at most 3
  changepoints, both sides of the dynamic range, every detector, remove from
  all). Validation (EXP-067): identical labels event by event in 12/12
  development and 35/35 readable test files, and 464/468 readable files overall
  (3 raw files rewritten after the plugin ran, 1 differing by one event). The
  segment-length rule of the changepoint package was set from the data: each
  side of a split keeps at least 3 bins. As flowCore does when reading the file,
  every channel is cut at $PnR - 1 before the checks, the Time channel included
  (some tubes hold Time values above their declared range).
- Each event gets its own label. The plugin writes labels in time order and
  FlowJo applies them in file order, which mislabels 1–28 % of the events of a
  tube whose Time channel goes back (8 tubes in EXP-067).
  `match_flowjo_plugin_order=True` reproduces the FlowJo exports.
- One function per step, each reading a folder of .fcs files and writing a
  folder of .fcs files: `run_flowai()`, `gate_p1()`, `pair_stained_unstained()`
  + `gate_deep_red()`. A step can be run alone, on any folder (e.g. P1 on good
  events FlowJo already produced). AnnData is built afterwards with
  `ingest_sfc_folder()`, unchanged.
- Written files keep every channel and every TEXT keyword of the source except
  the structural ones (`sfc/fcs_io.py`), so FlowJo reopens them like its own
  exports. Names follow FlowJo exports (`_FlowAIGoodEvents`, `_P1`, `_DR+`),
  which the filename parser already knows. `output_mode="all_events_flagged"`
  writes every event plus a label channel (`FlowAI`, `P1_Gate`, `DR_Gate`:
  2000 inside, 6000 outside, the plugin's convention), declared non-analytical.
- `read_flowjo_gates()` / `apply_flowjo_gates()` apply the gates of a FlowJo
  workspace in Python: exact for rectangles, within 0.09 % for polygons on log
  axes; polygons on a biexponential axis are approximated (asinh, within 0.33 %)
  and flagged.

**Alternatives considered**:
- Call R's flowAI from Python: exact by construction, but R, Bioconductor and
  rpy2/Rscript on every machine (Colab included) for one function; the port
  reaches the same labels.
- Steps on AnnData: flowAI needs the raw file with every channel in time order,
  and AnnData files cannot be reopened in FlowJo.
- One function chaining the three steps: the colleague wants to choose the steps.

**Consequences**:
- No R needed; the steps run on Colab and on the Mac (about 0.1–1 s per tube).
- Tubes processed by the plugin and tubes processed by the package differ only
  where the Time channel goes back (the package is right there).
- FlowJo's display of a file written by the package has not yet been checked by
  the colleague (a manual check, requested).
- flowAI's flow rate check removes up to half of the events of very sparse tubes
  (a few events per 0.1 s), as the plugin does; `second_fraction` widens the bins.

---

## ADR-023 — P1 as a fixed rule: FSC-A and SSC-A above 1, unsaturated

**Date**: 2026-11-21
**Status**: accepted

**Context**: P1 is drawn by hand as a large polygon on log FSC-A / log SSC-A, one
per FlowJo group (1 to 7 per experiment). EXP-067: outside P1 are almost only
events whose FSC-A (93 %) or SSC-A (6 %) area is <= 1, i.e. zero or negative,
which a log axis cannot show; applying another group's P1 to a tube changes its
kept fraction by 0–0.4 point.

**Decision**: `compute_p1_mask()` keeps the events with FSC-A > 1 and SSC-A > 1
and below saturation ($PnR - 1). A $PnR below the channel's largest value (some
FlowJo exports write $PnR = 1 for FSC-A / SSC-A) is not trusted: the most common
plausible range of the file's other channels is used instead (4194304 on the
Aurora) and a note is printed.

**Alternatives considered**:
- Template polygon or density contour on FSC/SSC: not needed, since the hand-drawn
  P1 does not cut the cloud itself.
- Replaying the hand-drawn P1 from the workspace: kept as `apply_flowjo_gates()`
  for experiments already gated.

**Consequences**: median Jaccard index 0.9993 with the hand-drawn P1 over 443
samples, 95th percentile of the kept-fraction difference 0.79 point. P1 no
longer depends on who draws it. It removes no "too large" or "too small"
mitochondria: a size filter, if wanted, is a separate decision.

---

## ADR-024 — DR+ threshold from the paired unstained tube, with two alerts for a human look

**Date**: 2026-11-21
**Status**: accepted

**Context**: DR+ is set by hand, per FlowJo group, "outside the brightness zone
of the unstained (NM) reference". EXP-067: the manual threshold lets through a
median 0.12 % of the paired NM events, but 0 to 12.6 % depending on the tube;
applying another group's threshold changes DR+ % by 10.6 points (median). Where
the NM and stained tubes overlap (Smurf: the NM holds a bright population), any
threshold is a trade-off and a rule and a person can differ by 40 points. Gaëtan
chose the rule and the two alerts (2026-11-21).

**Decision**:
- `gate_deep_red()`: DR+ = R2-A above the 99.9th percentile of R2-A in the
  paired NM tube after P1. `pair_stained_unstained()` pairs a DR tube with the NM
  tube of the same subject (filename words); the table can be edited, and
  several NM tubes separated by ';' are pooled (for experiments whose NM tubes
  are other animals).
- Alert 1, NM bright tail: asinh(q99.9 / 250) − asinh(q99 / 250) of the NM tube
  > 0.867. Alert 2, threshold sensitivity: more than 44.8 % of the stained events
  between the NM's 99th and 99.99th percentiles. A tube with an alert is gated
  and flagged (summary table, console, QC figure), not dropped.
- Cutoffs calibrated in EXP-067 amendment 1 (pre-registered): 202 stained tubes
  of 10 experiments; target |rule − hand| > 10 points; Youden's J on all tubes.

**Alternatives considered**:
- A quantile of the pooled NM tubes of the FlowJo group (EXP-067 DR-b): same
  distance to the hand (4.8 vs 4.9 points), kept as the ';' option.
- Median + k robust SD of the NM (EXP-067 DR-c, exploratory): further from the
  hand (7.3 points), and wrong when the NM holds two populations.
- A first alert based on the edge of the NM main cloud: failed on a two-population
  NM (the edge fell beyond the threshold); replaced by shape-free measures.

**Consequences**:
- DR+ is reproducible and about 5 points from the hand in a typical tube; it
  cannot reproduce the hand exactly, because the hand is not constant.
- The alerts did not meet the pre-registered target (held-out sensitivity 0.64,
  specificity 0.80, criterion 0.80 / 0.80; in-sample 0.74 / 0.87). They catch
  tubes whose NM is abnormal (Smurf 28/29, D6-D7 3/3, Test 2 6/6) and miss tubes where the operator
  set a different threshold on a clean NM (Mouse, Killi, D08-D12), which no
  measure on the tubes can predict. An alert means "look at this tube", not
  "this tube is wrong"; no alert does not mean the hand would agree.

---

## ADR-025 — SHAP summed by group of features: net contribution per sample (grouped SHAP)

**Date**: 2026-12-02
**Status**: accepted

**Context**: models are trained on many features (268 bag features from 67 SFC
channels, 92 from 23 TEM measures). The SHAP beeswarm shows the top features
only; its last row, "Sum of N other features", mixed features of every kind and
could not be interpreted. The lab summed SHAP by laser family and by bag
statistic by hand (mito-marker-lab, EXP-105 Figure F8, sum of |SHAP| per
feature). Gaëtan asked for that summary to be drawn automatically with every
SHAP beeswarm, for SFC (scatter + one family per laser) and TEM (Size, Shape,
Intensity, Cristae Orientation), and for the "Sum of" row to be removed
(2026-12-02). Correlated features of one family (16 UV channels, 4 size
measures) can push in opposite directions, the model reading their difference:
how to add them up is a methodological choice.

**Decision**:
- A group's score is its net contribution: for each explained sample, add the
  SHAP values of the group's features with their sign, take the absolute value,
  average over the samples. Shares divide by the sum over the groups. With one
  SHAP array per class, the absolute contribution is averaged over the classes.
  By SHAP additivity, the signed group contributions of a sample add up to
  (prediction − baseline): nothing is counted twice.
- Groups come from the controlled vocabulary: `TEM_FEATURE_SUBSETS` for TEM,
  `SFC_CHANNEL_FAMILY_BY_PREFIX` for SFC, bag statistic from the
  `{measure}__{statistic}` name; `cluster_k__fraction` → "Cluster composition";
  anything else → "Other" (listed in the console). `feature_groups` imposes
  custom groups.
- The figure adds a reference bar: each group's share of the features. Rows:
  all explained samples, then one per true class.
- `run_ml_analysis()` draws it after the beeswarm (StandardCV and LOGO) and
  returns the table as `results["shap_group_shares"]`. The bar charts, beeswarms
  and waterfall draw the top `ml_config["shap_max_display"]` features (default
  15), with no row summing the others.

**Alternatives considered**:
- Sum of |SHAP| per feature (EXP-105 F8): counts opposite pushes inside a group
  as two contributions; inflates large families of correlated channels.
  Rejected (Gaëtan, 2026-12-02).
- Groups as players of a Shapley game (shap `PartitionExplainer`, one
  explanation per grouping): exact group attributions, but a second, slower
  explanation per grouping, and a different explainer from the one behind the
  beeswarm. Not needed for a descriptive summary.

**Consequences**:
- Group shares are not directly comparable with EXP-105 F8 (sum of |SHAP|).
- Random pushes cancel more inside large groups: when no group matters, small
  groups sit a little above their reference and large groups below it. The
  reading notes say so; only clear gaps should be read.
- Like any SHAP summary, a share describes the model, not the biology: a group
  can carry weight through its correlation with another group or with a
  technical effect.

---

## ADR-026 — Multiclass SHAP: no signed mean over classes; stacked importance bar; expected class rank for ordered classes

**Date**: 2026-12-02
**Status**: accepted

**Context**: a multiclass model has one SHAP array per class. The LOGO and
StandardCV SHAP figures drew a "Global" beeswarm, the mean over classes of the
signed SHAP values. MLP, SVM, KNeighbors and GaussianNB are explained on
`predict_proba` (KernelExplainer), RandomForest and ExtraTrees on the class
probabilities stored in the trees (TreeSHAP). The probabilities add up to 1
for every sample and SHAP values are linear in the explained output, so the
exact SHAP values of one feature add up to 0 over the classes: the signed mean
is 0. KernelExplainer (shap's default `l1_reg="num_features(10)"`) keeps at
most 10 features per sample and class, chosen class by class, so its sums
depart from 0, by approximation error only. XGBoost, GradientBoosting and
ElasticNet are explained on log-odds, which share no common reference across
classes: a signed mean has no meaning there either. Seen on a 3-class age
model in mito-marker-lab, EXP-106 (2026-12-02). Gaëtan asked for views that do
not cancel out, and for a signed view of ordered classes.

**Decision**:
- No beeswarm averages the signed SHAP values of the classes. Multiclass
  models get one beeswarm per class, always (`shap_per_class_plots` no longer
  claims to control them); the console says why there is no global beeswarm.
- The all-classes importance views combine the classes through absolute
  values: StandardCV keeps shap's stacked bar; the LOGO bar becomes a stacked
  bar whose segments are the class importances divided by the number of
  classes (same length and ranking as before). Classes are stacked in class
  order, or in `shap_class_order`, so a class keeps its colour.
  `shap_per_class_plots` adds the per-class bar charts and feature-group
  figures, as before.
- `ml_config["shap_class_order"]` (default None) lists the classes from lowest
  to highest. It must name every class of the target exactly once; this is
  checked before training. For models explained on probabilities, a beeswarm of
  the expected class rank E = sum_k rank_k x P_k (ranks 0, 1, 2 …) is drawn
  before the class beeswarms. Its SHAP values are sum_k rank_k x SHAP_k and its
  baseline sum_k rank_k x baseline_k: no new SHAP computation. StandardCV
  prints the check baseline + sum of SHAP = predicted expected rank. In LOGO,
  the values keep the per-fold scale of the class beeswarms (each fold divides
  all its classes by one number). Log-odds models get no expected-rank
  beeswarm, with a console note. Binary and regression ignore the key.
- Multiclass beeswarm labels end with the Spearman correlation between the
  feature's value and its SHAP value over the dots, "(ρ +0.81)", or "(ρ n/a)"
  when either is constant.

**Alternatives considered**:
- Keep the signed global beeswarm with a warning: it shows 0 or noise; rejected.
- A beeswarm of |SHAP| averaged over classes: it does not cancel, but loses the
  direction, which is what a beeswarm adds to the bar chart; rejected.
- Explain the expected rank with a second KernelExplainer on x -> sum_k rank_k
  x P_k(x): a second, slow explanation for a value that linearity already gives;
  rejected.
- A numeric value per class (e.g. mean age of each class) instead of ranks,
  giving an expected value in a unit: not needed yet; ranks keep the reading
  simple. Can be added later as a new option.
- An ordinal model (e.g. cumulative logit): changes the model, not the figures;
  out of scope.

**Consequences**:
- Multiclass runs draw one beeswarm fewer, plus the expected-rank beeswarm
  when `shap_class_order` is set.
- The expected rank assumes equal steps between neighbouring classes: Middle
  sits halfway between Young and Old.
- For exact SHAP values, shifting every rank by the same number leaves the
  SHAP values of E unchanged. With KernelExplainer's 10-feature selection the
  class sums are not exactly 0, so this holds only approximately.
- ρ gives the direction of a monotonic effect, not its size; with
  KernelExplainer's 10-feature selection many dots sit at 0, which pulls ρ
  toward 0.
- Like every SHAP summary, these views describe the model, not the biology.

---

## ADR-027 — Kernel SHAP: every feature estimated, coalition sampling seeded

**Date**: 2026-12-11
**Status**: accepted

**Context**: Models without an exact SHAP explainer (MLP, SVM, GaussianNB,
KNeighbors) are explained with shap's KernelExplainer, which samples random
coalitions of features and solves a weighted regression. Two shap 0.54 defaults
applied: `l1_reg="num_features(10)"`, which keeps only the 10 strongest features
of each explained sample and class and sets every other SHAP value to 0, and an
unseeded draw from numpy's global random generator. With bag features (142 SFC
channels × 4 statistics = 568 columns), 558 of 568 values were 0 for every
explained bag, the feature-group sums (ADR-025) only added the 10 kept features,
and two identical runs gave different SHAP values (seen on Fly SFC on 2026-11-20
and in mito-marker-lab EXP-106: exactly 10 non-zero values per sample). Gaëtan
decided on 2026-12-02 to fix both in a dedicated change.

**Decision**:
- `_compute_shap_values()` calls KernelExplainer with `l1_reg=False`: every
  feature is estimated, with shap's default number of model evaluations
  (`nsamples="auto"` = 2 × features + 2048).
- The global numpy generator is seeded just before the call from
  `[random_state, fold index]` (LOGO) or `[random_state]` (StandardCV), through
  `np.random.SeedSequence`, and restored afterwards so the rest of the program is
  not affected.
- TreeExplainer and LinearExplainer are exact and deterministic: unchanged.
- The SHAP console block states both settings.

**Alternatives considered**:
- `l1_reg="aic"` or `"bic"`: still a feature selection, with a data-dependent
  number of features; the group sums would stay incomplete.
- More evaluations (`nsamples`) instead of no regularisation: lowers the noise but
  does not remove the 10-feature cut.
- Seeding through a shap argument: shap 0.54 KernelExplainer has none.

**Consequences**:
- SHAP values of KernelExplainer models change (no longer 10 non-zero values per
  sample); results computed before this change are not comparable value by value.
- Without the l1 selection, many small contributions are estimated with sampling
  noise; rankings rest on averages over many explained samples.
- Runs are reproducible: same data, settings and random_state give the same SHAP
  values.

---

## ADR-NNN — Template for future entries

Copy and fill in for each new decision:

```markdown
## ADR-NNN — <short title>

**Date**: YYYY-MM-DD
**Status**: accepted | superseded by ADR-MMM | deprecated

**Context**: <why did this decision need to be made? what was the situation?>

**Decision**: <what was decided?>

**Alternatives considered**:
- <alternative 1>: <why rejected>
- <alternative 2>: <why rejected>

**Consequences**: <what changes as a result? what are the trade-offs?>
```
