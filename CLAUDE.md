# CLAUDE.md

This file provides guidance to Claude Code when working in the torpmodels package.

## Package Overview

**torpmodels** provides pre-trained ML models for AFL analytics, served via GitHub releases with local caching. `load_model.R` has the two model loaders (`load_torp_model()`, `load_stat_model()`); the package also exports atomic-publish, manifest-sync, and vendored-versebus helpers (see R Code below) — it is no longer just loaders.

## Architecture

See [ARCHITECTURE.md](ARCHITECTURE.md) for full documentation, Mermaid diagrams, and model catalog.

### R Code (5 files)
- `R/load_model.R` - The model loaders and cache helpers (exports also live in `model_meta.R`, `publish.R` and `versebus.R`): `load_torp_model()`, `load_stat_model()`, `list_available_models()`, `check_model_cache()`, `clear_model_cache()`
- `R/torpmodels-package.R` - Package-level docs
- `R/model_meta.R` - Provenance stamping for saved models (see Training Scripts below)
- `R/publish.R` - Atomic model-group publishing (`publish_model_group()`)
- `R/versebus.R` - Vendored cross-verse publish/pull helper, kept in sync by diff with the copies in `torpverse/torp/R/versebus.R` and pannaverse's package (`ECOSYSTEM-FIX-PLAN.md` has the canonical spec) — not dead code, don't delete it as unused

### Model Types
- **Core models** (tag: `core-models`): `ep`, `wp`, `wp_calibration`, `shot` (asset `shot_ocat_mdl.rds`), `match_gams`, `match_xgb_pipeline`, `match_margin_calibration`, `shot_player_df`, `xgb_win_model` — loaded via `load_torp_model()`. The same release also carries `live_wp_calibration.json`, a browser asset for the blog worker (from `data-raw/05-live-wp-model/fit_live_wp_calibration.R`) that `load_torp_model()` cannot load
- **Stat models** (tag: `stat-models`): 84 per-statistic GAMs as of 2026-09-27 (goals, disposals, etc. — count drifts as stats are added; `gh release view stat-models --repo peteowen1/torpmodels --json assets --jq '.assets[].name' | grep -c rds` for the current figure) — loaded via `load_stat_model()`

### Caching
Models cache to `tools::R_user_dir("torpmodels", "cache")/models/`. Use `force_download = TRUE` to bypass cache.

### Model Training Scripts (`data-raw/`)

**`data-raw/train_models.R` is THE canonical entry point for EP/WP/shot training** — replaces the old standalone `train_ep_model*.R` / `train_wp_model*.R` / `train_shot_model*.R` scripts (deleted; git history retains them). Run from the torpmodels root:
```
Rscript data-raw/train_models.R ep wp shot                 # canonical full retrain + upload
Rscript data-raw/train_models.R wp --no-upload              # local-only
Rscript data-raw/train_models.R ep wp --seasons 2021 2024   # explicit window
Rscript data-raw/train_models.R wp --insample-ep            # legacy comparison; never uploads
Rscript data-raw/train_models.R wp --skip-slope-gate         # disable the temporal Q4/close release gate (emergencies only)
Rscript data-raw/train_models.R wp --no-calibrate            # skip WP recalibration entirely; forces --no-upload
```
It `devtools::load_all()`s dev torp (and dev torpmodels) itself — no separate `*_run.R` wrapper needed. Every model it saves carries a `torp_meta` provenance stamp (see `R/model_meta.R`) and publishes atomically via `publish_model_group()` (see `R/publish.R`), so a shot model can never upload without its `shot_player_df` sidecar, a WP model can never upload without its `wp_calibration` sidecar, and a silent overwrite is detectable via `check_manifest_sync()`.

**WP recalibration + temporal slope gate** ([`../docs/plans/FABLE-RECAL-PLAN.md`](../docs/plans/FABLE-RECAL-PLAN.md), on by default for every WP training run): `train_core_models()`'s WP branch trains a temporal variant (EP+WP on seasons before the last completed season, scored on that held-out season), fits a three-coefficient calibration on the honest OOS predictions (form `leverage_interaction_v1`: intercept `a`, slope `b` and a leverage interaction `c`; default of `fit_wp_calibration_deduped()` and `wp_crossfit_calibrate()` in `data-raw/lib/train_lib.R`), and gates the release on `|calibrated slope - 1| <= 0.10` on all rows and `<= 0.25` in the Q4/close cell (`validate_wp_temporal_slope()` defaults in `train_lib.R`): a breach aborts before anything is written or published. On a pass, the fitted coefficients ship as `wp_calibration.rds`. `--skip-slope-gate` disables the abort (emergencies only, slopes still print); `--no-calibrate` (or `--insample-ep`) skips the whole layer and forces `--no-upload`. torp applies the calibration at serve time in `get_wp_preds()` with an identity fallback when the sidecar is absent: see `torp/CLAUDE.md`.

- `data-raw/lib/train_lib.R` - The fitting functions (`fit_ep()`, `fit_wp()`, `fit_shot()`, `train_core_models()` orchestrator, etc), plus the WP recalibration/gate functions (`fit_wp_temporal_variant()`, `fit_wp_calibration()`, `wp_gate_slope()`, `validate_wp_temporal_slope()`, `cv_wp_oos_preds()`). No side effects at source time — both `train_models.R` and `torp/data-raw/rebuild_everything.R` Phase 4 source it. WP's `monotone_constraints` are *derived* from `torp:::WP_MODEL_FEATURES`/`WP_MONOTONE_INCREASING`, never hand-inlined (this is the fix for the 15-vs-18-entry constraint bug that shipped in production).

**Match margin recalibration + slope gate** (2026-07, [`../docs/plans/FABLE-MATCH-MAE-PLAN.md`](../docs/plans/FABLE-MATCH-MAE-PLAN.md), analogous to the WP pattern above but lives in **torp**, not torpmodels): `run_predictions_pipeline()` (`torp/R/match_model.R`) fits a single-slope temporal-holdout calibration (`fit_match_margin_calibration()`, `torp/R/match_calibration.R`) each retrain — train on all seasons but the most recent, score that season OOS, fit `b = coef(lm(margin ~ pred_margin + 0))`. Gated on the raw OOS slope staying inside `MATCH_MARGIN_SLOPE_GATE` (`torp/R/constants_match.R`); a breach skips uploading a new sidecar (keeps the previous one, or identity) rather than aborting the whole pipeline — weekly predictions still need to ship, unlike the standalone EP/WP/shot retrain. Applied at serve time via `apply_match_margin_calibration()` with an identity fallback, same contract as `get_wp_preds()`.
- `02-wp-model/validate_cv_ep_wp.R` - Compares WP trained with in-sample vs cross-validated EP predictions (sources `lib/train_lib.R` for the shared data/fold/CV plumbing); quantifies the CV-EP improvement.
- `04-match-model/train_match_models.R` - Rolling week-by-week out-of-sample evaluation (GAM/XGBoost/blends vs Squiggle). Set `TEST_SEASONS` to a finite range for the eval window.
- `01-ep-model/train_ep_model_live_v2.R` - Live EP model (14 features; drops `lag_goal_x`, adds `phase_of_play` + `chain_action_num`) → `ep_model_live_v2.json`/`.rds`. Save/export happens before the Daicos-R6 sanity-check diagnostics, which are `tryCatch`-wrapped so a brittle hardcoded-match lookup can never undo the save.
- `05-live-wp-model/train_live_wp_model.R` - Live WP model (GAM → `live_wp_lookup.json` lookup table for browser)
- `05-live-wp-model/train_live_wp_chain_v4.R` - Chain-aware live WP export (possession-POV) → `wp-model-chain.json`
- `convert_rda_to_rds.R` - Utility to convert legacy `.rda` model files to `.rds` format

One script per live JSON artifact now (the superseded `train_ep_model_live.R` v1, `train_live_wp_chain.R`/`_v2.R`/`_v3.R`, and the experimental `train_live_wp_xgb.R` are deleted; git history retains them). Each envelope carries `trained_on`, `exported_at`, `torp_sha`, and `script` metadata.

**`data-raw/debug/`** holds scratch/experimental WP-comparison and calibration scripts — not part of the pipeline; ignore when tracing the training flow.

**Archived match-model experiments (deleted 2026-11-17, torpverse review W11):** the `ws*.R` workstream scripts and everything in `data-raw/04-match-model/experiments/` except `rolling_lib.R` (sourced by `train_match_models.R`), `arm_lib.R`, `scorecard_lib.R`, `signal_gate.R` and `results/ws1_beta_drift.csv` (read by torp's explainer). They are kept at the git tag `archive-2026-11`: `git show archive-2026-11:<path>` reads one, `git checkout archive-2026-11 -- <path>` restores one.

**Training order matters:** EP must be trained before WP (WP uses EP predictions as features) — `train_core_models()` enforces this automatically.

### Live Model Export
Live models are exported as JSON for browser/Worker inference on inthegame-blog:
- EP: `ep-model-live.json` (XGBoost tree structure → Worker tree walk in `worker/src/ep-model.js`)
- WP: `live-wp-lookup.json` (GAM lookup table → browser)
- WP, chain-aware: `wp-model-chain.json` (XGBoost, possession point of view → Worker; `05-live-wp-model/train_live_wp_chain_v4.R`), with its calibration file `live-wp-calibration.json` (`05-live-wp-model/fit_live_wp_calibration.R`)
- xG: `xg-lookup.json` (GAM grid → browser, generated by `torp/scripts/live-model-export.R`)

### Weather Data Dependency
Weather data is loaded from torpdata's `weather-data` release via `load_weather()`. Run `torp/data-raw/01-data/get_weather_data.R` to refresh it.

### Releasing Models
Core EP/WP/shot models are released by `Rscript data-raw/train_models.R ...` (see Model Training Scripts above), which publishes through `publish_model_group()` (`R/publish.R`). Never upload a core model with a bare `piggyback::pb_upload()`: it skips the sidecar and manifest guards.

## Testing

- `tests/testthat/test-train_lib.R` — sources `data-raw/lib/train_lib.R` directly (side-effect-free at source time); covers the WP recalibration/gate pure functions and the `train_core_models()` WP-branch wiring (all mocked, network-free)
## CI/CD

| Workflow | Trigger | Purpose |
|----------|---------|---------|
| `test-package.yml` | Push to `main`/`dev`, PR to `main`, manual | R CMD check on ubuntu-latest (R release) |

Models themselves are trained and released by hand (see Releasing Models); there is no automated training workflow in this repo.

## Known Issues
- XGBoost models saved as RDS can be incompatible across XGBoost versions. Use `force_download = TRUE` to re-download.
- Shot model requires `library(mgcv)` loaded before `predict()` — otherwise `Xbd` function not found.
