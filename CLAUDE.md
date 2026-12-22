# CLAUDE.md

**torpmodels** provides pre-trained ML models for AFL analytics, served via GitHub releases with local caching, plus atomic-publish, manifest-sync and vendored-versebus helpers. Model catalog and diagrams: [ARCHITECTURE.md](ARCHITECTURE.md).

## Package notes

- `R/versebus.R` is a vendored cross-verse publish/pull helper, kept in sync by diff with the copies in `torpverse/torp/R/versebus.R` and pannaverse's package (`C:\dev\ECOSYSTEM-FIX-PLAN.md` has the canonical spec). It is not dead code; do not delete it as unused.
- **Core models** (tag `core-models`) load via `load_torp_model()`: `ep`, `wp`, `wp_calibration`, `shot` (asset `shot_ocat_mdl.rds`), `match_gams`, `match_xgb_pipeline`, `match_margin_calibration`, `shot_player_df`, `xgb_win_model`. The same release carries `live_wp_calibration.json`, a browser asset for the blog worker (from `data-raw/05-live-wp-model/fit_live_wp_calibration.R`) that `load_torp_model()` cannot load.
- **Stat models** (tag `stat-models`) are per-statistic GAMs loaded via `load_stat_model()`. The count drifts as stats are added: `gh release view stat-models --repo peteowen1/torpmodels --json assets --jq '.assets[].name' | grep -c rds`.
- Models cache to `tools::R_user_dir("torpmodels", "cache")/models/`; `force_download = TRUE` bypasses it.

## Training and releasing models

**`data-raw/train_models.R` is the one entry point for EP/WP/shot training** (it replaced the old standalone `train_ep_model*.R` / `train_wp_model*.R` / `train_shot_model*.R`, deleted; git history keeps them). Run from the torpmodels root:

```
Rscript data-raw/train_models.R ep wp shot                 # canonical full retrain + upload
Rscript data-raw/train_models.R wp --no-upload              # local-only
Rscript data-raw/train_models.R ep wp --seasons 2021 2024   # explicit window
Rscript data-raw/train_models.R wp --insample-ep            # legacy comparison; never uploads
Rscript data-raw/train_models.R wp --skip-slope-gate         # disable the temporal Q4/close release gate (emergencies only)
Rscript data-raw/train_models.R wp --no-calibrate            # skip WP recalibration entirely; forces --no-upload
```

It `devtools::load_all()`s dev torp and dev torpmodels itself. EP trains before WP (WP uses EP predictions as features); `train_core_models()` enforces this. Every saved model carries a `torp_meta` provenance stamp (`R/model_meta.R`) and publishes atomically via `publish_model_group()` (`R/publish.R`), so a shot model cannot upload without its `shot_player_df` sidecar, a WP model cannot upload without its `wp_calibration` sidecar, and a silent overwrite is detectable via `check_manifest_sync()`. **Never upload a core model with a bare `piggyback::pb_upload()`: it skips the sidecar and manifest guards.** Models are trained and released by hand; there is no automated training workflow in this repo.

**WP recalibration + temporal slope gate** (on by default; plan: [`../docs/plans/FABLE-RECAL-PLAN.md`](../docs/plans/FABLE-RECAL-PLAN.md)). `train_core_models()`'s WP branch trains a temporal variant (EP+WP on seasons before the last completed season, scored on that held-out season), fits a three-coefficient calibration (`leverage_interaction_v1`: intercept `a`, slope `b`, leverage interaction `c`) on the honest out-of-sample predictions, and gates the release on `|calibrated slope - 1| <= 0.10` on all rows and `<= 0.25` in the Q4/close cell (defaults of `validate_wp_temporal_slope()` in `data-raw/lib/train_lib.R`). A breach aborts before anything is written or published. On a pass the coefficients ship as `wp_calibration.rds`; torp applies them at serve time in `get_wp_preds()`, with an identity fallback when the sidecar is absent (see `torp/CLAUDE.md`).

`data-raw/lib/train_lib.R` holds the fitting functions and the gate functions, with no side effects at source time (both `train_models.R` and `torp/data-raw/rebuild_everything.R` Phase 4 source it). WP's `monotone_constraints` are derived from `torp:::WP_MODEL_FEATURES` / `WP_MONOTONE_INCREASING`, never hand-inlined (a 15-vs-18-entry constraint bug once shipped to production).

**Match margin recalibration + slope gate** lives in torp, not here ([`../docs/plans/FABLE-MATCH-MAE-PLAN.md`](../docs/plans/FABLE-MATCH-MAE-PLAN.md)): `run_predictions_pipeline()` fits a single-slope temporal-holdout calibration each retrain and gates on `MATCH_MARGIN_SLOPE_GATE` (`torp/R/constants_match.R`). Unlike the EP/WP/shot retrain, a breach skips uploading a new sidecar (keeping the previous one, or identity) rather than aborting, because weekly predictions still have to ship.

Other scripts worth knowing about:

- `04-match-model/train_match_models.R`: rolling week-by-week out-of-sample evaluation (GAM/XGBoost/blends vs Squiggle). Set `TEST_SEASONS` for the eval window.
- `01-ep-model/train_ep_model_live_v2.R`: live EP model, saved before its Daicos-R6 sanity diagnostics, which are `tryCatch`-wrapped so a brittle hardcoded-match lookup can never undo the save.
- `05-live-wp-model/`: `train_live_wp_model.R` (GAM lookup, `live-wp-lookup.json`) and `train_live_wp_chain_v4.R` (chain-aware, possession point of view, `wp-model-chain.json`, with `fit_live_wp_calibration.R` for its calibration file). One script per live JSON artifact; each envelope carries `trained_on`, `exported_at`, `torp_sha` and `script`. The live models feed inthegame-blog's Worker (`worker/src/ep-model.js` tree-walk; EP is `ep-model-live.json`); the xG lookup grid (`xg-lookup.json`) comes from `torp/scripts/live-model-export.R`.
- `data-raw/debug/` is scratch; ignore it when tracing the training flow.
- **Archived match-model experiments** (deleted 2026-11-17, torpverse review W11): the `ws*.R` scripts and everything in `04-match-model/experiments/` except `rolling_lib.R`, `arm_lib.R`, `scorecard_lib.R`, `signal_gate.R` and `results/ws1_beta_drift.csv` (read by torp's explainer). They are kept at git tag `archive-2026-11`: `git show archive-2026-11:<path>` reads one, `git checkout archive-2026-11 -- <path>` restores one.
- Weather: the match model loads weather from torpdata's `weather-data` release (`load_weather()`); refresh with `torp/data-raw/01-data/get_weather_data.R`.

## Testing and CI

`tests/testthat/test-train_lib.R` sources `data-raw/lib/train_lib.R` directly and covers the WP recalibration/gate pure functions and the `train_core_models()` WP-branch wiring (mocked, network-free). `test-package.yml` runs R CMD check on push to `main`/`dev`, PRs to `main` and manual dispatch.

## Known issues

- XGBoost models saved as RDS can be incompatible across XGBoost versions; use `force_download = TRUE` to re-download.
- The shot model needs `library(mgcv)` loaded before `predict()`, otherwise `Xbd` is not found.
