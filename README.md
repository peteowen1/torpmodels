# torpmodels

<!-- badges: start -->
[![Lifecycle: experimental](https://img.shields.io/badge/lifecycle-experimental-orange.svg)](https://lifecycle.r-lib.org/articles/stages.html#experimental)
<!-- badges: end -->

Pre-trained machine learning models for AFL analytics, used by [torp](https://github.com/peteowen1/torp).

## Installation

```r
# install.packages("devtools")
devtools::install_github("peteowen1/torpmodels")
```

## Available Models

### Core Models

| Model | Type | Description | Size |
|-------|------|-------------|------|
| `ep_model` | XGBoost (multiclass) | Expected Points from field position | ~600 KB |
| `wp_model` | XGBoost (binary) | Win Probability from game state | ~100 KB |
| `shot_ocat_mdl` | GAM (ordered categorical) | Shot outcome: miss/behind/goal | ~16 MB |
| `match_gams` | GAM pipeline (5 models) | Sequential match predictions (xPoints → xScore diff → conv diff → score diff → win) | ~2 MB |
| `wp_calibration` | Logit calibration sidecar | WP temporal recalibration, published with `wp_model` | <1 KB |
| `match_margin_calibration` | Single-slope sidecar | Match margin recalibration, published with `match_gams` | <1 KB |
| `match_xgb_pipeline` | XGBoost pipeline (5 models) | Match predictions, evaluation/comparison only | |
| `shot_player_df` | Lookup table | Shot player IDs mapped to lumped factor levels, sidecar of `shot_ocat_mdl` | |
| `xgb_win_model` | XGBoost | Legacy match win model | |

### Stat Models

84 per-statistic GAM models (as of 2026-09-27; the count drifts as stats are added, so use `list_available_models()` for the current list) for projecting individual player statistics, including goals, disposals, tackles, marks, clearances, and more.

## Usage

```r
library(torpmodels)

# Load core models
ep_model <- load_torp_model("ep")
wp_model <- load_torp_model("wp")
shot_model <- load_torp_model("shot")
match_gams <- load_torp_model("match_gams")

# Load stat models
goals_model <- load_stat_model("goals")
disposals_model <- load_stat_model("disposals")

# List all available models
list_available_models()

# Check what's cached locally
check_model_cache()

# Clear cache if needed
clear_model_cache("all")
```

## Model Storage

Models are distributed via GitHub releases and cached locally after first download. The local cache lives at:

```r
tools::R_user_dir("torpmodels", "cache")
```

This keeps the package lightweight (~50 KB installed) while providing fast access after initial load.

## Related Packages

- [torp](https://github.com/peteowen1/torp) -- Core AFL analytics package (uses these models)
- [torpdata](https://github.com/peteowen1/torpdata) -- Processed AFL data via GitHub releases
