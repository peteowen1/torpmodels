# train_lib.R is side-effect-free at source time, so tests can source() it.
# Load dev torp first (sibling repo) so torp::: calls inside train_lib.R
# resolve against current source rather than a possibly-stale installed copy.
.torp_test_paths <- c("../../../torp", "../../torp", "../torp")
.torp_test_path <- NULL
for (.p in .torp_test_paths) {
  if (file.exists(file.path(.p, "DESCRIPTION"))) {
    .torp_test_path <- .p
    break
  }
}
if (!is.null(.torp_test_path)) {
  suppressMessages(devtools::load_all(.torp_test_path, quiet = TRUE))
}

lib <- testthat::test_path("..", "..", "data-raw", "lib", "train_lib.R")
if (!file.exists(lib)) {
  # data-raw/ is .Rbuildignore'd (correctly -- it's not part of the
  # installable package), so it doesn't exist in R CMD check's built-package
  # copy. This file is only sourceable from a source checkout (devtools::test()).
  testthat::skip("data-raw/lib/train_lib.R not reachable (not in the built package -- run via devtools::test() instead)")
}
env <- new.env()
source(lib, local = env)

test_that("wp_params derives constraints from torp and validate_wp_spec enforces width", {
  skip_if_not_installed("torp")   # skip_if(!requireNamespace) on CI without torp
  p <- env$wp_params()
  expect_identical(p$eta, 0.025)
  X_bad <- matrix(0, 1, 15)
  X_ok <- matrix(0, 1, 18, dimnames = list(NULL, torp:::WP_MODEL_FEATURES))
  expect_error(env$validate_wp_spec(X_bad, p))               # the exact F1 shape
  expect_silent(env$validate_wp_spec(X_ok, p))
})

test_that("default_training_seasons excludes the in-progress season", {   # F4
  skip_if_not_installed("torp")
  # get_afl_season() returns double (lubridate::year()); coerce for expect_identical
  expect_identical(max(env$default_training_seasons()), as.integer(torp::get_afl_season() - 1L))
  expect_identical(min(env$default_training_seasons()), 2021L)
})

# -----------------------------------------------------------------------
# BUG 1 regression. Investigation finding: `na.action = na.pass` passed to
# `stats::model.matrix()` is actually INERT -- `na.action` is not a formal
# argument of `model.matrix.default()` (verified via
# `names(formals(stats:::model.matrix.default))`), so it's swallowed by
# `...` and model.matrix() falls back to `getOption("na.action")`
# (na.omit), which DROPS the NA row exactly like the deleted standalone
# trainers' implicit default did. Repro: `model.matrix(~.+0, data =
# data.frame(a=1:5, b=c(1,2,NA,4,5)), na.action = na.pass)` returns 4 rows,
# not 5 -- identical to na.action = na.omit.
#
# Consequence: fit_ep()/fit_wp() were NOT actually exposed --
# stopifnot(nrow(X) == nrow(vars)) already catches the row-drop today (a
# real assertion failure, not dead code). abort_on_feature_na() is added
# BEFORE model.matrix(), on the source dataframe, so (a) the abort message
# names the offending columns instead of failing an opaque nrow assertion,
# and (b) it stays correct if model.matrix()'s na-handling ever gets fixed
# to genuinely honor na.pass (which would make the nrow stopifnot
# permanently true and blind). score_wp_rows() had NO stopifnot backstop --
# that was the one actually-silent exposure (feeds the WP release gate via
# fit_wp_temporal_variant()); it gets the same guard.
#
# These tests MUST run before "insample EP source forces upload = FALSE"
# below (and anything after it) -- that test permanently reassigns
# env$fit_wp to a mock (plain `env$fit_wp <- ...`, not
# local_mocked_bindings, so nothing restores it at test_that() boundaries).
# -----------------------------------------------------------------------

test_that("model.matrix(na.action = na.pass) does not actually preserve NA rows (documents the investigation finding)", {
  df <- data.frame(a = 1:5, b = c(1, 2, NA, 4, 5))
  X <- stats::model.matrix(~ . + 0, data = df, na.action = na.pass)
  expect_identical(nrow(X), 4L)   # NOT 5L -- na.action is silently ignored here
})

test_that("abort_on_feature_na is silent when the feature dataframe has no NAs", {
  df <- data.frame(a = 1:3, b = 4:6)
  expect_silent(env$abort_on_feature_na(df, "EP"))
})

test_that("abort_on_feature_na aborts and names/counts every offending column", {
  df <- data.frame(a = c(1, 2, 3, 4), b = c(1, NA, 3, 4), c = c(1, 2, NA, NA))
  expect_error(env$abort_on_feature_na(df, "EP"), "EP features have NAs")
  expect_error(env$abort_on_feature_na(df, "EP"), "b: 1 NA row")
  expect_error(env$abort_on_feature_na(df, "EP"), "c: 2 NA rows")
})

test_that("fit_ep aborts loudly with a clear per-column message when a feature has NAs", {
  skip_if_not_installed("torp")
  n <- 20
  vars <- as.data.frame(matrix(0, n, length(torp:::EPV_MODEL_FEATURES)))
  names(vars) <- torp:::EPV_MODEL_FEATURES
  vars$period_seconds[3] <- NA_real_

  fake_epv <- vars
  fake_epv$label_ep <- rep(0:4, length.out = n)
  fake_epv$torp_match_id <- rep(1:4, each = 5)

  expect_error(env$fit_ep(fake_epv), "EP features have NAs")
  expect_error(env$fit_ep(fake_epv), "period_seconds: 1 NA row")
})

test_that("fit_wp aborts loudly with a clear per-column message when a feature has NAs", {
  skip_if_not_installed("torp")
  n <- 20
  vars <- as.data.frame(matrix(0, n, length(torp:::WP_MODEL_FEATURES)))
  names(vars) <- torp:::WP_MODEL_FEATURES
  vars$score_urgency[c(1, 5)] <- NA_real_

  fake_wp <- vars
  fake_wp$label_wp <- rep(c(0, 1), length.out = n)
  fake_wp$torp_match_id <- rep(1:4, each = 5)

  expect_error(env$fit_wp(fake_wp), "WP features have NAs")
  expect_error(env$fit_wp(fake_wp), "score_urgency: 2 NA rows")
})

test_that("score_wp_rows aborts loudly on an EP feature NA -- the path with no stopifnot backstop", {
  skip_if_not_installed("torp")
  n <- 10
  vars <- as.data.frame(matrix(0, n, length(torp:::EPV_MODEL_FEATURES)))
  names(vars) <- torp:::EPV_MODEL_FEATURES
  vars$home[2] <- NA_real_

  epv_rows <- vars
  epv_rows$match_id <- rep(1:2, each = 5)
  epv_rows$torp_match_id <- epv_rows$match_id
  epv_rows$points_diff <- 0
  epv_rows$est_match_elapsed <- 0
  epv_rows$label_wp <- rep(c(0, 1), 5)

  # ep_model/wp_model are never reached -- the abort fires before predict()
  expect_error(env$score_wp_rows(epv_rows, ep_model = NULL, wp_model = NULL),
              "EP \\(score_wp_rows\\) features have NAs")
})

test_that("insample EP source forces upload = FALSE", {
  skip_if_not_installed("torp")

  fake_epv <- data.frame(torp_match_id = rep(1:4, each = 5))

  # Mock the heavy pieces (network/data/xgboost) so this stays a fast unit
  # test of the upload guard itself, not an end-to-end training run.
  env$load_training_pbp <- function(seasons) fake_epv
  env$fit_wp <- function(model_data_wp, ...) {
    list(model = "MOCK_WP", optimal_nrounds = 1L, cv_logloss = 0.2,
        X = matrix(0, 1, 1), y = 0, folds = list(1))
  }

  testthat::local_mocked_bindings(
    add_epv_vars = function(df) df,
    .package = "torp"
  )
  testthat::local_mocked_bindings(
    clean_model_data_wp = function(df) df,
    .package = "torp"
  )

  publish_calls <- 0L
  testthat::local_mocked_bindings(
    build_model_meta = function(...) list(model = "wp"),
    stamp_model_meta = function(object, meta) object,
    publish_model_group = function(...) { publish_calls <<- publish_calls + 1L },
    .package = "torpmodels"
  )

  expect_message(
    result <- env$train_core_models(models = "wp", seasons = 2024L, upload = TRUE,
                                    wp_ep_source = "insample",
                                    output_dir = withr::local_tempdir()),
    "forces upload = FALSE"
  )
  expect_identical(publish_calls, 0L)   # publish never invoked
  expect_identical(result$wp$model, "wp")
})

# -----------------------------------------------------------------------
# torpverse/docs/plans/FABLE-RECAL-PLAN.md Step 1 -- WP recalibration + temporal slope gate
# -----------------------------------------------------------------------
# Pure-function tests below run FIRST and must stay ahead of the wiring
# tests further down: those mutate env$wp_gate_slope / env$fit_wp_calibration
# / env$validate_wp_temporal_slope / env$cv_wp_oos_preds directly (plain
# `env$x <- ` reassignment, not local_mocked_bindings, so nothing restores
# it at test_that() boundaries) -- run after them and these tests would be
# exercising a mock instead of the real implementation.

test_that("wp_gate_slope: all-rows cell is a plain non-dedup slope excluding draws", {
  set.seed(1)
  n <- 400
  x <- stats::qlogis(stats::runif(n, 0.05, 0.95))
  p_true <- stats::plogis(0.1 + 1.2 * x)
  y <- stats::rbinom(n, 1, p_true)
  preds <- stats::plogis(x)
  meta <- data.frame(period = 4L, points_diff = 0, est_match_elapsed = 0,
                     match_id = paste0("m", seq_len(n)))

  # inject draw rows -- must be excluded, not error
  y_with_draws <- c(y, 0.5, 0.5)
  preds_with_draws <- c(preds, 0.5, 0.5)
  meta_with_draws <- rbind(meta, meta[1:2, ])

  got <- env$wp_gate_slope(preds_with_draws, y_with_draws, meta_with_draws, cell = "all")
  expected <- unname(stats::coef(stats::glm(y ~ stats::qlogis(preds), family = stats::binomial()))[2])
  expect_equal(got, expected, tolerance = 1e-6)
})

test_that("wp_gate_slope: q4close cell filters to period 4 / |margin|<=12 and dedups by (match_id, bucket)", {
  meta <- data.frame(
    match_id = c("m1", "m1", "m2", "m3"),
    period = c(4, 4, 4, 1),          # m3 excluded: not Q4
    points_diff = c(5, 5, 20, 5),    # m2 excluded: |margin| > 12
    est_match_elapsed = c(3300, 3300, 3300, 3300)  # m1's two rows share a bucket
  )
  preds  <- c(0.9, 0.2, 0.5, 0.5)
  labels <- c(1,   0,   1,   0)

  # Only m1 survives the cell filter; its two rows collapse to the LAST one
  # via the dedup -- one row is too few for a GLM, so expect NA, not a
  # coefficient computed from both (undeduped) rows.
  got <- env$wp_gate_slope(preds, labels, meta, cell = "q4close")
  expect_true(is.na(got))
})

test_that("wp_gate_slope q4close: keeps the MID-BUCKET row per (match_id, bucket), not the last", {
  meta <- data.frame(
    match_id = c("m1", "m1", "m1", "m2", "m2", "m2"),
    period = 4, points_diff = 5,
    est_match_elapsed = rep(3300, 6)
  )
  preds  <- c(0.9, 0.25, 0.15, 0.1, 0.75, 0.85) # kept (mid, index 2): m1 -> 0.25, m2 -> 0.75
  labels <- c(1,   0,    1,    0,   1,    0)    # kept (mid, index 2): m1 -> 0,    m2 -> 1

  got <- env$wp_gate_slope(preds, labels, meta, cell = "q4close")
  expected <- unname(stats::coef(stats::glm(c(0, 1) ~ stats::qlogis(c(0.25, 0.75)),
                                            family = stats::binomial()))[2])
  expect_equal(got, expected, tolerance = 1e-6)
})

test_that("wp_gate_slope q4close excludes NA period/points_diff rows instead of phantom-injecting them (BUG 2)", {
  # m1 is the only genuine cell member. m2 has NA period, m3 has NA
  # points_diff -- under NA-unsafe `[` subsetting these produce a logical NA
  # that INJECTS an all-NA row per NA-flagged row rather than dropping it;
  # those phantom rows share match_id = NA and bucket = NA so dplyr's
  # group_by/dedup collapses them into one extra phantom group, inflating
  # the deduped n from 1 to 2. wp_cell_flag()'s NA -> FALSE guard must drop
  # m2/m3 entirely so n reflects only the real m1 row.
  meta <- data.frame(
    match_id = c("m1", "m2", "m3"),
    period = c(4, NA, 4),
    points_diff = c(5, 5, NA),
    est_match_elapsed = c(3300, 3300, 3300)
  )
  preds  <- c(0.9, 0.5, 0.5)
  labels <- c(1,   1,   0)

  det <- env$wp_gate_slope(preds, labels, meta, cell = "q4close", detail = TRUE)
  expect_identical(det$n, 1L)
  expect_true(is.na(det$slope))   # single real row -> degenerate, not an NA-row GLM fit
})

test_that("fit_wp_calibration recovers a known (a, b) and drops draw rows", {
  set.seed(42)
  n <- 3000
  x <- stats::qlogis(stats::runif(n, 0.02, 0.98))
  true_a <- -0.3; true_b <- 1.35
  y <- stats::rbinom(n, 1, stats::plogis(true_a + true_b * x))
  preds <- stats::plogis(x)   # so qlogis(preds) == x

  # draw rows that would corrupt a naive (non-filtering) fit
  y_all <- c(y, rep(0.5, 50))
  preds_all <- c(preds, rep(0.5, 50))

  fit <- env$fit_wp_calibration(preds_all, y_all)
  expect_true(is.finite(fit$a) && is.finite(fit$b) && fit$b > 0)
  expect_equal(fit$a, true_a, tolerance = 0.15)
  expect_equal(fit$b, true_b, tolerance = 0.15)
})

test_that("fit_wp_calibration's stopifnot(b > 0) rejects an inverted relationship", {
  set.seed(7)
  n <- 200
  x <- stats::qlogis(stats::runif(n, 0.05, 0.95))
  y <- stats::rbinom(n, 1, stats::plogis(-2 * x))   # inverted -> b < 0
  preds <- stats::plogis(x)
  expect_error(env$fit_wp_calibration(preds, y))
})

test_that("validate_wp_temporal_slope passes on well-calibrated data and aborts on a breach", {
  set.seed(11)
  n <- 3000
  meta <- data.frame(period = 4L, points_diff = sample(-10:10, n, replace = TRUE),
                     est_match_elapsed = sample(3000:3600, n, replace = TRUE),
                     match_id = paste0("m", seq_len(n)))   # every match_id unique -> dedup is a no-op
  x <- stats::qlogis(stats::runif(n, 0.05, 0.95))
  y <- stats::rbinom(n, 1, stats::plogis(x))   # slope 1 by construction
  preds <- stats::plogis(x)

  result <- env$validate_wp_temporal_slope(preds, y, meta, threshold = 0.10)
  expect_true(abs(result$slope_all - 1) <= 0.10)
  expect_true(abs(result$slope_q4close - 1) <= 0.10)

  # A badly flat calibration (b << 1, the exact defect this gate exists for)
  flat_preds <- stats::plogis(0.3 * x)
  expect_error(env$validate_wp_temporal_slope(flat_preds, y, meta, threshold = 0.10), "FAILED")
})

test_that("cv_wp_oos_preds returns a full-length OOS vector via per-fold refit (tiny xgboost fixture)", {
  skip_if_not_installed("xgboost")
  set.seed(3)
  n <- 60
  X <- matrix(rnorm(n * 2), ncol = 2, dimnames = list(NULL, c("a", "b")))
  y <- rbinom(n, 1, 0.5)
  folds <- list(1:20, 21:40, 41:60)
  params <- list(objective = "binary:logistic", eval_metric = "logloss")

  got <- env$cv_wp_oos_preds(X, y, folds, params, nrounds = 2)
  expect_length(got, n)
  expect_true(all(got >= 0 & got <= 1))
  expect_false(anyNA(got))
})

# --- D1 escalation: interaction form, apply helper, boundary jump ------

test_that("fit_wp_calibration global form returns a_q4c = 0, b_q4c = 0, form = 'global'", {
  set.seed(21)
  n <- 2000
  x <- stats::qlogis(stats::runif(n, 0.05, 0.95))
  y <- stats::rbinom(n, 1, stats::plogis(0.2 + 1.3 * x))
  fit <- env$fit_wp_calibration(stats::plogis(x), y)
  expect_identical(fit$form, "global")
  expect_identical(fit$a_q4c, 0)
  expect_identical(fit$b_q4c, 0)
  expect_equal(fit$b, 1.3, tolerance = 0.15)
})

test_that("fit_wp_calibration interaction form recovers known (a, b, a_q4c, b_q4c)", {
  set.seed(22)
  n <- 20000
  true_a <- -0.1; true_b <- 1.1; true_a_q4c <- 0.25; true_b_q4c <- 0.45
  x <- stats::qlogis(stats::runif(n, 0.02, 0.98))
  I <- rep(c(TRUE, FALSE), length.out = n)
  eta <- (true_a + true_a_q4c * I) + (true_b + true_b_q4c * I) * x
  y <- stats::rbinom(n, 1, stats::plogis(eta))

  # + draw rows that must be excluded, with NA-flag rows treated out-of-cell
  y_all <- c(y, rep(0.5, 40))
  p_all <- c(stats::plogis(x), rep(0.5, 40))
  I_all <- c(I, rep(NA, 40))

  fit <- env$fit_wp_calibration(p_all, y_all, is_q4close = I_all, form = "q4close_interaction")
  expect_identical(fit$form, "q4close_interaction")
  expect_lt(abs(fit$a - true_a), 0.08)
  expect_lt(abs(fit$b - true_b), 0.08)
  expect_lt(abs(fit$a_q4c - true_a_q4c), 0.10)
  expect_lt(abs(fit$b_q4c - true_b_q4c), 0.12)
})

test_that("fit_wp_calibration interaction form requires is_q4close and enforces in-cell monotonicity", {
  set.seed(23)
  n <- 400
  x <- stats::qlogis(stats::runif(n, 0.05, 0.95))
  y <- stats::rbinom(n, 1, stats::plogis(x))
  expect_error(
    env$fit_wp_calibration(stats::plogis(x), y, form = "q4close_interaction"),
    "is_q4close"
  )

  # In-cell inverted relationship (b + b_q4c < 0) must be rejected
  I <- rep(c(TRUE, FALSE), length.out = n)
  eta <- ifelse(I, -1.5 * x, 1.0 * x)
  y2 <- stats::rbinom(n, 1, stats::plogis(eta))
  expect_error(
    env$fit_wp_calibration(stats::plogis(x), y2, is_q4close = I, form = "q4close_interaction")
  )
})

test_that("apply_wp_calibration matches the closed-form formula on both cell sides", {
  calib <- list(a = 0.1, b = 1.2, a_q4c = 0.3, b_q4c = 0.25, form = "q4close_interaction")
  p <- c(0.2, 0.5, 0.8)

  got_in <- env$apply_wp_calibration(p, calib, rep(TRUE, 3))
  got_out <- env$apply_wp_calibration(p, calib, rep(FALSE, 3))

  expect_equal(got_in, stats::plogis((0.1 + 0.3) + (1.2 + 0.25) * stats::qlogis(p)))
  expect_equal(got_out, stats::plogis(0.1 + 1.2 * stats::qlogis(p)))
})

test_that("apply_wp_calibration tolerates missing interaction fields and NA flags (global fallback)", {
  old_style <- list(a = 0.05, b = 1.25)   # pre-escalation 2-param artifact
  p <- c(0.3, 0.6, 0.9)
  expected_global <- stats::plogis(0.05 + 1.25 * stats::qlogis(p))

  # missing a_q4c/b_q4c treated as 0 even with in-cell flags
  expect_equal(env$apply_wp_calibration(p, old_style, rep(TRUE, 3)), expected_global)
  # NULL is_q4close -> pure global
  expect_equal(env$apply_wp_calibration(p, old_style, NULL), expected_global)

  # NA flags -> out-of-cell (global arm), even on an interaction-form calib
  calib <- list(a = 0.05, b = 1.25, a_q4c = 0.4, b_q4c = 0.3, form = "q4close_interaction")
  got <- env$apply_wp_calibration(p, calib, c(NA, TRUE, NA))
  expect_equal(got[1], expected_global[1])
  expect_equal(got[3], expected_global[3])
  expect_equal(got[2], stats::plogis((0.05 + 0.4) + (1.25 + 0.3) * stats::qlogis(0.6)))
})

# --- Path B (FABLE-RECAL-PLAN.md §7): leverage_interaction_v1 form --

test_that("wp_leverage_weight ramps to 0 outside the time/margin window and ~1 deep in it", {
  # deep in the cell: 5 min remaining, 3-point margin
  expect_equal(env$wp_leverage_weight(5, 3), (1 - 5 / 20) * (1 - 3 / 18))
  # outside the time ramp (>= 20 min remaining) -> 0 regardless of margin
  expect_equal(env$wp_leverage_weight(20, 0), 0)
  expect_equal(env$wp_leverage_weight(25, 0), 0)
  # outside the margin cap (>= 18 points) -> 0 regardless of time
  expect_equal(env$wp_leverage_weight(0, 18), 0)
  expect_equal(env$wp_leverage_weight(0, 40), 0)
  # never negative, never above 1 (minutes_remaining is never negative in
  # production -- est_match_remaining is pmax(0L, ...) in clean_pbp.R)
  mr <- c(0, 10, 30, 100)
  pd <- c(-50, -18, 0, 18, 50)
  w <- env$wp_leverage_weight(rep(mr, each = length(pd)), rep(pd, length(mr)))
  expect_true(all(w >= 0 & w <= 1))
})

test_that("fit_wp_calibration leverage_interaction_v1 form recovers known (a, b, c)", {
  set.seed(31)
  n <- 20000
  true_a <- -0.05; true_b <- 1.0; true_c <- 0.7
  minutes_remaining <- stats::runif(n, 0, 80)
  points_diff <- stats::runif(n, -50, 50)
  w <- env$wp_leverage_weight(minutes_remaining, points_diff)
  x <- stats::qlogis(stats::runif(n, 0.02, 0.98))
  eta <- true_a + (true_b + true_c * w) * x
  y <- stats::rbinom(n, 1, stats::plogis(eta))
  preds <- stats::plogis(x)

  # + draw rows that must be excluded
  y_all <- c(y, rep(0.5, 60))
  p_all <- c(preds, rep(0.5, 60))
  w_all <- c(w, rep(0, 60))

  fit <- env$fit_wp_calibration(p_all, y_all, w = w_all, form = "leverage_interaction_v1")
  expect_identical(fit$form, "leverage_interaction_v1")
  expect_lt(abs(fit$a - true_a), 0.08)
  expect_lt(abs(fit$b - true_b), 0.08)
  expect_lt(abs(fit$c - true_c), 0.12)
  expect_identical(fit$a_q4c, 0)
  expect_identical(fit$b_q4c, 0)
})

test_that("fit_wp_calibration leverage_interaction_v1 form requires w and enforces monotonicity at w = 0/1", {
  set.seed(32)
  n <- 400
  x <- stats::qlogis(stats::runif(n, 0.05, 0.95))
  y <- stats::rbinom(n, 1, stats::plogis(x))
  expect_error(
    env$fit_wp_calibration(stats::plogis(x), y, form = "leverage_interaction_v1"),
    "w"
  )

  # b + c < 0 at w = 1 must be rejected (b > 0 but the w = 1 slope inverts)
  w <- rep(c(0, 1), length.out = n)
  eta <- ifelse(w == 1, -1.5 * x, 1.0 * x)
  y2 <- stats::rbinom(n, 1, stats::plogis(eta))
  expect_error(
    env$fit_wp_calibration(stats::plogis(x), y2, w = w, form = "leverage_interaction_v1")
  )
})

test_that("apply_wp_calibration leverage_interaction_v1 matches the closed-form formula and requires w", {
  calib <- list(a = 0.1, b = 1.0, c = 0.5, form = "leverage_interaction_v1")
  p <- c(0.2, 0.5, 0.8)
  w <- c(0, 0.4, 1)

  got <- env$apply_wp_calibration(p, calib, w = w)
  expect_equal(got, stats::plogis(0.1 + (1.0 + 0.5 * w) * stats::qlogis(p)))

  expect_error(
    env$apply_wp_calibration(p, calib),
    "w"
  )

  # missing/non-finite c treated as 0
  calib_no_c <- list(a = 0.1, b = 1.0, form = "leverage_interaction_v1")
  expect_equal(env$apply_wp_calibration(p, calib_no_c, w = w),
              stats::plogis(0.1 + 1.0 * stats::qlogis(p)))
})

test_that("wp_calibration_boundary_jump matches hand-computed values and is 0 for global form", {
  # a = 0, b = 1, a_q4c = 0.5, b_q4c = 0: in-cell = plogis(0.5 + qlogis(p)),
  # out-of-cell = p. At p = 0.5 the jump is plogis(0.5) - 0.5.
  calib <- list(a = 0, b = 1, a_q4c = 0.5, b_q4c = 0, form = "q4close_interaction")
  bj <- env$wp_calibration_boundary_jump(calib)
  grid <- seq(0.05, 0.95, by = 0.01)
  expected <- abs(stats::plogis(0.5 + stats::qlogis(grid)) - grid)
  expect_equal(bj$max_jump, max(expected))
  expect_equal(bj$jump_at_p50, stats::plogis(0.5) - 0.5)
  expect_equal(bj$max_at_p, grid[which.max(expected)])

  glob <- list(a = 0.2, b = 1.3, a_q4c = 0, b_q4c = 0, form = "global")
  expect_equal(env$wp_calibration_boundary_jump(glob)$max_jump, 0)
})

test_that("wp_cell_flag implements the exact cell with NA -> out-of-cell", {
  meta <- data.frame(period = c(4, 4, 4, 1, NA), points_diff = c(0, 12, -13, 5, 3))
  expect_identical(env$wp_cell_flag(meta), c(TRUE, TRUE, FALSE, FALSE, FALSE))
})

test_that("wp_gate_slope detail = TRUE returns slope/se/n consistent with the scalar form", {
  set.seed(24)
  n <- 500
  x <- stats::qlogis(stats::runif(n, 0.05, 0.95))
  y <- stats::rbinom(n, 1, stats::plogis(x))
  preds <- stats::plogis(x)
  meta <- data.frame(period = 4L, points_diff = 0, est_match_elapsed = 0,
                     match_id = paste0("m", seq_len(n)))

  scalar <- env$wp_gate_slope(preds, y, meta, cell = "q4close")
  det <- env$wp_gate_slope(preds, y, meta, cell = "q4close", detail = TRUE)
  expect_equal(det$slope, scalar)
  expect_true(is.finite(det$se) && det$se > 0)
  expect_equal(det$n, n)   # unique match_ids -> dedup is a no-op
})

test_that("validate_wp_temporal_slope reports SE on a thin (< 150 deduped obs) q4close cell", {
  set.seed(25)
  n <- 120   # thin cell
  x <- stats::qlogis(stats::runif(n, 0.1, 0.9))
  y <- stats::rbinom(n, 1, stats::plogis(x))
  preds <- stats::plogis(x)
  meta <- data.frame(period = 4L, points_diff = 0, est_match_elapsed = 0,
                     match_id = paste0("m", seq_len(n)))

  # slope on 120 obs is noisy; retry seeds until the gate passes so we test
  # the SUCCESS message's thin-cell branch deterministically
  slope <- env$wp_gate_slope(preds, y, meta, cell = "q4close")
  seed <- 25
  while (is.na(slope) || abs(slope - 1) > 0.10) {
    seed <- seed + 1
    set.seed(seed)
    y <- stats::rbinom(n, 1, stats::plogis(x))
    slope <- env$wp_gate_slope(preds, y, meta, cell = "q4close")
  }

  expect_message(
    result <- env$validate_wp_temporal_slope(preds, y, meta, threshold = 0.10),
    "THIN CELL"
  )
  expect_equal(result$n_q4close, n)
  expect_true(is.finite(result$se_q4close))
})

# --- Gate protocol v2 (FABLE-RECAL-PLAN.md §8): shared dedup helper, ---
# --- cross-fitted gating ------------------------------------------------

test_that("wp_dedup_observations dedups mid-bucket row per (match_id, bucket) uniformly across cells", {
  meta <- data.frame(
    match_id = c("m1", "m1", "m1", "m2", "m3"),
    period = c(4, 4, 4, 4, 1),          # m3 not Q4
    points_diff = c(5, 5, 5, 20, 5),    # m2's |margin| > 12
    est_match_elapsed = rep(3300, 5),   # m1's three rows share a bucket
    est_match_remaining = rep(100, 5)
  )
  preds <- c(0.9, 0.4, 0.2, 0.5, 0.5)
  labels <- c(1, 0, 1, 1, 0)

  # "all": no cell restriction before dedup -- m1's three rows collapse to the
  # MID-BUCKET row (index 2, pred = 0.4, label = 0), never the match-ending last row.
  got_all <- env$wp_dedup_observations(preds, labels, meta, cell = "all")
  expect_identical(nrow(got_all), 3L)
  expect_setequal(got_all$match_id, c("m1", "m2", "m3"))
  m1_row <- got_all[got_all$match_id == "m1", ]
  expect_equal(m1_row$pred, 0.4)
  expect_equal(m1_row$label_wp, 0)

  # "q4close": restricts to period == 4 & |margin| <= 12 BEFORE bucketing --
  # only m1 survives the cell filter, then dedups to its mid-bucket row.
  got_q4c <- env$wp_dedup_observations(preds, labels, meta, cell = "q4close")
  expect_identical(nrow(got_q4c), 1L)
  expect_identical(got_q4c$match_id, "m1")
  expect_equal(got_q4c$pred, 0.4)

  # "random" mode also returns exactly 1 row per bucket and is seed-reproducible
  got_r1 <- env$wp_dedup_observations(preds, labels, meta, cell = "all", sample = "random", seed = 7L)
  got_r2 <- env$wp_dedup_observations(preds, labels, meta, cell = "all", sample = "random", seed = 7L)
  expect_identical(nrow(got_r1), 3L)
  expect_equal(got_r1, got_r2)
})

test_that("wp_dedup_observations excludes draw rows (label 0.5) before bucketing/deduping", {
  meta <- data.frame(match_id = c("m1", "m2"), period = 4L, points_diff = 0,
                     est_match_elapsed = 0, est_match_remaining = 100)
  got <- env$wp_dedup_observations(c(0.5, 0.7), c(0.5, 1), meta, cell = "all")
  expect_identical(nrow(got), 1L)
  expect_identical(got$match_id, "m2")
})

test_that("wp_dedup_observations carries est_match_remaining through (NA when absent from meta_cols)", {
  meta_with <- data.frame(match_id = "m1", period = 4L, points_diff = 0,
                          est_match_elapsed = 0, est_match_remaining = 555)
  got_with <- env$wp_dedup_observations(0.5, 1, meta_with, cell = "all")
  expect_equal(got_with$est_match_remaining, 555)

  meta_without <- data.frame(match_id = "m1", period = 4L, points_diff = 0,
                             est_match_elapsed = 0)
  got_without <- env$wp_dedup_observations(0.5, 1, meta_without, cell = "all")
  expect_true(is.na(got_without$est_match_remaining))
})

test_that("fit_wp_calibration_deduped fits on the deduped set with zero_intercept = TRUE by default", {
  # Three rows sharing a (match_id, bucket) must collapse to one observation
  # before fitting -- a naive raw-row fit would see 3 rows for m1, the
  # deduped fit sees 1. Cross-check against manually deduping + fitting.
  meta <- data.frame(
    match_id = c("m1", "m1", "m1", "m2"),
    period = 4L, points_diff = 0,
    est_match_elapsed = c(0, 0, 0, 0),
    est_match_remaining = c(100, 100, 100, 100)
  )
  preds <- c(0.9, 0.3, 0.8, 0.6)
  labels <- c(1, 0, 1, 1)

  fit <- env$fit_wp_calibration_deduped(preds, labels, meta, form = "global")

  dd <- env$wp_dedup_observations(preds, labels, meta, cell = "all")
  expect_identical(nrow(dd), 2L)   # m1 deduped to its mid-bucket row + m2
  expected <- env$fit_wp_calibration(dd$pred, dd$label_wp, zero_intercept = TRUE)
  expect_equal(fit$a, 0)
  expect_equal(fit$a, expected$a)
  expect_equal(fit$b, expected$b)
})

test_that("wp_crossfit_calibrate genuinely scores each fold out-of-fold (never with its own fold's fit)", {
  set.seed(55)
  n <- 4000
  match_id <- paste0("m", seq_len(n))
  fold <- env$make_match_folds(match_id, k = 2L)   # same construction/seed wp_crossfit_calibrate uses internally

  # Give the two folds DIFFERENT true calibration slopes so calib_A and
  # calib_B are guaranteed to differ materially -- proves the predictions
  # were cross-applied, not just "some calibration was applied somewhere".
  x <- stats::qlogis(stats::runif(n, 0.05, 0.95))
  true_b <- ifelse(fold == 1L, 0.6, 1.8)
  y <- stats::rbinom(n, 1, stats::plogis(true_b * x))
  preds <- stats::plogis(x)

  meta <- data.frame(period = 1L, points_diff = 0, est_match_elapsed = 0,
                     est_match_remaining = 3000, match_id = match_id)
  temporal <- list(preds = preds, labels = y, meta_cols = meta)

  result <- env$wp_crossfit_calibrate(temporal, form = "global")

  expect_true(abs(result$calib_A$b - result$calib_B$b) > 0.3)   # folds' fits really differ

  idx_A <- which(result$fold == 1L)
  idx_B <- which(result$fold == 2L)

  # Fold A's rows must match applying calib_B (the OTHER fold's fit)...
  expect_equal(result$oof_preds[idx_A],
              env$apply_wp_calibration(temporal$preds[idx_A], result$calib_B))
  # ...and must NOT match applying calib_A (its OWN fold's fit).
  expect_false(isTRUE(all.equal(result$oof_preds[idx_A],
                                env$apply_wp_calibration(temporal$preds[idx_A], result$calib_A))))

  # Symmetric check for fold B.
  expect_equal(result$oof_preds[idx_B],
              env$apply_wp_calibration(temporal$preds[idx_B], result$calib_A))
  expect_false(isTRUE(all.equal(result$oof_preds[idx_B],
                                env$apply_wp_calibration(temporal$preds[idx_B], result$calib_B))))
})

# -----------------------------------------------------------------------
# train_core_models() WP-branch wiring (mocked -- network-free, no real
# xgboost training). Order matters within this block only insofar as each
# test fully re-mocks every env$ binding it touches, so leftover state from
# an earlier wiring test can't leak in.
# -----------------------------------------------------------------------

.fake_epv_for_wiring_tests <- function() {
  data.frame(
    torp_match_id = rep(1:4, each = 5), match_id = rep(1:4, each = 5),
    period = 4L, points_diff = 0, est_match_elapsed = 0, est_match_remaining = 600,
    label_wp = rep(c(0, 1), 10)
  )
}

test_that("calibrate = FALSE forces upload = FALSE and never runs the temporal variant", {
  skip_if_not_installed("torp")
  fake_epv <- .fake_epv_for_wiring_tests()

  env$load_training_pbp <- function(seasons) fake_epv
  env$fit_ep <- function(model_data_epv, ...) {
    list(model = "MOCK_EP", optimal_nrounds = 1L, cv_logloss = 0.1,
        X = matrix(0, nrow(model_data_epv), 1), y = rep(0, nrow(model_data_epv)),
        folds = list(seq_len(nrow(model_data_epv))))
  }
  env$cv_ep_oos_preds <- function(...) matrix(0.2, nrow(fake_epv), 5)
  env$build_wp_data <- function(model_data_epv, oos_ep_preds) model_data_epv
  env$fit_wp <- function(model_data_wp, ...) {
    list(model = "MOCK_WP", optimal_nrounds = 1L, cv_logloss = 0.2,
        X = matrix(0, nrow(model_data_wp), 1), y = rep(0, nrow(model_data_wp)),
        folds = list(seq_len(nrow(model_data_wp))))
  }
  temporal_called <- FALSE
  env$fit_wp_temporal_variant <- function(...) { temporal_called <<- TRUE; NULL }

  publish_calls <- 0L
  testthat::local_mocked_bindings(
    build_model_meta = function(model_name, ...) list(model = model_name),
    stamp_model_meta = function(object, meta) object,
    publish_model_group = function(...) { publish_calls <<- publish_calls + 1L },
    .package = "torpmodels"
  )

  expect_message(
    result <- env$train_core_models(models = "wp", seasons = 2021:2024, upload = TRUE,
                                    wp_ep_source = "cv", calibrate = FALSE,
                                    output_dir = withr::local_tempdir()),
    "forces upload = FALSE"
  )
  expect_false(temporal_called)
  expect_identical(publish_calls, 0L)
  expect_null(result$wp_calibration)
  expect_identical(result$wp$model, "wp")
})

test_that("calibrate = TRUE (default): fits + gates + saves wp_calibration.rds and publishes the pair", {
  skip_if_not_installed("torp")
  fake_epv <- .fake_epv_for_wiring_tests()

  env$load_training_pbp <- function(seasons) fake_epv
  env$fit_ep <- function(model_data_epv, ...) {
    list(model = "MOCK_EP", optimal_nrounds = 1L, cv_logloss = 0.1,
        X = matrix(0, nrow(model_data_epv), 1), y = rep(0, nrow(model_data_epv)),
        folds = list(seq_len(nrow(model_data_epv))))
  }
  env$cv_ep_oos_preds <- function(...) matrix(0.2, nrow(fake_epv), 5)
  env$build_wp_data <- function(model_data_epv, oos_ep_preds) model_data_epv
  env$fit_wp <- function(model_data_wp, ...) {
    list(model = "MOCK_WP", optimal_nrounds = 1L, cv_logloss = 0.2,
        X = matrix(0, nrow(model_data_wp), 1), y = rep(0, nrow(model_data_wp)),
        folds = list(seq_len(nrow(model_data_wp))))
  }

  fake_meta <- data.frame(period = 4L, points_diff = 0, est_match_elapsed = 0,
                          est_match_remaining = 600, match_id = 1:4)
  temporal_called_with <- NULL
  env$fit_wp_temporal_variant <- function(model_data_epv, gate_season, ...) {
    temporal_called_with <<- gate_season
    list(preds = rep(0.6, 4), labels = c(0, 1, 0, 1), meta_cols = fake_meta)
  }
  env$fit_wp_calibration <- function(preds, labels, is_q4close = NULL, w = NULL,
                                     form = c("global", "q4close_interaction", "leverage_interaction_v1"),
                                     zero_intercept = FALSE, ...) {
    form <- match.arg(form)
    if (form == "leverage_interaction_v1") {
      list(a = 0, b = 1.2, c = 0.3, form = "leverage_interaction_v1")
    } else {
      list(a = 0, b = 1.2, a_q4c = 0, b_q4c = 0, form = "global")
    }
  }
  env$wp_gate_slope <- function(preds, labels, meta_cols, cell, detail = FALSE) {
    if (detail) list(slope = 1.0, se = 0.05, n = 200) else 1.0
  }
  env$validate_wp_temporal_slope <- function(calibrated_preds, labels, meta_cols,
                                             threshold = 0.10, threshold_q4close = 0.25) {
    list(slope_all = 1.0, slope_q4close = 1.0, se_q4close = 0.05, n_q4close = 200)
  }
  env$cv_wp_oos_preds <- function(...) rep(0.5, 4)

  testthat::local_mocked_bindings(load_chains = function(...) data.frame(), .package = "torp")
  publish_groups <- character(0)
  testthat::local_mocked_bindings(
    build_model_meta = function(model_name, ...) list(model = model_name),
    stamp_model_meta = function(object, meta) { attr(object, "torp_meta") <- meta; object },
    publish_model_group = function(group, ...) { publish_groups <<- c(publish_groups, group) },
    .package = "torpmodels"
  )

  out_dir <- withr::local_tempdir()
  result <- env$train_core_models(models = "wp", seasons = 2021:2024, upload = TRUE,
                                  wp_ep_source = "cv", output_dir = out_dir)

  expect_identical(temporal_called_with, 2024L)
  expect_true(file.exists(file.path(out_dir, "wp_calibration.rds")))
  expect_true(file.exists(file.path(out_dir, "wp_model.rds")))
  expect_identical(publish_groups, "wp")
  expect_identical(result$wp_calibration$model, "wp_calibration")

  saved_calib <- readRDS(file.path(out_dir, "wp_calibration.rds"))
  expect_equal(saved_calib$a, 0)
  expect_equal(saved_calib$b, 1.2)
  expect_equal(saved_calib$c, 0.3)
  expect_equal(saved_calib$slope_after, 1.0)
  expect_identical(saved_calib$form, "leverage_interaction_v1")
  expect_identical(saved_calib$ramp_mins, 20)
  expect_identical(saved_calib$margin_cap, 18)
  expect_identical(saved_calib$cell, list(period = 4, margin_abs_max = 12))
  # cross-fit bookkeeping: 4 unique fake matches -> fold A + fold B = 2 + 2
  expect_identical(saved_calib$n_foldA_matches + saved_calib$n_foldB_matches, 4L)
  expect_true(is.finite(saved_calib$max_boundary_jump))
  expect_equal(saved_calib$max_boundary_jump, 0)   # leverage form: continuous, no boundary by construction
})

test_that("a score_wp_rows() abort inside the report-only in-progress-season diagnostic is caught, not propagated", {
  # score_wp_rows() now aborts loudly on a feature NA (abort_on_feature_na()).
  # That's correct for its gate-season caller in fit_wp_temporal_variant(),
  # but the in-progress-season check is explicitly "report-only, not
  # gated" -- an abort there must be caught and warned, not crash the run
  # after wp_calibration.rds is already saved and before wp_model.rds is.
  skip_if_not_installed("torp")
  fake_epv <- .fake_epv_for_wiring_tests()

  env$load_training_pbp <- function(seasons) fake_epv
  env$fit_ep <- function(model_data_epv, ...) {
    list(model = "MOCK_EP", optimal_nrounds = 1L, cv_logloss = 0.1,
        X = matrix(0, nrow(model_data_epv), 1), y = rep(0, nrow(model_data_epv)),
        folds = list(seq_len(nrow(model_data_epv))))
  }
  env$cv_ep_oos_preds <- function(...) matrix(0.2, nrow(fake_epv), 5)
  env$build_wp_data <- function(model_data_epv, oos_ep_preds) model_data_epv
  env$fit_wp <- function(model_data_wp, ...) {
    list(model = "MOCK_WP", optimal_nrounds = 1L, cv_logloss = 0.2,
        X = matrix(0, nrow(model_data_wp), 1), y = rep(0, nrow(model_data_wp)),
        folds = list(seq_len(nrow(model_data_wp))))
  }

  fake_meta <- data.frame(period = 4L, points_diff = 0, est_match_elapsed = 0,
                          est_match_remaining = 600, match_id = 1:4)
  env$fit_wp_temporal_variant <- function(...) {
    list(preds = rep(0.6, 4), labels = c(0, 1, 0, 1), meta_cols = fake_meta)
  }
  env$fit_wp_calibration <- function(preds, labels, is_q4close = NULL, w = NULL,
                                     form = c("global", "q4close_interaction", "leverage_interaction_v1"),
                                     zero_intercept = FALSE, ...) {
    form <- match.arg(form)
    if (form == "leverage_interaction_v1") {
      list(a = 0, b = 1.2, c = 0.3, form = "leverage_interaction_v1")
    } else {
      list(a = 0, b = 1.2, a_q4c = 0, b_q4c = 0, form = "global")
    }
  }
  env$wp_gate_slope <- function(preds, labels, meta_cols, cell, detail = FALSE) {
    if (detail) list(slope = 1.0, se = 0.05, n = 200) else 1.0
  }
  env$validate_wp_temporal_slope <- function(...) {
    list(slope_all = 1.0, slope_q4close = 1.0, se_q4close = 0.05, n_q4close = 200)
  }
  env$cv_wp_oos_preds <- function(...) rep(0.5, 4)
  # Simulates a real abort_on_feature_na() firing on live in-progress data.
  env$score_wp_rows <- function(...) cli::cli_abort("simulated abort_on_feature_na() firing")

  # Non-empty in-progress chains -> the diagnostic branch runs (not the
  # "no rows available yet" one) and hits the simulated abort.
  testthat::local_mocked_bindings(load_chains = function(...) data.frame(x = 1), .package = "torp")
  testthat::local_mocked_bindings(clean_pbp = function(df) df, .package = "torp")
  testthat::local_mocked_bindings(clean_model_data_epv = function(df) df, .package = "torp")
  testthat::local_mocked_bindings(
    build_model_meta = function(model_name, ...) list(model = model_name),
    stamp_model_meta = function(object, meta) { attr(object, "torp_meta") <- meta; object },
    publish_model_group = function(...) invisible(NULL),
    .package = "torpmodels"
  )

  out_dir <- withr::local_tempdir()
  expect_warning(
    result <- env$train_core_models(models = "wp", seasons = 2021:2024, upload = FALSE,
                                    wp_ep_source = "cv", output_dir = out_dir),
    "diagnostic failed"
  )
  # the run completed anyway -- both artifacts saved, not aborted mid-run
  expect_true(file.exists(file.path(out_dir, "wp_calibration.rds")))
  expect_true(file.exists(file.path(out_dir, "wp_model.rds")))
  expect_identical(result$wp_calibration$model, "wp_calibration")
  expect_identical(result$wp$model, "wp")
})

test_that("slope_gate = FALSE warns loudly but never calls validate_wp_temporal_slope", {
  skip_if_not_installed("torp")
  fake_epv <- .fake_epv_for_wiring_tests()

  env$load_training_pbp <- function(seasons) fake_epv
  env$fit_ep <- function(model_data_epv, ...) {
    list(model = "MOCK_EP", optimal_nrounds = 1L, cv_logloss = 0.1,
        X = matrix(0, nrow(model_data_epv), 1), y = rep(0, nrow(model_data_epv)),
        folds = list(seq_len(nrow(model_data_epv))))
  }
  env$cv_ep_oos_preds <- function(...) matrix(0.2, nrow(fake_epv), 5)
  env$build_wp_data <- function(model_data_epv, oos_ep_preds) model_data_epv
  env$fit_wp <- function(model_data_wp, ...) {
    list(model = "MOCK_WP", optimal_nrounds = 1L, cv_logloss = 0.2,
        X = matrix(0, nrow(model_data_wp), 1), y = rep(0, nrow(model_data_wp)),
        folds = list(seq_len(nrow(model_data_wp))))
  }
  fake_meta <- data.frame(period = 4L, points_diff = 0, est_match_elapsed = 0,
                          est_match_remaining = 600, match_id = 1:4)
  env$fit_wp_temporal_variant <- function(...) {
    list(preds = rep(0.6, 4), labels = c(0, 1, 0, 1), meta_cols = fake_meta)
  }
  leverage_fit_requested <- FALSE
  env$fit_wp_calibration <- function(preds, labels, is_q4close = NULL, w = NULL,
                                     form = c("global", "q4close_interaction", "leverage_interaction_v1"),
                                     zero_intercept = FALSE, ...) {
    form <- match.arg(form)
    if (form == "leverage_interaction_v1") {
      leverage_fit_requested <<- TRUE
      list(a = 0, b = 1.2, c = 0.3, form = "leverage_interaction_v1")
    } else {
      list(a = 0, b = 1.2, a_q4c = 0, b_q4c = 0, form = "global")
    }
  }
  # a slope that WOULD breach the 0.10 gate -- proves the gate never ran
  env$wp_gate_slope <- function(preds, labels, meta_cols, cell, detail = FALSE) {
    if (detail) list(slope = 1.35, se = 0.08, n = 200) else 1.35
  }
  env$validate_wp_temporal_slope <- function(...) stop("gate must not run when slope_gate = FALSE")
  env$cv_wp_oos_preds <- function(...) rep(0.5, 4)

  testthat::local_mocked_bindings(load_chains = function(...) data.frame(), .package = "torp")
  testthat::local_mocked_bindings(
    build_model_meta = function(model_name, ...) list(model = model_name),
    stamp_model_meta = function(object, meta) { attr(object, "torp_meta") <- meta; object },
    publish_model_group = function(...) invisible(NULL),
    .package = "torpmodels"
  )

  expect_message(
    result <- env$train_core_models(models = "wp", seasons = 2021:2024, upload = TRUE,
                                    wp_ep_source = "cv", slope_gate = FALSE,
                                    output_dir = withr::local_tempdir()),
    "slope_gate = FALSE"
  )
  expect_identical(result$wp_calibration$model, "wp_calibration")
  # Path B (§7): the leverage-interaction form is fit unconditionally (it IS
  # the shipped form, not a conditional escalation) regardless of slope_gate.
  expect_true(leverage_fit_requested)
})

test_that("END-TO-END Path B: global can't fix q4close without overcorrecting all-rows, leverage form ships and passes the cross-fit gate", {
  skip_if_not_installed("torp")

  # Fresh env: the wiring tests above permanently mock the shared env's
  # calibration functions; this test must exercise the REAL fit/gate math.
  env2 <- new.env()
  source(lib, local = env2)

  # Synthetic gate-season rows mirroring the REAL 2026-07-21 gate failure
  # (WP-SHARPNESS-RESULTS.md §7): a small Q4/close minority (~1/6 of rows,
  # like real data) is badly flat (true slope up to 2.2 deep in the cell),
  # the bulk is already well-calibrated (slope 1). A single global (a, b)
  # dominated by the majority either leaves the minority under-corrected or
  # overcorrects the majority to fix it -- the leverage-interaction form
  # (fit on the SAME rows via a continuous per-row w, not an average)
  # recovers the true row-level relationship regardless of the class
  # imbalance. Unique match_id per row keeps the q4close dedup a no-op.
  #
  # Determinism trick (unchanged from the retired escalation test, now
  # applied to the cross-fit protocol -- FABLE-RECAL-PLAN.md §8): the
  # cross-fit gate would be flaky if the two folds were independent
  # samples. So both folds get the IDENTICAL (minutes_remaining,
  # points_diff, x, y) pair multiset: reproduce the trainer's seed-stable
  # make_match_folds(k = 2) split up front and assign pair i to the i-th
  # match of each fold. Fold A and fold B are then statistically identical
  # replicas of each other, so cross-fitting between them recovers
  # (a, b, c) close to what a single fit on the full data would -- the gate
  # outcome becomes deterministic.
  set.seed(99)
  n_pairs <- 3000
  in_cell_pair <- rep(c(TRUE, rep(FALSE, 5)), length.out = n_pairs)   # ~1/6 in-cell

  minutes_remaining_pair <- ifelse(in_cell_pair,
                                   stats::runif(n_pairs, 0, 20),
                                   stats::runif(n_pairs, 20, 80))
  points_diff_pair <- ifelse(in_cell_pair,
                             stats::runif(n_pairs, -12, 12),
                             stats::runif(n_pairs, -40, 40))
  w_pair <- env2$wp_leverage_weight(minutes_remaining_pair, points_diff_pair)

  x_pair <- stats::qlogis(stats::runif(n_pairs, 0.03, 0.97))
  true_a <- 0; true_b <- 1.0; true_c <- 1.2
  eta_pair <- true_a + (true_b + true_c * w_pair) * x_pair
  y_pair <- stats::rbinom(n_pairs, 1, stats::plogis(eta_pair))

  match_ids <- paste0("m", seq_len(2 * n_pairs))
  half_pre <- env2$make_match_folds(match_ids, k = 2L)  # same seed/construction as the trainer
  pair_of_row <- integer(2 * n_pairs)
  pair_of_row[half_pre == 1L] <- seq_len(n_pairs)
  pair_of_row[half_pre == 2L] <- seq_len(n_pairs)

  preds <- stats::plogis(x_pair)[pair_of_row]
  labels <- y_pair[pair_of_row]
  minutes_remaining_full <- minutes_remaining_pair[pair_of_row]
  points_diff_full <- points_diff_pair[pair_of_row]
  est_match_remaining_full <- minutes_remaining_full * 60
  fake_meta <- data.frame(
    period = ifelse(in_cell_pair[pair_of_row], 4L, 1L),
    points_diff = points_diff_full,
    est_match_elapsed = 4800 - est_match_remaining_full,
    est_match_remaining = est_match_remaining_full,
    match_id = match_ids
  )

  fake_epv <- .fake_epv_for_wiring_tests()
  env2$load_training_pbp <- function(seasons) fake_epv
  env2$fit_ep <- function(model_data_epv, ...) {
    list(model = "MOCK_EP", optimal_nrounds = 1L, cv_logloss = 0.1,
        X = matrix(0, nrow(model_data_epv), 1), y = rep(0, nrow(model_data_epv)),
        folds = list(seq_len(nrow(model_data_epv))))
  }
  env2$cv_ep_oos_preds <- function(...) matrix(0.2, nrow(fake_epv), 5)
  env2$build_wp_data <- function(model_data_epv, oos_ep_preds) model_data_epv
  env2$fit_wp <- function(model_data_wp, ...) {
    list(model = "MOCK_WP", optimal_nrounds = 1L, cv_logloss = 0.2,
        X = matrix(0, nrow(model_data_wp), 1), y = rep(0, nrow(model_data_wp)),
        folds = list(seq_len(nrow(model_data_wp))))
  }
  env2$fit_wp_temporal_variant <- function(...) {
    list(preds = preds, labels = labels, meta_cols = fake_meta)
  }
  env2$cv_wp_oos_preds <- function(...) rep(0.5, nrow(fake_epv))

  testthat::local_mocked_bindings(load_chains = function(...) data.frame(), .package = "torp")
  testthat::local_mocked_bindings(
    build_model_meta = function(model_name, ...) list(model = model_name),
    stamp_model_meta = function(object, meta) { attr(object, "torp_meta") <- meta; object },
    publish_model_group = function(...) invisible(NULL),
    .package = "torpmodels"
  )

  out_dir <- withr::local_tempdir()
  expect_message(
    env2$train_core_models(models = "wp", seasons = 2021:2024, upload = FALSE,
                           wp_ep_source = "cv", output_dir = out_dir),
    "Per-fold leverage-interaction fits"
  )

  saved <- readRDS(file.path(out_dir, "wp_calibration.rds"))
  expect_identical(saved$form, "leverage_interaction_v1")
  expect_identical(saved$ramp_mins, 20)
  expect_identical(saved$margin_cap, 18)
  expect_true(saved$c > 0.5)                    # recovered a real leverage slope
  expect_true(abs(saved$b - 1) < 0.25)          # w = 0 (out-of-cell) arm stays ~identity
  # report-only record: the retired D1 global form's cross-fit pooled OOF
  # q4close slope was a breach -- exactly the defect Path B exists to fix.
  expect_true(abs(saved$slope_q4close_global - 1) > 0.10)
  # final: the shipped (leverage) form passes the cross-fit gate (§8: all
  # within 0.10, q4close within the widened 0.25)
  expect_true(abs(saved$slope_q4close_after - 1) <= 0.25)
  expect_true(abs(saved$slope_after - 1) <= 0.10)
  # cross-fit bookkeeping recorded
  expect_identical(saved$n_foldA_matches + saved$n_foldB_matches, length(unique(fake_meta$match_id)))
  # leverage form has no cell-boundary jump by construction (continuous weight)
  expect_equal(saved$max_boundary_jump, 0)
})

test_that("reset_formula_envs drops a fit-time frame from saved formulas and keeps predictions", {
  fit_in_frame <- function() {
    big <- runif(2e5)                       # stands in for the training pbp
    d <- data.frame(x = runif(200), z = factor(sample(letters[1:3], 200, TRUE)))
    d$y <- 2 * d$x + rnorm(200)
    m <- lm(y ~ x + z, data = d)
    attr(m, "torp_meta") <- list(model = "test")
    m
  }
  m <- fit_in_frame()
  m2 <- env$reset_formula_envs(m)
  expect_lt(length(serialize(m2, NULL)), length(serialize(m, NULL)) / 5)
  expect_identical(environment(m2$terms), globalenv())
  expect_identical(attr(m2, "torp_meta"), attr(m, "torp_meta"))
  expect_identical(class(m2), class(m))
  nd <- data.frame(x = c(0.1, 0.9), z = factor(c("a", "c"), levels = letters[1:3]))
  expect_identical(predict(m2, nd), predict(m, nd))
})

test_that("train_core_models('wp_structural') runs temporal gate, saves wp_structural_mdl.rds, and aborts on gate breach", {
  skip_if_not_installed("torp")
  env3 <- new.env()
  source(lib, local = env3)

  fake_epv <- data.frame(
    match_id = c(rep("CD_M20240140101", 4), rep("CD_M20250140101", 4)),
    season = c(rep(2024L, 4), rep(2025L, 4)),
    period = rep(4L, 8),
    points_diff = rep(0, 8),
    est_match_elapsed = rep(4200, 8),
    est_match_remaining = rep(600, 8),
    label_wp = rep(c(0, 1), 4),
    stringsAsFactors = FALSE
  )
  fake_pm <- data.frame(
    match_id = c("CD_M20240140101", "CD_M20250140101"),
    pred_margin = c(10, -5),
    stringsAsFactors = FALSE
  )
  fake_st_mdl <- structure(
    list(method = "brownian", par = c(b0 = 0.1, log_b1 = -0.3),
         use_possession = FALSE, cv_logloss = 0.41, n_rows = 8L, n_matches = 2L,
         type = "structural"),
    class = c("torp_wp_structural", "list")
  )

  env3$load_training_pbp <- function(seasons) fake_epv
  env3$load_wp_prematch_preds <- function(seasons) fake_pm
  env3$fit_wp_structural <- function(...) fake_st_mdl
  env3$fit_wp_structural_temporal_variant <- function(...) {
    list(
      preds = c(0.2, 0.8, 0.3, 0.7),
      preds_neutral = c(0.4, 0.6, 0.45, 0.55),
      labels = c(0, 1, 0, 1),
      meta_cols = fake_epv[5:8, c("period", "points_diff", "est_match_elapsed", "est_match_remaining", "match_id")],
      model = fake_st_mdl
    )
  }

  # (a) Gate passes -> saves wp_structural_mdl.rds and publishes group "wp_structural"
  env3$validate_wp_temporal_slope <- function(...) {
    list(slope_all = 1.02, slope_q4close = 1.15, se_q4close = 0.08, n_q4close = 200L)
  }
  pub_groups <- character(0)
  testthat::local_mocked_bindings(
    build_model_meta = function(model_name, ...) list(model = model_name),
    stamp_model_meta = function(object, meta) { attr(object, "torp_meta") <- meta; object },
    publish_model_group = function(group, ...) { pub_groups <<- c(pub_groups, group) },
    .package = "torpmodels"
  )

  out_dir <- withr::local_tempdir()
  res <- env3$train_core_models(
    models = "wp_structural", seasons = 2024:2025, upload = TRUE, output_dir = out_dir
  )
  expect_true(file.exists(file.path(out_dir, "wp_structural_mdl.rds")))
  expect_identical(pub_groups, "wp_structural")
  expect_identical(res$wp_structural$model, "wp_structural")
  saved_mdl <- readRDS(file.path(out_dir, "wp_structural_mdl.rds"))
  expect_s3_class(saved_mdl, "torp_wp_structural")

  # (b) Gate breach aborts BEFORE writing or publishing
  env3$validate_wp_temporal_slope <- function(...) cli::cli_abort("WP temporal slope gate FAILED")
  pub_groups <- character(0)
  out_dir_fail <- withr::local_tempdir()
  expect_error(
    env3$train_core_models(
      models = "wp_structural", seasons = 2024:2025, upload = TRUE, output_dir = out_dir_fail
    ),
    "FAILED"
  )
  expect_false(file.exists(file.path(out_dir_fail, "wp_structural_mdl.rds")))
  expect_length(pub_groups, 0L)
})
