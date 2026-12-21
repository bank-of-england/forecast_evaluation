# Changelog

## [0.1.15](https://github.com/bank-of-england/forecast_evaluation/compare/v0.1.14...v0.1.15) (2026-12-21)


### Bug Fixes

* **plots:** separate OOS uncertainty series by metric and frequency ([213b0c6](https://github.com/bank-of-england/forecast_evaluation/commit/213b0c63fc406aee84cdaded8a7d99a7ed0d141b))
* **plots:** separate OOS uncertainty series by metric and frequency ([94ce8a4](https://github.com/bank-of-england/forecast_evaluation/commit/94ce8a4eccdfb0353f1178adf2f55b0f2f234126))
* **plots:** simplify OOS uncertainty legend labels ([6c2a2fb](https://github.com/bank-of-england/forecast_evaluation/commit/6c2a2fbbfe862c0e3869c585af35cdea74c32322))


### Documentation

* **notebook:** build walkthrough densities from out-of-sample errors ([25bdc80](https://github.com/bank-of-england/forecast_evaluation/commit/25bdc80b42f216bfc89750516c0b8be5ac6720f7))
* **notebook:** clarify OOS density construction ([232182c](https://github.com/bank-of-england/forecast_evaluation/commit/232182c95bedfd17ef870fa1803eab81cd96b1d2))

## [0.1.14](https://github.com/bank-of-england/forecast_evaluation/compare/v0.1.13...v0.1.14) (2026-12-16)


### Features

* **density:** add convert_to_percentage to plot_density_vintage ([1e67428](https://github.com/bank-of-england/forecast_evaluation/commit/1e6742881999efc15dc53658eedfba7a6998469b))
* **density:** add `crossing=` policy for crossed quantiles: `"rearrange"` (default, with a warning), `"error"` or `"ignore"` ([0ab5993](https://github.com/bank-of-england/forecast_evaluation/commit/0ab5993baa6de1a0dd077b12139d3313526b6972))
* **density:** add CRPS scoring and sharpness analysis ([dbaa50b](https://github.com/bank-of-england/forecast_evaluation/commit/dbaa50b171f181e960d09214fa355a8e301182c2))
* **density:** add evaluation plots and public API exports ([21de662](https://github.com/bank-of-england/forecast_evaluation/commit/21de6626ce1a199915effb42135597259a5006e2))
* **density:** add `ForecastDistributions.from_params()` for known-parameter densities; MPZ uses stored quantiles without parametric fitting ([ef5a88b](https://github.com/bank-of-england/forecast_evaluation/commit/ef5a88b1f468405acc2470e41c25d2769167ea9a))
* **density:** add k-based outturn selection and align vintage plotting with point forecasts ([0abcd63](https://github.com/bank-of-england/forecast_evaluation/commit/0abcd63a435a50a3338e52a4732b066339b16623))
* **density:** add MTP replication checks and evaluation examples ([475a457](https://github.com/bank-of-england/forecast_evaluation/commit/475a4577fa66970a9a2b40f5144d6a68991bfe4d))
* **density:** add normal, two-piece normal, skew-t and MPZ distribution families ([1da271a](https://github.com/bank-of-england/forecast_evaluation/commit/1da271abbfcfb2ef0c61cf39979c668e50329a22))
* **density:** add Normal, two-piece normal, skew-t and MPZ distribution families ([0f82d95](https://github.com/bank-of-england/forecast_evaluation/commit/0f82d950c90e2f51b23a84562dfda1b28241f116))
* **density:** add PIT, Knuppel and Mitchell-Weale calibration tests ([ff9ba45](https://github.com/bank-of-england/forecast_evaluation/commit/ff9ba45d4ec499432f61e5e2950cdefeeabca131))
* **density:** add quantile-weighted CRPS ([dbaa50b](https://github.com/bank-of-england/forecast_evaluation/commit/dbaa50b171f181e960d09214fa355a8e301182c2))
* **density:** add Rossi-Sekhposyan and GMM path tests ([35bb5d4](https://github.com/bank-of-england/forecast_evaluation/commit/35bb5d491a6a299b96af13bd5e39614526dde4ee))
* **density:** add `source_suffix` and `on_missing="raise"` to `to_point_forecast()`; preserve source names, accept numeric or string levels, keep repeated conversions idempotent and raise on conflicts ([4606c59](https://github.com/bank-of-england/forecast_evaluation/commit/4606c5956159b893b1f394aedd3199d98abc16a8))
* **density:** build density evaluation tables with `k` outturn selection, including `"latest"` ([ff9ba45](https://github.com/bank-of-england/forecast_evaluation/commit/ff9ba45d4ec499432f61e5e2950cdefeeabca131))
* **density:** convert Bank of England fan-chart parameters to two-piece normal densities ([0f82d95](https://github.com/bank-of-england/forecast_evaluation/commit/0f82d950c90e2f51b23a84562dfda1b28241f116))
* **density:** describe density forecasts in summary and guard point-only analyses ([daef3a0](https://github.com/bank-of-england/forecast_evaluation/commit/daef3a083d7a23f8fa75d1fb976897098fff20ab))
* **density:** export `create_sample_density_forecasts()` and `plot_density_vintage()` from the top-level package ([6f9b8bd](https://github.com/bank-of-england/forecast_evaluation/commit/6f9b8bdb57d67237b1be00eb039dc19b38ca4325))
* **density:** fit parametric densities to stored quantiles ([ef5a88b](https://github.com/bank-of-england/forecast_evaluation/commit/ef5a88b1f468405acc2470e41c25d2769167ea9a))
* **density:** make `quantiles` and `return_plot` keyword-only in `plot_density_vintage()`, defaulting to `(0.16, 0.5, 0.84)`; positional quantiles are deprecated and remain supported for one release ([6f9b8bd](https://github.com/bank-of-england/forecast_evaluation/commit/6f9b8bdb57d67237b1be00eb039dc19b38ca4325))
* **oos-error-density:** add add_density_from_oos_errors and DensityForecastData method ([0392509](https://github.com/bank-of-england/forecast_evaluation/commit/03925094e6b49d0df7dd468d25ae4e4dcf16084f))
* **oos-error-density:** add plot of uncertainty over time ([ea1183a](https://github.com/bank-of-england/forecast_evaluation/commit/ea1183a16868833dc9c320bc03c12f2d9ea0da20))
* **oos-error-density:** add real-time OOS error selection and spread estimators ([a025bdd](https://github.com/bank-of-england/forecast_evaluation/commit/a025bdd9f44ae127b14f7201dedb7f780d7b3773))


### Bug Fixes

* **ci:** adapt ecosystem update workflow for forecast_evaluation ([8039283](https://github.com/bank-of-england/forecast_evaluation/commit/803928379a5e4cb1660069056a5338be5f99dace))
* **dashboard:** build sidebar for density-only objects (A5) ([c2b5266](https://github.com/bank-of-england/forecast_evaluation/commit/c2b52668039f5cbcec107c2cab79821d507026dc))
* **dashboard:** show placeholders until point forecasts are available ([daef3a0](https://github.com/bank-of-england/forecast_evaluation/commit/daef3a083d7a23f8fa75d1fb976897098fff20ab))
* **data:** avoid duplicating supplied pop/yoy outturns ([72098dc](https://github.com/bank-of-england/forecast_evaluation/commit/72098dc45772d1df15513f19696345583cc4255e))
* **data:** warn when supplied pop/yoy outturns differ from derived values, except for aligned nowcast snapshots ([72098dc](https://github.com/bank-of-england/forecast_evaluation/commit/72098dc45772d1df15513f19696345583cc4255e))
* **density:** align constructor, IDs, and merge behavior ([03bf566](https://github.com/bank-of-england/forecast_evaluation/commit/03bf566292b3c45de1c7d39f4991933b665df7a6))
* **density:** attribute fit warnings to the caller ([8014a99](https://github.com/bank-of-england/forecast_evaluation/commit/8014a995ccfc4878f894113c2587072e28cd477a))
* **density:** default plot quantiles to None and make _repr_html_ consistent with __repr__ (A4, A6) ([163f890](https://github.com/bank-of-england/forecast_evaluation/commit/163f890769384e8779474b92b06e5f9375ba9b82))
* **density:** default Rossi-Sekhposyan and GMM tests to seed 42 ([9c65581](https://github.com/bank-of-england/forecast_evaluation/commit/9c6558186b580734a1bd99e85858aeeb0877a02d))
* **density:** drop negative forecast horizons with a warning ([03bf566](https://github.com/bank-of-england/forecast_evaluation/commit/03bf566292b3c45de1c7d39f4991933b665df7a6))
* **density:** filter outturns for density-only objects and warn on skipped custom filters ([e51d2c4](https://github.com/bank-of-england/forecast_evaluation/commit/e51d2c4985f2fb39c5ca77864b2c313e9cabee00))
* **density:** finalize sample generators, docs, and regression tests ([88f73bd](https://github.com/bank-of-england/forecast_evaluation/commit/88f73bd5d5f3a7a83c01bb3576f9170243408bfc))
* **density:** keep supplied density metrics unchanged and share validation with `ForecastData` ([186565b](https://github.com/bank-of-england/forecast_evaluation/commit/186565bdd042b1e30ce3ce0f17a6697cbdc8e086))
* **density:** make `clear_filter()` restore all stored views ([186565b](https://github.com/bank-of-england/forecast_evaluation/commit/186565bdd042b1e30ce3ce0f17a6697cbdc8e086))
* **density:** make to_point_forecast keep extra ids and pick quantile levels deterministically ([4606c59](https://github.com/bank-of-england/forecast_evaluation/commit/4606c5956159b893b1f394aedd3199d98abc16a8))
* **density:** restore state when adding or merging forecasts fails ([186565b](https://github.com/bank-of-england/forecast_evaluation/commit/186565bdd042b1e30ce3ce0f17a6697cbdc8e086))
* **density:** sample densities with a private rng and warn on clamped tails ([9a8e2e5](https://github.com/bank-of-england/forecast_evaluation/commit/9a8e2e57ba7e2ca1c79de4e569e1b762587f785a))
* **density:** sample from filtered densities and require two distinct quantiles; draws are independent, not joint paths ([9a8e2e5](https://github.com/bank-of-england/forecast_evaluation/commit/9a8e2e57ba7e2ca1c79de4e569e1b762587f785a))
* **density:** validate quantiles and handle crossings ([0ab5993](https://github.com/bank-of-england/forecast_evaluation/commit/0ab5993baa6de1a0dd077b12139d3313526b6972))
* **density:** warn on missing vintage-plot quantiles and use the nearest stored level; reject invalid or duplicate levels ([6f9b8bd](https://github.com/bank-of-england/forecast_evaluation/commit/6f9b8bdb57d67237b1be00eb039dc19b38ca4325))
* **density:** warn when merging density forecasts into plain `ForecastData` ([03bf566](https://github.com/bank-of-england/forecast_evaluation/commit/03bf566292b3c45de1c7d39f4991933b665df7a6))
* exclude quantile from density forecast identifiers ([9c53756](https://github.com/bank-of-england/forecast_evaluation/commit/9c537568891867e39fc4e0ffafa471ea0b962443))
* remove duplicate entries from package ([5f83477](https://github.com/bank-of-england/forecast_evaluation/commit/5f8347795e7ae9c5cfe920cb04ecf6ddb074d350))
* require compatible statsmodels version ([430f61f](https://github.com/bank-of-england/forecast_evaluation/commit/430f61fec7b00bf17d3d00fb1762b15716e69bdc))


### Documentation

* **changelog:** update changelog ([17e4c5a](https://github.com/bank-of-england/forecast_evaluation/commit/17e4c5ae0267c474b1d758a64109b590fdd5b078))
* **contributing:** document protected branches, Conventional Commits and the release process ([a209b08](https://github.com/bank-of-england/forecast_evaluation/commit/a209b080ff4cccf707aa89c094ee2fc6ebe23fc8))
* **density:** document density forecast interpretation and evaluation methodology ([475a457](https://github.com/bank-of-england/forecast_evaluation/commit/475a4577fa66970a9a2b40f5144d6a68991bfe4d))
* **gitignore:** update .gitignore ([465be9d](https://github.com/bank-of-england/forecast_evaluation/commit/465be9d5936d7ec94ac76fae9a91563533f8ce03))
* **gitignore:** update .gitignore ([ee3938e](https://github.com/bank-of-england/forecast_evaluation/commit/ee3938ed2c3dea11d2cf52bd57ccbce58e423fad))
* **gitignore:** update .gitignore ([6f9b8bd](https://github.com/bank-of-england/forecast_evaluation/commit/6f9b8bdb57d67237b1be00eb039dc19b38ca4325))
* **gitignore:** update .gitignore ([73bb7cb](https://github.com/bank-of-england/forecast_evaluation/commit/73bb7cb90667bd1aa7fe7408fa892bbe3d86b22d))
* **gitignore:** update .gitignore ([006be34](https://github.com/bank-of-england/forecast_evaluation/commit/006be346cdfcb5698d537546b06300f861c565bb))
* **notebook:** add density dashboard to example notebook ([181bc7b](https://github.com/bank-of-england/forecast_evaluation/commit/181bc7b43689ae654ae8aff74c11d8e6745d926b))
* **notebook:** add density filtering, plotting and sampling examples ([a4741de](https://github.com/bank-of-england/forecast_evaluation/commit/a4741de0147ed7ce576e435d181fdf731660886b))
* **notebook:** add density fitting and calibration examples ([1d5aea3](https://github.com/bank-of-england/forecast_evaluation/commit/1d5aea3f6f698e87384f2e8ab45d152817e43ee0))
* **notebook:** add density forecast data to example notebook ([e427d68](https://github.com/bank-of-england/forecast_evaluation/commit/e427d686f1f6ec939922247fa1534958832774fd))
* **notebook:** add density sharpness, scoring and table examples ([9342b98](https://github.com/bank-of-england/forecast_evaluation/commit/9342b9856c57346285f3a6ab1744455920385ea4))
* **oos-error-density:** add usage example and methodology ([abe6416](https://github.com/bank-of-england/forecast_evaluation/commit/abe6416f8db69104c575b5da6a163a7d1ac00af7))
* **oos-error-density:** tweak order of example notebook to better structure density functionalities ([957c7dc](https://github.com/bank-of-england/forecast_evaluation/commit/957c7dcb0792f9ebf0799a074104ca281bbfa954))
* update .gitignore ([efcd82c](https://github.com/bank-of-england/forecast_evaluation/commit/efcd82c38548cd9fb24b02f7a5c95f28907b1e81))
* update .gitignore ([12eeba4](https://github.com/bank-of-england/forecast_evaluation/commit/12eeba47b45483fe67749cbb6e053d5e0e56fd27))


### Miscellaneous Chores

* **tooling:** add local Ruff, pytest and doctest pre-commit hooks ([d68d9bc](https://github.com/bank-of-england/forecast_evaluation/commit/d68d9bca07f5ac38e54636c8da643560d36cf6e1))


### Tests

* **density:** add shared density fixtures ([07ef93b](https://github.com/bank-of-england/forecast_evaluation/commit/07ef93b8349523314df7ea3c8e45ba88b2d226b3))
* **density:** snapshot numerical baseline ([159e0e5](https://github.com/bank-of-england/forecast_evaluation/commit/159e0e532071c372952a29e7ee8ba5131b659858))


### Continuous Integration

* add package-quality and OPERA ecosystem checks ([603d45c](https://github.com/bank-of-england/forecast_evaluation/commit/603d45cc4f5a45af87704531e96eea6a12587811))
* align release automation with OPERA: Conventional Commit checks, branch coverage, Release Please on `main`, and independent PyPI and Pages workflows ([a209b08](https://github.com/bank-of-england/forecast_evaluation/commit/a209b080ff4cccf707aa89c094ee2fc6ebe23fc8))
* open opera-eco dependency-pin and generated-API pull requests only once the release is on PyPI ([9d86484](https://github.com/bank-of-england/forecast_evaluation/commit/9d86484a79ef1dd0b4a6112467493bfba191aa87))

## 0.1.13
### Added
- New `NowcastData` class to handle intra-period vintages.

### Adjustments
- Specify metric in `add_fer_outturns` to be 'levels'.
- Redefined `forecast_horizon` as "forecast target period" minus "last target observation used for forecasting" minus 1. Analyses now group and report on `horizon`, currently set to the calendar distance `target_minus_vintage`. `forecast_horizon` sets the HAC bandwidth, reported in the new `hac_maxlags`.

## 0.1.12
### Adjustments
- Moved `pyarrow` back to required dependencies as it's required when initiating the `ForecastData` class with `load_fer=True`.

## 0.1.11
### Added
- `max_lag` argument (1 or 2, default 2) on `add_benchmarks`, `add_ar_p_forecasts`, and `build_ar_p_model` to control the maximum AR order considered during BIC lag selection.

### Adjustments
- For the AR model, when `max_lag=1`, the BIC lag-selection loop is skipped and `optimal_lag` is set directly to 1, avoiding a redundant model fit per vintage.
- Moved pyarray and Ipython to dev deps.

## 0.1.10
### Adjustments
- **Bugfix** in `add_ar_p_forecasts` where the AR(2) forecasts were forecasting with the coefficients the wrong way around.
- fer_forecasts.parquet updated with the bugfix with the AR(2) forecasts.

## [0.1.9] - 2026-06-04 
### Added
- `first_forecast_horizon` argument on `ForecastData` and `add_forecasts`; accepts an int or a dict mapping variable names to per-variable thresholds (variables not in the dict default to 0). Computed from the data if not given. Allows backtesting and forecasting in addition to "nowcasting".
- `publication_lag` argument on `create_pseudo_vintages`; the method now also works on outturns without vintages.
- Individual scale per edge in the radar plot.

### Adjustments
- Validation errors raised by `add_forecasts` / `add_outturns` are now reported as a single human-readable message that lists every offending column with example values and row indices, instead of a raw pandera traceback.
- `add_forecasts` / `add_outturns` now emit a `UserWarning` when the `metric` column is missing and is auto-filled with the default (`"levels"` unless overridden via the `metric=` argument).
- `add_forecasts` / `add_outturns` now copy the input DataFrame upfront and never modify it in place.
- The `frequency=` keyword argument of plot and analysis methods (e.g. `plot_accuracy`, `plot_hedgehog`, `weak_efficiency`, `blanchard_leigh_horizon_analysis`, ...) is now optional and inferred from the `ForecastData` instance. Passing it explicitly is deprecated and emits a `DeprecationWarning`. (This refers to the function argument, not the `frequency` column of the input data, which is still required.)
- `consistent_date_range` now enforces consistency across vintages **and** target dates (previously only across one axis).

### Fixed
- Removed hardcoded quarterly frequency in some of the dashboard tabs.
- Fixed type hints and docstrings across the codebase.

## [0.1.8] - 2026-05-08
- Added forecast error correlation analysis and plots.

## [0.1.7] - 2026-05-07
### Fixed
- Clean the `unique_id` when using multi id cols.

## [0.1.6] - 2026-04-27
### Added
- Added plotting methods directly to `ForecastData` via `PlottingMixin`: `plot_hedgehog()`, `plot_forecast_errors()`, `plot_forecast_errors_by_horizon()`, `plot_forecast_error_density()`, `plot_outturn_revisions()`, `plot_outturns()`, `plot_average_revision_by_period()`, `plot_vintage()`, `plot_errors_across_time()`
- Added `outturn_revisions` argument to `ForecastData` to support forecast evaluation without outturn vintages. Users don't need to provide the "vintage_date" or "forecast_horizon" columns in their outturns if the argument is False. 

### Adjustments
- Made `frequency` argument optional (default `None`) and inferred from the data in: `plot_hedgehog()`, `build_ar_p_model`, `build_random_walk_model`, `plot_density_vintage`, `plot_vintage`, `plot_radar`, `plot_accuracy`, `strong_efficiency_analysis`, `revision_predictability_analysis`, `blanchard_leigh_horizon_analysis`, `plot_accuracy`

## [0.1.5] - 2026-04-14
### Added
- Radar charts

## [0.1.4] - 2026-04-08
### Fixed
- Fixed duplicate level rows when both pop and yoy forecasts present with `compute_levels=True`
- Fixed insufficient outturn history window for YoY transformations (now frequency-aware)
- Fixed multi-frequency outturn duplication in `prepare_outturns`
- Fixed hedgehog chart not displaying single-horizon forecasts

### Added
- Enhanced data validation and diagnostics
- Improved duplicate detection logic to compare against raw input only

## [0.1.3] - 
- Added option to plot multiple sources in `plot_forecast_errors_by_horizon()`
- Added optional argument `convert_to_percentage` to `plot_vintage()`, similar to other plotting functions

## [0.1.2] - 2026-03-19
- Added `construct_pseudo_vintages()` method to `ForecastData`
- Added `add_benchmark()` method to `ForecastData` for computing benchmark forecasts, with a progress bar
- Added `compute_levels` argument to forecast transformation methods; existing pop and yoy columns are no longer overwritten
- Optimised merging inside `build_main_table` function

## [0.1.1] - 2026-02-26
- Updated documentation.
- Fixed legend issue with rolling plots when showing only one horizon.
- Added filtering of outturns in the filtering methods.
- Removed method-chaining with filter() and merge() methods.

## [0.1.0] - 2026-01-22
- Initial release.
