# Changelog

## Unreleased

- Results print as exuber's R print methods print them: a header line with the settings of the call, then a table with one row per series, laid out and rounded as R's `print.data.frame()` does. This covers `radf()`, the critical values, `diagnostics()` and the test, dating and monitoring functions. Each function still returns its dataclass, so the fields work as before. Positions stay 0-based, so an alarm or a date prints one lower than in R. The monitors leave out R's `alarm_date` column, because pyexuber keeps no date index. `DatingPdcResult` gains an `n` field for its header. `summary()`, `datestamp()` and `rootstamp_episodes()` now return named dict subclasses (`RadfSummary`, `DatestampResult` and `RootstampEpisodes`). They index, iterate and compare as the plain dicts did, and they keep the settings that R prints in the header. `radf_tt()`, `radf_sign()` and `radf_sign_dm()` print under their own headers and without the panel row, as in R. For this, `RadfResult` gains the fields `test` and `kernel`.

- `datestamp()` on a `radf_tt()` result reported positions in the time-deformed sample as if they were rows of the original series. When volatility rises during the sample, the deformation packs the calm part into a few positions, so episodes appeared too early. `radf_tt()` now reports `badf` and `bsadf` at the last original row the deformed sample has reached (`NaN` until it fills the minimum window), and `datestamp()` and `augment_join()` read the boundary of `radf_tt_cv()` at the matching deformed position through the new `RadfResult.tt_key`. The scalar `adf`, `sadf` and `gsadf` are unchanged. Ports exuber's fix.
- `autoplot()` follows the plots of exuber 2.0.0. The statistic is near-black and the critical value a gray dashed line. Each dated episode is shaded red for an explosive rise and blue for an explosive fall, and inside it the statistic is drawn in that color wherever it is above the critical value, switching at the crossing itself. The test statistic is the same for a series and its mirror image, so the direction comes from the series: pass it as `data=`. Without it every episode is drawn as a rise. The new keyword `display` draws the statistic (`"statistic"`, the default), the series (`"series"`) or the series above its statistic (`"both"`). `shade` chooses bands (`"bands"`), the area above the critical value (`"exceedance"`) or no shading (`None`). `highlight`, `fill`, `fill_negative` and `min_duration` work as in R, and `labs` adds a title, subtitle, caption and axis labels. Each band runs between the two crossings of the critical value, so it ends where the colored statistic does. A pandas index of dates on `data` becomes the time axis.
- `autoplot_datestamp()` is new and ports exuber's plot of a `datestamp()` result: one row per series, with each episode drawn as a range (`style="range"`, the default, with its peak and its length), a bar (`"bar"`), a heatmap of how far the statistic is above its critical value (`"heatmap"`) or the grey bars of exuber 1.x (`"original"`). An episode still running at the end of the sample ends in an arrow, and `nonrejected=True` keeps a row for a series without an episode.
- `autoplot()` with sieve-bootstrap critical values (`radf_sb_cv()`) failed with an `AttributeError`, because it dated the panel through `datestamp()`, which has no panel case. Both plots now date the panel from the panel statistic and its critical value, and the episodes match those of R's `datestamp()`.
- `autoplot()` gains `col` and `col_negative`, the colors of the statistic above the critical value (and of the series over an episode) for a rise and a fall. They follow `fill` and `fill_negative` unless you set them. With `shade="exceedance"` the fill is the red of the colored statistic at an opacity of 0.8, as in exuber.
- `autoplot` and `autoplot_datestamp` are exported from `exuber`. Plotting needs matplotlib and pandas: `pip install pyexuber[plot]`.
- `datestamp()` with Monte Carlo critical values and `lag > 0` failed with a length mismatch: the curve is simulated without a lag, so it is `lag` rows longer than the BSADF/BADF sequence. It now drops the curve's first rows, which lines both up by position in the series, as R's `augment_join()` does. A curve shorter than the statistic raises a `ValueError`.
- `monitor_quantile(boundary="bootstrap")` implements Algorithm 1 of Wu, Shi and Wu (2025) for the whole QPWY or QPSY path. It resamples the centred first differences, cumulates them, recomputes the statistic path and takes the quantile of the path maxima. It corrects most of the oversizing of the asymptotic boundary away from the median. Each replicate costs a full statistic path, so QPSY is slow with the IRLS solver. The result has a new `boundary_type` field, and the asymptotic caveat warning now points to the bootstrap.
- `radf_recovery()` dates a series only when the GSADF of the reversed series exceeds its critical value, now returned by `radf_recovery_cv()` as `gsadf_cv`. The date-by-date boundary alone is crossed by about 29% of random walks at n = 100, and the gate brings the false-detection rate back to the nominal level. The new `min_duration` argument is the minimum duration of Phillips and Shi (eq. 5-6). With the default 0, `f_c` is biased late by short noise runs and the caveat warning is issued; `min_duration=psy_ds(n)` removes most of the bias. Ports exuber's change.
- `psy_ds(n, rule=2)` rounded the share `delta * log(n) / n` to an integer, so it returned 0 for every `n`. It now returns the share as a float. `rule=1` is unchanged.

## 0.1.0 (2026-10-05)

First PyPI release.

- `radf()` computes the recursive ADF, SADF, GSADF and BSADF statistics for
  univariate and panel data, using exubercore v0.3.1 (C++).
- `radf_crit()` returns precomputed Monte Carlo critical values from the
  shared exuber store (lags 0 to 4, n up to 4000) and caches them on disk.
- `radf_mc_cv` and `radf_mc_distr` simulate critical values and
  distributions locally, as do `radf_wb_cv` and `radf_wb_distr` for the
  Harvey, Leybourne, Sollis and Taylor (HLST) wild bootstrap.
- `datestamp()` reports the start, peak, end and duration of each explosive
  episode.
- `monitor(boundary="bootstrap")` uses the wild-bootstrap monitoring
  boundary of Phillips and Shi (2020), computed by `radf_wb_ps_cv()` on the
  training window.
- `dating_hlw(join=3)` applies the run-joining rule of Harvey, Leybourne and
  Whitehouse (HLW) to fragmented step-1 detections. It matches `dating_hlw()` in
  exuber.
- `sim_tree`, `sim_mar`, `sim_common`, `sim_coexplosive`, `sim_msbubble` and
  `sim_falsebubble` (in `exuber.sim`) complete the set of bubble DGPs added
  in 2026-08. Extra R attributes come back through `return_*` flags, and
  multi-series DGPs return 2-D arrays.
- `diagnostics()` and `summary()` give a reject or not-reject verdict for
  each series and a table of statistics against critical values. They are
  ported from R's `diagnostics()` and `summary()` for `radf_obj`, and we
  checked them against R's output.
- `tidy()` works on critical values and distributions (`RadfCv`,
  `RadfSbCv`, `RadfDistr`, `RadfSbDistr`), and `augment()` on critical
  values. `tidy_join()` and `augment_join()` follow R's row and column
  layout.
- `ssu_test(type="gssu", union=True)` and `cusum_test()` implement the GSSU,
  the UR/GUR union of rejections, and the CS, GCS, CSSQ and GCSSQ tests of
  Kurozumi and Nishi (2025). All use the critical values in Table I of the
  paper.
- `dating_knp(breaks=m)` implements the multi-bubble dynamic programme of
  Kejriwal, Nguyen and Perron (2025). It finds the exact global minimiser in
  O(m n^2) time.
- `monitor_quantile(type="qpsy")` adds the QPSY monitor of Wu, Shi and Wu
  (2025) next to QPWY. It uses the asymptotic boundary, which is oversized
  away from the median in small samples, and issues a `UserWarning` for
  QPSY to say so.
- `sim_psy1`, `sim_psy2`, `sim_ps1`, `sim_ps2`, `sim_blan`, `sim_evans` and
  `sim_div` simulate bubble DGPs.
- The package requires Python 3.10 or later. Wheels cover Linux x86_64,
  macOS 15 or later (arm64 and x86_64) and Windows x86_64. The source
  distribution builds against a system Armadillo.
