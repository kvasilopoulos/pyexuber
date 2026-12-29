# Changelog

## Unreleased

### Changes that can break existing code

- `radf_sb_cv()`, `radf_sb_distr()` and `datestamp()` have new arguments for the points where they depart from the paper. The defaults give the same results as before, and print a note on stderr the first time they are used in a session. `radf_sb_cv(extra_lag=0, center=False)` is the bootstrap of Pavlidis et al. (2016), `drift=False` leaves the drift of the data out of the bootstrap series as Pedersen & Schuette (2020) do, and `datestamp(require_rejection=False, min_duration=psy_ds(n))` is the dating rule of Phillips, Shi & Yu (2015). The docstrings give the reasons and the numbers.
- `monitor_lbi()` now uses the rule of Breitung & Diegel (2025) for real-time monitoring (their Section 4.2) by default: weights with `c_bar=2.1` and a boundary proportional to the weights. The default used to be flat weights with a constant boundary, which is still available with `c_bar=0`. With a bubble that starts 30 periods into the monitoring window, 13.1% of series have an alarm in its first 20 periods, against 8.7% before, and the share of false alarms is about the same (4.2% and 4.7%). A new argument `boundary` selects `"weighted"` or `"constant"`. A call with another positive `c_bar` now needs `boundary="constant"`. The authors publish the critical value of the weighted boundary at the 5% level only, and we simulated those of the other levels.
- `datestamp(option="svadf")` now uses the coefficient statistic of Sarkar & Wells (2026), for which they set the thresholds. It used to compare the t-statistic `badf` with them. The search for the collapse starts `log(n)` periods after the origination, as in the paper. The lags of `radf()` no longer enter the statistic. The default `min_duration` of this option, also in `autoplot_datestamp()`, is now `psy_ds(n)`, about `log(n)` periods, instead of 0, because without a minimum duration 38% of random walks of 100 observations get an episode, against 12% with it. Use `min_duration=0` to see shorter episodes. The dates can change: at the same minimum duration the new statistic finds a few more weak bubbles, and it also dates more random walks by chance (12% against 8% at n = 100). `RadfResult` has a new field `data` with the series, which this option needs.
- `radf_mc_cv()`, `radf_wb_cv()`, `radf_wb_ps_cv()`, `radf_sb_cv()` and their `_distr()` versions run their replications in exubercore v0.4.0 (C++) on every hardware thread, the same code that exuber calls. A given `seed` therefore gives different draws than in 0.2.0. It still reproduces the results across runs, and the number of threads does not change them. At n = 100 with 2,000 replications on 8 threads, exuber's versions of these functions became 5 to 14 times faster with the same change. For the same integer seed passed to exubercore, exuber and pyexuber now return the same numbers.

- `radf_tt_cv()`, `radf_sign_cv()`, `radf_sign_dm_cv()` and `radf_recovery_cv()` also run their replications in exubercore (v0.5.0), on every hardware thread, and `radf_tt()`, `radf_sign()` and `radf_sign_dm()` compute their statistic with exubercore's `radf_gls()`. A given `seed` gives different draws than before. The numpy version built the whole grid of window starts and ends as n x n arrays for every replication; in exuber the same change cut `radf_sign_cv()` at n = 800 from 5.8 minutes to 4.2 s on 8 threads.
- `radf_recovery_cv()` runs the forward Monte Carlo loop of `radf_mc_cv()`. Its docstring said the reverse-regression statistic has a different null distribution. It has the same one: a reversed random walk is a random walk plus a constant, which the intercept of every window regression removes.
- `radf_sbz_cv()`, `radf_sbz_union()`, `radf_common_cv()`, `quantile_test()` and the asymptotic boundary of `monitor_quantile()` run their simulations in exubercore v0.6.0 (C++) on every hardware thread, and `radf_sbz()` computes its WLS statistic with exubercore's `radf_wls()`. A given `seed` gives different draws than before. exuber 2.1.0 makes the same change and compares each distribution with the code it replaces by a Kolmogorov–Smirnov test. In Docker on 8 threads at n = 400 with the default settings, `radf_common_cv()` takes 0.75 s instead of 5.1 s and `quantile_test()` 0.02 s instead of 0.6 s.
- `monitor_quantile()` and `quantile_test()` compute their quantile-regression statistic in exubercore v0.7.0 (C++), the same code as exuber 2.1.0, and the bootstrap boundary of `monitor_quantile()` runs its replicates there on every hardware thread. The statistic now agrees with R's to rounding wherever the quantile regression has a unique solution. The IRLS solver of this package approximated the exact fit, and it is gone. In Docker on 8 threads, `monitor_quantile(type="qpsy")` at n = 400 takes 0.5 s instead of 521 s with pyexuber 0.2.0, and 19 bootstrap replicates of QPSY at n = 100 take 0.07 s instead of 238 s (medians). A given `seed` gives different bootstrap draws than before.

### New features

- `radf_kp()` has a new argument `intercept`, and two new functions complete the kernel-purged test of Harvey, Leybourne, Taylor & Zu (2024), as in exuber. `radf_kp(intercept=False)` is their statistic without an intercept, PSY*_sigma, and agrees with exuber's to 1e-8. `radf_kp_cv()` gives Monte Carlo critical values for either version, those of `radf_mc_cv()` with an intercept. `radf_kp_union()` computes the union of the two statistics that the authors recommend, with critical values simulated from purged random walks as in their Table I. With their settings at T = 200 the 5% critical value of the union ranges from 3.739 to 3.856 over five seeds, against 3.804 in the table. The default is still `intercept=True`, so results do not change.
- `monitor_cusum()` has a new argument `drift` for a series whose null model is a random walk with drift, as exuber's `monitor_cusum()` does. With `drift=True` the statistic cumulates the recursive residuals of the first differences and divides by their standard deviation around the mean, as Homm & Breitung (2012) propose, and `boundary="finite"` uses the constants of part ii of their Table 8. A linear trend then leaves the statistic unchanged. In exuber's simulations with 50 training and 150 monitoring periods and the finite constants at the 5% level, 5.3% of random walks raise a false alarm whatever their drift, while the default statistic raises one for 29.0% of walks with a drift of 0.1 and 95.7% with a drift of 0.3. The default is `drift=False`, so results do not change. The option is available for `type="standard"` only.
- `rootstamp()` and `rootstamp_episodes()` have a new argument `intercept`, as exuber's `rootstamp()` does. With `intercept=True` the regression has an intercept, as Guo, Sun & Wang (2019) recommend, and the interval keeps its level when the episode has a drift. In exuber's rerun of their Table 1 (100 observations, 5% level), the test of the true root rejects in 5.3% to 5.7% of samples with an intercept, and without one in 5.5% of samples with no drift and up to 97.1% with a drift of one. The default is still `intercept=False`. `RootstampEst` has new fields `mu`, the fitted intercept, and `intercept`. `type="cauchy"` needs `intercept=False`.

### Bug fixes

- `monitor_cusum(type="kernel")` now estimates the spot variance as Astill et al. (2023) do, as exuber's does. The kernel gives no weight to the current difference (their Assumption 3), and the bandwidth is chosen at each date by cross-validation over the last `h` differences (their eq. 9, with `h=20` as they recommend). It used to be fixed at `h=20` and to include the current difference. In exuber's simulations on the design of the paper the false-alarm rate by the 22nd monitoring period is now 9.2%, where the authors report 10%, against 6.4% for the old estimator and 2.1% for it when the volatility falls. The training window must now have at least `2 * h` observations, and the function raises an error otherwise.
- `sim_psy1()` and `sim_psy2()` round the bubble dates down to whole observations, as exuber does. The collapse used to happen only at `t == tf + 1`, so a fractional end date gave no collapse, and after its peak the series went on as a random walk. With the default dates this affected 95% of sample sizes from 50 to 400 for `sim_psy1()` and 90% for `sim_psy2()`, such as `sim_psy1(150)`, whose bubble ended at 82.5. `sim_common()` and `sim_coexplosive()` build on `sim_psy1()` and are fixed with it. Seeded series change when a date is fractional.
- The lag chosen with `type="aic"` or `type="bic"` in `radf_wb_ps_cv()` and `radf_sb_cv()` no longer depends on the units of the series. Each candidate lag used to be fitted on its own sample, one observation shorter per lag, so the criteria compared fits of different lengths. For 60 random walks of 120 observations and a maximum of 8 lags, BIC chose lag 8 every time once the series were multiplied by 1000, and lag 0 every time once they were divided by 1000. Every lag is now fitted on the last `n - 1 - max_lag` observations, as in exuber. Selected lags, and with them the critical values, can change.
- `monitor(boundary="fluc")` now applies the rule of Homm & Breitung (2012). An alarm is raised when the statistic exceeds `sqrt(b + log(t / T*))`, where `b` is the constant of their Table 7. The function used to compare the statistic with `b` itself, 4.50 at 95% for a training window of 100 and a sample of 200, where the paper's boundary runs from 2.12 to 2.28. The statistic is now the Dickey–Fuller t-statistic without an intercept, for which the table was simulated. In simulated random walks the false-alarm rate at the nominal 5% level is between 5.2% and 6.3%, up from 0.0%, and bubbles are detected more often. For this boundary, `boundary` is now an array with one value per monitoring date, and `stat` covers the monitoring dates only, as with `s0 > 0`.
- The extension builds against exubercore v0.5.2. Its `radf()` no longer calls LAPACK to invert the cross-product matrix of a window, and its C++ code keeps every floating-point operation separately rounded. On Windows, `radf_wb_ps_cv()` and `radf_sb_cv()` with lags failed with "matrix is singular" because vcpkg's OpenBLAS is not safe to call from several threads at once. On Linux builds that target x86-64-v3, such as Ubuntu 26.04's amd64v3 packages, the last digit of a result could depend on the number of threads.
- `radf_sb_cv()` and `radf_sb_distr()` again include the intercept of the sieve regression in the bootstrap process, as exuber 2.1.0 does. Version 0.2.0 left it out, which made the panel test oversized: in exuber's checks, the panel GSADF test at the 5% level rejected 10%, 17% and 24% of panels of 2, 5 and 10 driftless random walks (n = 100), and 41%, 69% and 92% of the same panels with a drift of 0.2 per period. With the intercept the rejection rate is between 4.0% and 5.0% in all six cases.
- `radf_wb_ps_cv()` and `radf_wb_ps_distr()` now follow the bootstrap of Phillips & Shi (2020) in four places where they did not, as exuber 2.1.0 does. The bootstrap statistics are computed with `adflag` lags, as Step 3 of the paper and `radf(lag=adflag)` on the data are. They used to be computed without lags whatever `adflag` was, which put the critical values far too high when the differences are autocorrelated. `badf_cv` and `bsadf_cv` are now `adflag` rows shorter, the same length as the sequences of `radf(lag=adflag)`, and `RadfCv.lag` records the lag. Every period of a bootstrap series is drawn, where the last change used to be left at zero. With `tb`, the residuals are drawn from the fit to the whole sample, as Step 2 says, and no longer from its first `tb - 1 - adflag` residuals only. `type="aic"` and `type="bic"` no longer fail when the selected lag is below `adflag`.

## 0.2.0 (2026-12-18)

### Changes that can break existing code

- `radf_recovery()` now dates a series only when the GSADF of the reversed series exceeds its critical value, as exuber does. The date-by-date boundary alone is crossed by about 29% of random walks at n = 100 and 95%, and the gate brings the false-detection rate back to the nominal level, so fewer series are dated than in 0.1.0. `radf_recovery_cv()` returns that critical value as the new first field `gsadf_cv` of `RadfRecoveryCv`.
- `radf_tt()` reports `badf` and `bsadf` in the time of the original series. In 0.1.0 they were positions in the time-deformed sample, read as if they were rows of the original series. When volatility rises during the sample, the deformation packs the calm part into a few positions, so `datestamp()` placed episodes too early. Each original row now carries the statistic of the last deformed position the test has reached by then (`NaN` until the minimum window fills). `datestamp()` and `augment_join()` read the boundary of `radf_tt_cv()` at the matching deformed position through the new field `RadfResult.tt_key`. The scalar `adf`, `sadf` and `gsadf` are unchanged. This ports exuber's fix.
- `psy_ds(n, rule=2)` returned 0 for every `n`, because it rounded the share `delta * log(n) / n` to an integer. It now returns the share as a float. `rule=1` is unchanged.
- `summary()`, `datestamp()` and `rootstamp_episodes()` return dict subclasses (`RadfSummary`, `DatestampResult` and `RootstampEpisodes`) in place of plain dicts. They index, iterate and compare as before, and they also keep the settings that the printout shows.
- `DatingPdcResult` has a new required field `n`, and `RadfResult` has the new fields `tt_key`, `test` and `kernel`. This matters only to code that builds these dataclasses itself.

### New features

- Plotting. `autoplot()` follows the plots of exuber 2.0.0. It draws the statistic in near-black against its critical value as a gray dashed line, and it shades each dated episode in red for an explosive rise and in blue for an explosive fall. Inside an episode the statistic takes the color of the episode wherever it is above the critical value, and the color switches at the crossing itself. The test statistic is the same for a series and its mirror image, so the direction comes from the series: pass it as `data=`. Without it, every episode is drawn as a rise. `display` draws the statistic (`"statistic"`, the default), the series (`"series"`) or the series above its statistic (`"both"`). `shade` chooses bands (`"bands"`), the area above the critical value (`"exceedance"`, filled in red at an opacity of 0.8, as in exuber) or no shading (`None`). Each band runs between the two crossings of the critical value. `highlight`, `fill`, `fill_negative` and `min_duration` work as in R. `col` and `col_negative` set the color of the statistic above the critical value, and of the series over an episode, for a rise and a fall, and they follow `fill` and `fill_negative` unless you set them. `labs` adds a title, subtitle, caption and axis labels. A pandas index of dates on `data` becomes the time axis.
- `autoplot_datestamp()` ports exuber's plot of a `datestamp()` result. It draws one row per series, with each episode as a range with its peak and its length (`style="range"`, the default), as a bar (`"bar"`), as a heatmap of how far the statistic is above its critical value (`"heatmap"`) or as the grey bars of exuber 1.x (`"original"`). An episode still running at the end of the sample ends in an arrow, and `nonrejected=True` keeps a row for a series without an episode.
- `autoplot()` and `autoplot_datestamp()` are exported from `exuber`. They need matplotlib and pandas, which the new extra installs: `pip install pyexuber[plot]`. `import exuber` still works without them.
- Printing. Results print as exuber's R print methods print them: a header line with the settings of the call, then a table with one row per series, laid out and rounded as R's `print.data.frame()` does. This covers `radf()`, the critical values, `summary()`, `diagnostics()`, `datestamp()`, `rootstamp_episodes()` and the test, dating and monitoring functions. `radf_tt()`, `radf_sign()` and `radf_sign_dm()` print under their own headers and without the panel row, as in R. Each function still returns its dataclass, so the fields work as before. Positions stay 0-based, so an alarm or a date prints one lower than in R. The monitors leave out R's `alarm_date` column, because pyexuber keeps no date index. When standard output cannot encode the box-drawing line of the header, as in a Windows console redirected to a file, the header is drawn with hyphens.
- `monitor_quantile(boundary="bootstrap")` implements Algorithm 1 of Wu, Shi and Wu (2025) for the whole QPWY or QPSY path. It resamples the centred first differences, cumulates them, recomputes the statistic path and takes the quantile of the path maxima. It corrects most of the oversizing of the asymptotic boundary away from the median. Each replicate costs a full statistic path, so QPSY is slow with the IRLS solver of this package. The result has a new field `boundary_type`, and the warning about the asymptotic boundary now points to the bootstrap.
- `radf_recovery(min_duration=)` is the minimum duration of Phillips and Shi (eq. 5-6): runs of exceedances shorter than it are skipped. With the default 0 the crisis origination date `f_c` is biased late by short noise runs, and the caveat warning is issued only in that case. `min_duration=psy_ds(n)` removes most of the bias when the collapse lasts several periods. Keep 0 for a sudden crash, which a minimum duration would skip. This ports exuber's change.

### Bug fixes

- `radf_sb_cv()` no longer adds the intercept of the sieve regression to the bootstrap data. With it, a series with a trend gave bootstrap paths with the same drift, which moved the panel critical values far to the right even though the null is a unit root without drift. The intercept is still estimated, so the lag coefficients and residuals are unchanged. This ports exuber's fix.
- `datestamp()` with Monte Carlo critical values and `lag > 0` failed with a length mismatch. The curve is simulated without a lag, so it is `lag` rows longer than the BSADF or BADF sequence. `datestamp()` now drops the first rows of the curve, which lines the two up by position in the series, as R's `augment_join()` does. A curve shorter than the statistic raises a `ValueError`.
- The wheels of 0.1.0 also installed exubercore's C++ header, its static library and its CMake package files into `site-packages/include` and `site-packages/lib`, and on Windows those two folders became importable packages. The wheels now hold only the `exuber` package and, on Windows, the bundled DLLs.

### Documentation

- `datestamp(option="svadf")` cites Sarkar and Wells (2026) as published in Frontiers of Mathematical Finance 10. Its caveat warning now says that the asymptotic theory is in a companion paper that has not been peer reviewed.
- The package has a `CITATION.cff`, and the README gives the citation and a BibTeX entry for the paper on exuber in the Journal of Statistical Software.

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
