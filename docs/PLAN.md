# Plan — Portfolio project with ONS open data

## Context
Empty repository (only `.gitignore`, initial commit). The goal is a portfolio project with two modules:
**(1)** hourly load forecasting per subsystem (TFT, N-BEATS and N-HiTS against baselines) with analysis by day type, and
**(2)** detection and diagnosis of multivariate anomalies (PCA with T² and SPE, DPCA, RPCA) cross-checked against known events.
This plan came from a real inspection of the portal (CKAN API, `dados.ons.org.br`) and of samples of the files on S3, downloaded on 2026-10-14.

**Decisions already made with the author:**
- Forecast target: curva-carga with methodological-regime dummies.
- Main setup: realistic day-ahead, compared with the ONS programmed load.
- Weather: Open-Meteo.
- MVP: SE/CO subsystem.
- MSPC at two scales (daily and hourly).
- Training only on the Mac M4 with 16 GB (MPS).
- Code in English, README in English and Portuguese.
- **No** ruff, pre-commit, pandera or GitHub Actions for now.
- Include the author's **MSCVAE** (`MSCVAE.py`) as a detector in Module 2, evaluated alongside PCA with the same interface and the same events and metrics.

---

## 1. Dataset inventory (verified)

Files at `https://ons-aws-prod-opendata.s3.amazonaws.com/dataset/<folder>/`. Most have CSV, XLSX and **Parquet** per year, plus a data dictionary in JSON and PDF. All are **updated daily (D-1) and may be revised retroactively**.

| Dataset (CKAN id) | S3 folder / file | Granularity | Period | Key columns | Use |
|---|---|---|---|---|---|
| `curva-carga` | `curva-carga-ho/CURVA_CARGA_{YYYY}.parquet` | hourly, subsystem | 2000 → D-1 | `id_subsistema, nom_subsistema, din_instante, val_cargaenergiahomwmed` | **M1 target**, M2 |
| `balanco-energia-subsistema` | `balanco_energia_subsistema_ho/BALANCO_ENERGIA_SUBSISTEMA_{YYYY}.parquet` | hourly, subsystem + SIN | 2000 → D-1 | `val_gerhidraulica, val_gertermica, val_gereolica, val_gersolar, val_carga, val_intercambio` | **M2 base** (the load matches curva-carga) |
| `geracao-usina-2` | `geracao_usina_2_ho/GERACAO_USINA-2_{YYYY}.parquet` (up to 2021), then `_{YYYY}_{MM}` | hourly, plant | 2000 → D-1 | `nom_tipousina` ∈ {HIDROELÉTRICA, TÉRMICA, EOLIELÉTRICA, FOTOVOLTAICA, NUCLEAR}, `cod_modalidadeoperacao`, `id_estado`, `val_geracao` | split **nuclear** (Angra 1/2) out of thermal; reconciliation |
| `ear-diario-por-subsistema` | `ear_subsistema_di/EAR_DIARIO_SUBSISTEMA_{YYYY}.parquet` | daily | 2000 → D-1 | `ear_data, ear_max_subsistema, ear_verif_subsistema_mwmes, ear_verif_subsistema_percentual` | daily M2 |
| `ena-diario-por-subsistema` | `ena_subsistema_di/…` (Parquet only for recent years; the others in CSV) | daily | 2000 → D-1 | (to be read from the dictionary) | daily M2 |
| `intercambio-nacional` | `intercambio_nacional_ho/…` (Parquet only recent) | hourly | 2000 → D-1 | (to be read from the dictionary) | M2 (optional, the balance already has the net value) |
| `interrupcao_carga` | `interrupcao_carga/INTERRUPCAO_CARGA.parquet` | per event | 2007 → D-1 | `din_interrupcaocarga, id_subsistema, id_estado, val_cargainterrompida_mw, val_energianaosuprida_mwh` | **event labels** (contains 2009-11-10, 2018-03-21 and 2023-08-15 at 08:30) |
| `carga-energia` (daily) | `carga_energia_di/…` | daily | 2000 → D-1 | — | consistency only |
| Verified load API | `GET https://apicarga.ons.org.br/prd/cargaverificada?dat_inicio&dat_fim&cod_areacarga` | half-hourly, **UTC**, area (SECO, S, NE, N, SIN, states) | ~2018 → | `val_cargaglobal, val_cargammgd, val_cargaglobalsmmgd, din_atualizacao…` | validate the breaks; per-state weights |
| Programmed load API | `GET …/prd/cargaprogramada?…` | half-hourly, UTC | ~2018 → D+1 | `val_cargaglobalprogramada` | **"ONS" benchmark** |

The API is limited to 3 months per call. The exact start date still needs confirming (the probe found data on 2018-01-05 and nothing in 2017-12).

**Problems found that ingestion needs to handle:**
1. **Dtype drift:** old years store numeric values as decimal strings (`"0E-8"`, `"5337.70000000"`) and use an empty string for missing. Recent years already come as `float64`.
2. **Naming:** `nom_subsistema` shows up as `SUDESTE` in some files and `SUDESTE/CENTRO-OESTE` in others. `id_subsistema` shows up with trailing spaces (`"N "`, `"S "` in the 2026 EAR). Always normalize from the stripped `id` into an enum `SE|S|NE|N|SIN`.
3. **Daylight saving time:** `din_instante` is Brasília local time without a time zone. When DST starts, the 00:00 hour is missing (the day has 23 rows, e.g. 2000-10-08). When it ends, the repeated hour shows up merged, with no duplicate timestamps. DST ended in 2019, so this only affects data from 2019 and earlier.
4. **Methodological breaks in the load:** in Mar 2021 non-dispatched generation is added and on **2023-04-29 MMGD (distributed micro/mini generation) is added**, both shifting the level of the series.
5. **Structural zeros vs missing:** wind and solar are empty in 2000. This means the source did not exist, not that data is missing: fill with 0 and keep a flag.
6. **Revisions:** CKAN `metadata_modified` changes every day and the API exposes `din_atualizacao`. Files for closed years may change.

### Ingestion strategy
- `catalog.yaml` declares each dataset (CKAN id, file pattern, preferred format Parquet > CSV, time key, granularity type).
- The downloader resolves resources through the **CKAN API** (`package_show`) instead of fixed URLs, since the patterns change (yearly vs monthly). It downloads to `data/raw/<dataset>/<file>` and writes a **manifest** (`data/raw/_manifest.parquet`: url, ETag, Last-Modified, sha256, bytes, download date).
- Incremental mode: always re-downloads the current year or month, and old files only if the ETag changed. That way revisions come in and are recorded.
- Load API client with pagination in 3-month windows, retry with backoff and per-window cache.
- Cleaning with polars in lazy mode, file by file: strict numeric coercion, subsystem normalization and DST handling. For that, the local column becomes `ts_local` and `ts_utc` is created via `America/Sao_Paulo`; the missing hour is imputed by interpolation with an `is_imputed` flag. Then comes a simple schema validation, without pandera: `data/schemas.py` holds a dictionary of expected columns and dtypes and a `validate()` function that fails if a column is renamed or disappears. The output is written to `data/processed/<table>.parquet`.
- `geracao-usina-2` (estimated 1 to 2 GB) is aggregated right at ingestion by (subsystem, plant type, hour). Only the aggregate is kept in `processed/`.
- Snapshot: each build of `processed/` records the extraction date, which also goes to MLflow as a parameter.

## 2. Directory structure
```
ONS-data-analysis/
├── pyproject.toml / uv.lock / .python-version (3.12)
├── README.md / README.pt-BR.md / CLAUDE.md
├── configs/
│   ├── data/catalog.yaml                 # ONS + Open-Meteo datasets
│   ├── forecast/{base,seasonal_naive,lgbm,nbeats,nhits,tft}.yaml
│   └── anomaly/{base,pca_static,pca_resid,dpca,rpca,mscvae_hourly,mscvae_daily,lstm_ae}.yaml
├── resources/                            # versioned in git (small, curated)
│   ├── events.csv                        # national team matches, blackouts, COVID, strikes…
│   └── subsystem_states.yaml             # state→subsystem, capitals/coords for weather
├── data/{raw,interim,processed}/         # outside git
├── src/ons_energy/
│   ├── cli.py                            # typer: ingest | build | backtest | fit-mspc | report
│   ├── config.py                         # pydantic models for the YAML files
│   ├── data/{ckan.py,download.py,api_carga.py,clean.py,schemas.py,catalog.py}
│   ├── calendar/{holidays.py,events.py,segments.py}
│   ├── weather/openmeteo.py
│   ├── features/{forecast.py,mspc.py}
│   ├── forecast/{models.py,backtest.py,metrics.py,evaluate.py,interpret.py,stats_tests.py}
│   ├── anomaly/
│   │   ├── base.py                       # Detector interface: fit / score / contributions
│   │   ├── pca.py, limits.py, dpca.py, rpca.py, deseason.py, contributions.py
│   │   ├── mscvae.py                     # the author's MSCVAE.py moved here (only the logger import changes)
│   │   ├── mscvae_adapter.py             # MSCVAE → Detector interface (padding, calibration, RCA)
│   │   ├── evaluate.py, lstm_ae.py
│   ├── tracking.py                       # MLflow helpers
│   ├── viz/                              # standardized figures for the README
│   └── utils/{seed.py,io.py,logging.py}
├── notebooks/                            # EDA/reports only; they import ons_energy
│   ├── 01_eda_load.ipynb  02_eda_generation_ear.ipynb  03_data_quality.ipynb
│   ├── 10_forecast_report.ipynb  20_mspc_report.ipynb
├── tests/{fixtures/,test_ingest.py,test_clean.py,test_calendar.py,test_features_leakage.py,
│          test_metrics.py,test_pca_stats.py,test_limits.py,test_contributions.py,
│          test_spot.py,test_mscvae_adapter.py}
├── reports/figures/                      # versioned (README figures)
└── mlruns/                               # outside git
```

## 3. Stack (with the choices justified)
- **Nixtla (NeuralForecast + MLForecast + StatsForecast + utilsforecast) instead of Darts.** The four libraries use the same long format (`unique_id, ds, y`) and the same `cross_validation` for every model, so the baselines and the DL models go through the same backtest, which avoids leakage from different implementations. NeuralForecast has TFT, NBEATS (interpretable), NBEATSx and NHITS on Lightning, `MQLoss` and `futr`, `hist` and `stat` covariates. It is also faster for global multi-series models.
  - **Phase 0 spike (done, neuralforecast 3.3.0):** `TFT` exposes `feature_importances()` (past, future and static VSN), `attention_weights()` and `feature_importance_correlations()`. Interpretable NBEATS has `decompose()`. Darts is not needed.
  - Caveat: the weights live in `interpretability_params` of the **last predicted batch**, as a batch average. To compare a normal day with a holiday, `interpret.py` needs to predict each segment's windows separately and collect the weights for each.
- **polars** for ETL (lazy, Parquet) and pandas only where a library requires it. MSCVAE already takes and returns pandas.
- **scikit-learn** for PCA and scaling. The T² and SPE statistics, limits and contributions are implemented by hand, because they are the project's differentiator and need tests. **scipy** for F, χ², KDE and MSCVAE's SPOT.
- **typer** for the CLI, **pydantic** with YAML for the configs (Hydra is too heavy for the scope), **MLflow** with a local sqlite backend, and pytest.
- **PyTorch on the M4 (MPS):** `PYTORCH_ENABLE_MPS_FALLBACK=1`, configurable accelerator (`mps|cpu`) and float32. Since the machine is limited, the DL training history is configurable (default 2015 onwards) and refits are quarterly.

## 4. Data pipeline and features

**Processed tables:**
- `load_hourly` (subsystem, `ts_local`, `ts_utc`, y, flags)
- `balance_hourly` (+ nuclear split out)
- `hydro_daily` (EAR and ENA)
- `events` (aggregated interruptions)
- `ons_programmed_load` (hourly, converted from half-hourly UTC to local)
- `weather_hourly`

**Calendar (`calendar/`):**
- `holidays` library: national (`holidays.BR`) and state (`subdiv=UF`) holidays. Carnival and Corpus Christi come in through the `OPTIONAL` category, to be confirmed in the installed version.
- **Weighted state holiday:** the sum of the load share of each state with a holiday in the subsystem. The weights come from the verified load API per state, with population as a fallback.
- Bridge day (working day between a holiday and the weekend), day before and after a holiday, year-end holidays (Dec 24 to Jan 1) and Carnival (Mon, Tue and Ash Wednesday morning).
- Hand-curated `resources/events.csv`: Brazil national team matches in the 2014, 2018, 2022 and **2026** World Cups (Jun–Jul 2026, already in the data) and possibly the Copa América, with the match time. Also blackouts (via `interrupcao_carga` above a MW threshold), COVID (Mar–Jun 2020), the truckers' strike (May 2018) and the 2001 rationing.
- From that, `segments.py` assigns each hour a `day_type` label, used only in evaluation, and the flags used as covariates.

**Forecast covariates:**
- Known future: hour, day of week, month and yearly Fourier terms; holiday, bridge and event flags (a match as a −1h to +2h window); methodological regime dummies (`regime_2021_03`, `regime_2023_04`); daylight saving time (before 2019).
- Historical: the load itself.
- Static: subsystem id.
- Lags in LightGBM: 24 to 48, 168, 336 and rolling means respecting the day-ahead gap. The lags are computed from the origin and **never use data after D-1 11:00**, which is covered by a test.

**Weather (Open-Meteo):**
- Hourly temperature, humidity and radiation in 3 to 6 state capitals per subsystem, weighted by each state's load weight. CDD and HDD also come from that.
- Two **separate and labeled** scenarios:
  - (a) *perfect-forecast*, with the ERA5 reanalysis used as if it were a forecast. It is a performance ceiling and covers the whole history.
  - (b) *honest*, with the **Historical Forecast API** (archived forecasts, ~2021 onwards, to be confirmed). It is the scenario reported as the main one in the test period.

**MSPC:**
- Daily: load, hydro, thermal, nuclear, wind, solar, interchange, EAR% and ENA per subsystem, i.e. about 9×4 variables.
- Hourly: the same set without EAR and ENA.

## 5. Experimental design

### Module 1 — Forecasting
- **Task:** every day, origin at 12:00 local on D-1, with data up to 11:00, predicting the 24 hours of D (13 to 36 h horizon; evaluation uses the hours of D).
- **Splits:**
  - training up to 2022-12-31;
  - hyperparameter validation in May–Dec 2023, after the MMGD break;
  - **test from 2024-01-01 → last data point** (includes the 2026 World Cup);
  - backtest with a daily rolling origin and an expanding window; LightGBM refit monthly, DL quarterly.
- **Models:**
  - SeasonalNaive (m = 168);
  - LightGBM (MLForecast), point and quantile;
  - N-BEATS (generic and interpretable), N-HiTS and TFT (`MQLoss` with quantiles 0.05, 0.1, 0.5, 0.9 and 0.95);
  - **external benchmark: the ONS programmed load**, aligned with the same load definition for the period (to confirm in Phase 1 that the programmed series and curva-carga share the same basis after 2023).
- **Metrics:**
  - MAPE, sMAPE and RMSE;
  - MASE (SeasonalNaive-168 scale computed on training);
  - mean pinball loss and empirical 80% and 90% coverage for TFT and quantile LightGBM;
  - **Diebold-Mariano** test between pairs of models.
- **Segmentation:** metrics by `day_type` (normal, national holiday, weighted state holiday, bridge day, Carnival, year-end, national team match, atypical event), plus by subsystem and by horizon hour. Rare segments get bootstrap CIs and the number of days shows up in every table.
- **Interpretability:**
  - TFT: variable selection importances (encoder and decoder) and mean attention per horizon, normal day vs holiday;
  - N-BEATS-I: trend and seasonality decomposition;
  - LightGBM: SHAP (cheap bonus).
- **Ablations:** no weather, perfect-forecast weather and honest weather; no regime dummies.

### Module 2 — MSPC
- **Preprocessing:** the main variant is PCA on **deseasonalized residuals**, with two candidates to produce the residuals:
  - calendar + Fourier regression;
  - residuals of Module 1's LightGBM for the load, which links the two modules.

  Also included: standardization by the mean and standard deviation of the reference period and removal of variables with near-zero variance in the period (solar before 2017).
- **"Normal" reference period:** main candidate **2022-06 to 2023-04**, after the water crisis, before the MMGD break, without large blackouts, with a minimum of about 300 days in the daily model. Second reference for the post-MMGD regime: 2023-09 to 2024-08, excluding the blackout.
- **Variants compared:**
  1. static PCA on standardized raw data (shows why it does not work: it alarms all the time because of trend and seasonality);
  2. PCA on residuals;
  3. **DPCA** with l lags chosen by parallel analysis or score autocorrelation;
  4. **RPCA** with a moving window or forgetting factor and a guard zone (updates the model only with alarm-free observations).

  The central trade-off is that RPCA absorbs slow faults such as the water crisis. That is why the comparison is done at both scales.
- **Statistics and limits:**
  - k components by cumulative variance and cross-validation (PRESS);
  - T² with an F limit for a new observation, k(n²−1)/(n(n−k))·F(k, n−k, α);
  - SPE with Box's limit (g·χ²_h, with g = θ₂/θ₁ and h = θ₁²/θ₂), and Jackson-Mudholkar as an alternative;
  - empirical KDE limit as a check, because autocorrelation inflates false alarms;
  - persistence rule (m out of n) to reduce isolated alarms.
- **Diagnosis:** partial contributions to T² and SPE and **reconstruction-based contributions (RBC, Alcala & Qin)**, which have less smearing. The contribution heatmaps run along the events.
- **Validation:**
  - labeled events (2021 water crisis, blackouts of 2009-11-10, 2018-03-21 and 2023-08-15, COVID in 2020, 2001 rationing);
  - metrics: false alarm rate in normal hold-out periods, detection delay, fraction of events detected and whether the highest-contribution variable makes physical sense (e.g. EAR and thermal in 2021, NE load on 2023-08-15).
- **Common interface (`anomaly/base.py`):** every detector implements `fit(reference: list[DataFrame])`, `score(df) -> DataFrame[ts, score(s), threshold, alarm]` and `contributions(df, windows) -> DataFrame[variable, subsystem, score, %]`. That way PCA, DPCA, RPCA, MSCVAE and LSTM-AE go through the same `evaluate.py`, with the same event table, the same metrics and the same preprocessing.

#### MSCVAE (the author's algorithm) as the second main detector
What it is: signature matrices `M = XXᵀ/w` at several scales, a CNN encoder with a VAE core, a spatio-temporal transformer over `seq_len` windows and a dual decoder (matrix and raw values). The score φ combines both routes, weighted by the learned precisions, and the threshold comes from **SPOT/EVT**. The RCA uses diagonal, off-diagonal and value terms, standardized by the median and MAD of the normal period.

- **Integration:**
  - `MSCVAE.py` is moved to `src/ons_energy/anomaly/mscvae.py`. The only change is replacing `from src.utils import logger` with the package logger. The algorithm stays intact.
  - Everything project-specific goes into `mscvae_adapter.py`:
    - builds the `df_sistema` (`VARIAVEL`, `DESC`, `SISTEMA` = subsystem) from a variable registry;
    - aligns the timestamps;
    - converts `contribution()` to the common format.
- **Scales** (the windows in the author's code are in time steps):
  - hourly: `window_sizes = (6, 24, 168)` h (intraday, daily and weekly) and `seq_len` from 5 to 12;
  - daily: `(7, 30, 90)` days.
  - The values live in the YAML and are tuned on validation.
- **Same inputs as PCA:** the "standardized raw" and "deseasonalized residuals" variants, to separate the model's effect from the preprocessing's effect. MSCVAE's internal z-score does not remove seasonality.
- **Adjustments in the adapter, without editing the author's code:**
  1. **Warm-up:** `generate()` and `SequenceMatrixDataset` pad the beginning by repeating the first row or matrix, which creates artificial windows. When scoring a period, the adapter **prepends the last `max(w)+seq_len` real rows** before it and then discards that part. In training, the first windows of each period are masked.
  2. **Out-of-sample threshold:** the author's `fit()` calibrates SPOT on the training scores themselves, where the reconstruction error is optimistic, which inflates false alarms. The adapter holds out a final stretch of the normal period for validation, recomputes the threshold with `_pot_eval(_get_anomaly_scores(val))` and also calibrates the RCA baseline there. Both versions are reported.
  3. **Multiple normal periods:** the author's `fit` accepts a list of DataFrames without sequences crossing boundaries. This is great for the daily model, which alone would have only ~300 windows, too few for a CNN-VAE. There I use several disjoint normal stretches (e.g. 2016–2019 and 2022-06 to 2023-04) and the same list for PCA, to keep it fair.
  4. **NaN becomes 0 (the mean):** the adapter imputes beforehand and records a flag, so missing data does not silently pass as normal.
- **Cross-comparison of thresholds:** also apply SPOT to the T² and SPE scores (besides F, χ² and Box). That way the table compares models with the same threshold criterion.
- **Diagnosis comparison:** MSCVAE's RCA against PCA's RBC contributions on the same events. Question: do both point to the same physical variable (e.g. NE load and interchange on 2023-08-15)?
- **Optional:** LSTM-AE with the same interface. It stays in the background, since MSCVAE covers the deep learning comparison.

## 6. Risks and open decisions
1. **Definition of programmed load vs curva-carga:** they may differ in MMGD and areas. If there is no clean alignment, the comparison with ONS becomes a qualitative analysis or is restricted to a compatible window.
2. **Open-Meteo archived forecasts:** coverage and quality before 2022 are uncertain. If they fail, the honest scenario uses only the covered period.
3. **TFT on MPS:** possible out-of-memory errors or unsupported operations. Mitigation: smaller hidden size, smaller batch, TFT training history from 2018 and CPU fallback for specific operations.
4. **DST fall-back:** it is unclear how the repeated hour was aggregated. Check with the UTC API in 2018–2019 and document it.
5. **Size of `geracao-usina-2`** and possible reconciliation differences between summed plants and the balance. Nuclear may be included in `val_gertermica`; check before subtracting.
6. **MSPC reference period** may need adjusting after the EDA.
7. **MSCVAE points of attention** (for the author to decide whether to fix them in the code or leave them as they are):
   - `_pot_eval` has a `while True` that lowers `level` with no iteration limit. With nearly constant scores, it can loop forever. The adapter will call it with a timeout or a limit.
   - `set_deterministic` does not fix the MPS seed nor call `torch.use_deterministic_algorithms`, so scores may vary slightly on the M4.
   - Memory: `generate()` materializes every matrix (windows × scales × N²). For ~6 years of hourly data, with N≈28 and stride 1, that is about 0.5 GB. It fits in 16 GB, but training uses stride > 1 or a limited period.
8. **Size of the daily normal period** for MSCVAE (see item 3 of the adjustments above).

## 7. Roadmap
| Phase | Deliverable |
|---|---|
| **0. Setup** | `uv init`, pyproject (deps in `dev`, `dl`, `weather` groups), pytest, **CLAUDE.md**, skeleton of `src/ons_energy` and the CLI. Move `MSCVAE.py` to `anomaly/mscvae.py` and add `.DS_Store` to `.gitignore`. TFT interpretability spike in NeuralForecast. |
| **1. Ingestion + quality** | `ons ingest` (CKAN → raw with manifest) and `ons build` (processed with schema validation), covering curva-carga, balance, EAR, ENA, interruptions, per-plant generation and the verified and programmed APIs. Notebook `03_data_quality` with breaks, DST, missing values and reconciliation. Tests with small fixtures. |
| **2. SE/CO forecasting MVP** | Calendar and events, day-ahead backtest, SeasonalNaive and LightGBM, metrics and segmentation, MLflow. First results table. |
| **3. DL on SE/CO** | N-HiTS, N-BEATS-I and TFT with `MQLoss` in the same backtest; interpretability; comparison with the ONS programmed load; DM test. |
| **4. Scale and weather** | 4 subsystems as a global model, Open-Meteo in both scenarios, ablations, `10_forecast_report` report. |
| **5. Daily MSPC MVP** | PCA on residuals with a fixed reference, T², SPE and limits, contributions, validation on the 2021 crisis (SE/CO and SIN). |
| **6. Full MSPC + MSCVAE** | DPCA and RPCA. Hourly model for blackouts. **Hourly and daily MSCVAE through the adapter**, compared with PCA, DPCA and RPCA in the same table (false alarm, detection delay, events detected) and on RCA vs RBC. Optional LSTM-AE. `20_mspc_report` report. |
| **7. Portfolio** | README in EN and PT with figures in `reports/figures`, summary of results and how to reproduce. |

## 8. CLAUDE.md (created in Phase 0 with this content)
```markdown
# ONS Energy — project conventions

## Stack & environment
- Python 3.12, managed with `uv` (`uv sync --all-groups`; run everything via `uv run`).
- Package: `src/ons_energy` (src layout). CLI: `uv run ons <command>` (typer).
- Hardware: Apple M4 / MPS. Set `PYTORCH_ENABLE_MPS_FALLBACK=1`; accelerator from config (`mps|cpu`).
- Forecasting: Nixtla (neuralforecast, mlforecast, statsforecast, utilsforecast). ETL: polars; pandas only at library boundaries.
- Tracking: MLflow (sqlite, `mlruns/`, gitignored).

## Layout rules
- Logic lives in `src/`; notebooks only for EDA/reports and must import from `ons_energy` (no business logic in notebooks).
- Every experiment = CLI command + YAML in `configs/` validated by pydantic. No hard-coded paths/params.
- `data/` is never committed. Small curated tables live in `resources/` (versioned). README figures go in `reports/figures/`.

## Data conventions
- Never assume ONS column names: resolve via CKAN `package_show` and the dataset JSON dictionary; validate against the expected-schema dicts in `data/schemas.py`. Schema drift must fail loudly.
- Canonical columns: `subsystem` ∈ {SE, S, NE, N, SIN} (normalize from stripped `id_subsistema`, never from `nom_subsistema`), `ts_local` (America/Sao_Paulo wall clock), `ts_utc`, values as float64 in MW-med.
- Old files store numbers as decimal strings and missing as ""; coerce strictly. Structural zeros (source non-existent) ≠ missing: fill 0 + flag.
- DST (pre-2019): missing spring-forward hour is imputed with `is_imputed=True`.
- Methodology breaks in load: 2021-03 (non-dispatched gen) and 2023-04-29 (MMGD). Model them with regime dummies; never silently mix.
- ONS data is revised: raw downloads are tracked in `data/raw/_manifest.parquet` (ETag, sha256, timestamp); log the extraction date to MLflow.

## Modeling rules
- No leakage: features at forecast origin use only data available at origin (day-ahead: origin D-1 12:00, data ≤ D-1 11:00). Covered by `tests/test_features_leakage.py`.
- Temporal splits only (train ≤ 2022, val 2023-05..12, test 2024+); rolling-origin backtests via `cross_validation`. No random CV.
- Observed weather as future covariate = "perfect-forecast" scenario; always label it. "Honest" scenario uses archived forecasts.
- MSPC: scaling/PCA/limits fitted on the reference period only. T²/SPE/limits/contributions are our own implementation and must be unit-tested.
- All anomaly detectors implement the `Detector` interface in `anomaly/base.py` and are evaluated by the same `anomaly/evaluate.py` (same events, same preprocessing variants).
- `anomaly/mscvae.py` is the author's MSCVAE algorithm: do NOT refactor or "fix" it without asking. Project-specific behavior (warm-up with real history, out-of-sample SPOT calibration, `df_sistema` mapping, NaN handling) lives in `anomaly/mscvae_adapter.py`.
- Seeds fixed via `ons_energy.utils.seed.set_seed` (numpy, torch, lightning, lightgbm).

## Code style
- English identifiers, docstrings and commit messages; keep ONS domain terms (EAR, ENA, MMGD, SIN) as-is.
- Type hints on public functions; match surrounding style. No linters/CI configured yet.
- Tests: `uv run pytest`; network tests marked `@pytest.mark.network` and skipped by default (`-m "not network"`); use small fixtures in `tests/fixtures/`.
```

## Verification
- **Phase 0:** `uv sync`, `uv run pytest`, `uv run ons --help` and `uv run python -c "from ons_energy.anomaly.mscvae import MSCVAE"`.
- **Phase 1:**
  - `uv run ons ingest --datasets curva-carga --years 2000 2017 2023 2026` downloads the files and builds the manifest;
  - `uv run ons build` passes schema validation;
  - checks: 4 subsystems, 8760/8784 hours per year (23 on DST start days, with imputation), balance load equal to curva-carga, sum of plants close to the balance per source.
- **Statistics tests:** on synthetic Gaussian data, the T² and SPE alarm rate stays close to α; a fault injected into one variable shows up with the maximum contribution on that variable; Box's limit matches a Monte Carlo simulation.
- **MSCVAE:**
  - `test_spot.py`: on exponential/GPD samples with a known analytical quantile, the SPOT threshold stays close to it.
  - `test_mscvae_adapter.py`: smoke test with 2 to 3 epochs on synthetic data, CPU and a fixed seed. Checks the shape and timestamp alignment (score[i] matches ts[i]), that the warm-up with real history gives the same score as scoring the whole series, and that a fault injected into variable j puts j at the top of the RCA (top-3 tolerance).
- **Forecasting:** the backtest reproduces SeasonalNaive's MASE at ~1 by construction, the leakage test passes and the empirical coverage is reported.
- **MSPC:** visible alarms in 2021 (SE/CO) and on 2023-08-15 (NE, hourly model), with the PCA (RBC) and MSCVAE (RCA) contribution figures side by side.

---

## 9. Implementation status (2026-10-15)

All phases (0–7) are implemented and structured. The full run is left to the author, through the
notebooks (see §10). Adjustments relative to the original plan, decided during implementation:

- **TFT:** it has its own config (`seco_tft`, `global_tft_honest`), smaller (hidden 32, input 168)
  and refit every 180 days. On the M4, the hidden-64 version does ~1 step/s.
- **N-HiTS and the N-BEATS family:** they run on CPU, which on the M4 is faster than MPS for them.
- **`ONS_adj`:** the ONS programmed load level-adjusted in a causal way, because the API's global load
  is ~0.9% above curva-carga.
- **Honest weather:** uses Open-Meteo's previous-runs API (`*_previous_day1`), which covers ~98% of the
  test hours; the gaps use the reanalysis from 48 h earlier.
- **MSPC:**
  - Variables below 1% of the load in the reference are dropped and standardization has a floor of
    1 unit.
  - RPCA gained `exclude_ratio` and `accept_after`; the hourly one runs without exclusion.
  - The detectors are also compared with FAR matched at 5%.
- **Events:** one row per disturbance, without duplicating the curated blackouts.
- **LSTM-AE (optional):** not implemented, because MSCVAE covers the deep learning comparison.

## 10. Simplification: experiments in the notebooks (2026-10-15)

This section replaces the layout of §3 and the CLI/YAML conventions of the previous sections.

- **Command line for data only:** `uv run ons ingest` and `uv run ons build`. The
  `backtest`, `interpret`, `fit-mspc` and `report` commands were removed.
- **Running in the notebooks.** The algorithm code stays in `src/ons_energy` and is imported:
  - `01_data_eda`: EDA and data quality.
  - `02_forecast_baselines`: SeasonalNaive, LightGBM and ONS.
  - `03_forecast_deep`: N-HiTS, N-BEATS and TFT, plus the final comparison.
  - `04_anomaly_detection`: PCA, DPCA, RPCA and MSCVAE.
- **Plots and tables** live in the notebook outputs, including the actual vs
  predicted load plots.
- **`configs/` removed.**
  - Each experiment is a pydantic object (`BacktestConfig`, `MSPCConfig` via `mspc_config`)
    defined in a cell.
  - The data catalog became the `CATALOG` constant in `data/catalog.py`.
- **`scripts/`, `reports/` and `viz/report.py` removed.** The `viz/` functions take DataFrames and
  return the figure.
- **MLflow kept:** `tracking.log_backtest` and `tracking.log_mspc` are called by the notebooks.
- **Forecast cache in `data/interim/forecasts/`.** The saved backtests make it possible to compare
  LightGBM and the torch models, which need separate kernels (libomp), without retraining.


## 11. Trimming down: only PCA and MSCVAE, no tests (2026-10-15)

Goal: less code and fewer concepts, keeping the same evaluation protocol.

- **Anomaly detection:**
  - Only two detectors remain, both at the hourly scale: **PCA** (T²/SPE, empirical KDE limits,
    RBC contributions) and **MSCVAE**.
  - Removed:
    - DPCA, RPCA and the daily scale;
    - the `raw` and `calendar` preprocessing;
    - PCA's F/Box/Jackson-Mudholkar/SPOT limits and the CDC contributions.
  - The preprocessing is fixed: weekly-baseline residuals.
  - The 2021 water crisis stays in the EDA (EAR/ENA).
  - The `anomaly/` package now has `base`, `pca`, `mscvae`, `mscvae_adapter` and `experiment`, which
    absorbed the event-based evaluation.
  - `MSPCConfig` kept `name`, `detector` (`pca`|`mscvae`), `params` and the hourly reference
    defaults.
- **Other simplifications:**
  - `utils/` and `config.py` became a single `ons_energy/utils.py`.
  - The Diebold-Mariano test moved to `forecast/metrics.py`.
  - The validation mode of `BacktestConfig` was removed; `eval_start` is the start of the test.
  - `schemas.py` only validates the raw files.
- **Tests:** removed at the author's request. Verification is done by importing the modules, running
  notebook 01 and validating the configurations of notebooks 02–04.
- **Kept:** weather (Open-Meteo, `perfect`/`honest` scenarios) and global experiments on 4
  subsystems, as options in the notebooks.
