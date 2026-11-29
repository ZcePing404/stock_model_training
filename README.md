# Stock model

Stock return forecasting and portfolio analysis, with deployment export for the investment application. Four architectures, six forecast horizons, three input windows, and 30 completed Optuna trials per configuration. XGBoost is the selected deployment architecture; the other architectures are retained for comparison.

This is a code-only project. No data, processed panels, fitted models, training/evaluation archives or generated results are included. Do not overwrite the original source or its results. The schema identifier `1.0` refers to the new package layout, not a change to the forecasting methodology.

## Layout

- `src/data`, `src/features`, `src/models`, `src/training`, `src/evaluation`, `src/portfolio`, `src/utils`: reusable logic.
- `scripts`: preparation, packaging, evaluation, portfolio analysis, selection, verified migration and export.
- `notebooks`: four training notebooks and a separate inference/evaluation notebook.
- `data/raw`, `data/processed`: frozen OHLCV snapshot and NumPy NPZ feature panel, respectively.
- `kaggle/input`, `kaggle/results`: generated packages and downloaded archives.
- `outputs`: model artifacts, validation/test tables and charts.
- `exports/stock`: six selected model/settings pairs and deployment manifest.

## Local setup (Windows / PowerShell)

Open the `stock_model` root in VS Code. Python 3.11 is recommended for the pinned local requirements.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Local preparation, selection, portfolio analysis and export do not need PyTorch. Training/inference for neural networks runs on Kaggle. If performing local neural inference, install a compatible PyTorch separately. For exporting saved XGBoost models, use an XGBoost version that can load the original model JSON (prefer the saved training version if available). The saved models were trained with XGBoost 3.4.1; the code-only migration was checked with XGBoost 3.1.3. If the pinned local version cannot load an archived model, upgrade XGBoost in the local environment; do not rewrite the model file.

## Recommended: migrate existing completed results (no retraining)

Keep the original project and archives unchanged. From this project's root:

```powershell
python scripts/import_saved_results.py --evaluation "C:\path\V9_TPE_196_Evaluation_Results.zip" --portfolio "C:\path\portfolio.zip"
python scripts/select_model.py
python scripts/export_model.py
```

The evaluation archive contains all 72 fitted models and their saved predictions. The optional portfolio ZIP contains `portfolio/` at its root. Without it, selection and export still work; the combined forecasting/portfolio summary is skipped. The importer verifies the evaluation archive's own file list, SHA-256 hashes, identities, configuration set and completed trial counts. The portfolio archive has no original hash manifest: its structure is checked and its archive hash recorded, but its calculations are not independently rerun. If you have the original training manifest, add `--original-manifest "C:\path\old_project\kaggle_input\input_manifest.json"` to the import command. Otherwise the original training identity is recorded but cannot be verified against local data. The old internal keys/identifiers are deliberately retained in imported artifacts, never edited to force a new-schema merge.

Optional, if you want to migrate data too:

```powershell
python scripts/import_market_data.py --source "C:\path\old_project"
```

This checks the original raw manifest, copies the raw snapshot to `data/raw/stock_prices.csv`, and verifies/copies processed data if the original input manifest is available. If not, it imports raw data only and you can run preprocessing and MI ranking. No new training manifest is created automatically. The raw manifest is updated for the renamed path, with original hash provenance retained. Original preprocessing audits may retain their historical metadata. Existing artifacts are not overwritten if different. Do not combine new downloads with the old evaluation results; to rerun portfolio analysis, use the exact aligned price snapshot that produced the saved predictions. The portfolio engine verifies the forecast keys and prices.

The export contains `exports/stock/manifest.json` plus `return_1d`, `return_5d`, `return_21d`, `return_63d`, `return_126d`, `return_252d` directories. Each has the exact `model.json` and `settings.json` bytes from the selected job. Copy the entire stock directory into Project B's `models/stock/`. The export requires XGBoost to win by validation; a different future winner is not silently deployed. It validates model dimensions, ordered feature lists, boosting rounds and artifact hashes, and refuses to overwrite an existing nonempty export.

| Horizon (trading days) | Selected window | Feature mode | Boosting rounds |
|---:|---:|---|---:|
| 1 | 20 | all_196 | 4 |
| 5 | 20 | all_196 | 2 |
| 21 | 120 | mi_16 | 15 |
| 63 | 120 | mi_24 | 6 |
| 126 | 120 | mi_24 | 157 |
| 252 | 120 | mi_16 | 27 |

These are the existing selected configurations, not hardcoded choices in the selection script. The 126-day monthly portfolio is the default for the application, with a 252-day covariance window, 20% maximum target weight and 10 bps simulated fee.

## Optional: run a fresh historical pipeline

Use a clean copy of the project if already importing old results. Preserve the historical data snapshot for reproducibility. Collecting fresh data can change adjusted prices and results. Do not collect again if you have imported the original data. The dates and methods remain fixed: 2016–2021 fit, 2022–2023 validation, refit through 2023, 2024–2025 test. Future-date retrieval and monthly model updates belong in the application, not this project.

```powershell
python scripts/collect_data.py
python scripts/preprocess.py
python scripts/feature_selection.py
python scripts/package_training_data.py
```

If you copied verified processed data and MI rankings, the first three commands can be skipped. Keep `kaggle/input/input_manifest.json` unchanged after packaging; every training result depends on its exact hash. Upload only `kaggle/input/stock_training_input.zip` to Kaggle for training. Test observations are excluded from the training panel.

### Kaggle training and resume

Use `notebooks/train_xgboost.ipynb` on CPU and `train_lstm.ipynb`, `train_patchtst.ipynb`, `train_stockmixer.ipynb` on a GPU (prefer the same GPU type for resuming). All use the supplied working PatchTST notebook's native-library preflight, ZIP/folder path discovery and time guard. Start fresh, attach the input dataset and run all cells. Default `INPUT_PATH = None` finds a unique compatible input; if ambiguous, use the exact path. `RESUME_ZIP = None` is fresh training. To resume, download the partial output ZIP, attach it as a Kaggle dataset, then edit the settings cell:

```python
INPUT_PATH = None
RESUME_ZIP = f'{MODEL.lower()}_training_results'
MAX_SESSION_HOURS = 10.5
```

Keep all horizons and windows; completed configurations are skipped. A checkpoint is written after each completed trial and refit. The time guard is checked at safe boundaries, so an unusually long individual trial/refit can still exceed the Kaggle time limit. The next run uses the same input manifest, exact recorded package versions, CPU/GPU type and seed. Completed trials survive, but sampler RNG state is not persisted; resumed search is not guaranteed bitwise identical to uninterrupted search. An unfinished trial/refit may be repeated. Do not mix old-schema checkpoints with new packages. To finish an old checkpoint, use its original package and original working notebook instead.

Output names: `xgboost_training_results.zip`, `lstm_training_results.zip`, `patchtst_training_results.zip`, `stockmixer_training_results.zip`. All four must show 18/18 configurations before evaluation. Do not install/downgrade numerical libraries in a running Kaggle kernel. The informational `requirements-kaggle.txt` is not installed by the notebooks.

### Kaggle testing and local portfolio

```powershell
python scripts/package_testing_data.py
```

Attach `stock_testing_input.zip` and all four complete training result archives to `notebooks/evaluate_models.ipynb` in a fresh Kaggle session (GPU recommended). The notebook merges 72 jobs, predicts 72 test files without fitting, evaluates, runs volatility robustness, Rank IC, and overfitting summaries, and generates charts. Download `stock_evaluation_results.zip` to `kaggle/results/`.

```powershell
python scripts/merge_evaluation_results.py
python scripts/portfolio_optimization.py
python scripts/select_model.py
python scripts/export_model.py
```

`merge_training_results.py` is used inside the evaluation notebook; there is no need to run it locally first. `merge_evaluation_results.py` is for new-schema results tied to the new input manifest; `import_saved_results.py` is for the previously completed historical archive. Avoid mixing the two paths. Existing portfolio results are not replaced automatically. Back up any previously generated outputs before rerunning. `plot_forecast.py` is optional. Overfitting and Rank IC remain supporting analyses; no new research metrics or portfolio scenarios were added.

## Verification and limitations

All Python sources and notebook code cells were compiled and notebook schemas checked. The legacy import, architecture selection and export were exercised on the actual completed evaluation and portfolio ZIPs in a disposable workspace. The original model settings and binaries are preserved. New files, chart labels, package names and paths use descriptive names; legacy metadata is limited to compatibility and provenance. A synthetic panel verified training/test package separation and the CPU notebook preflight. A short CPU XGBoost fit was interrupted after one completed trial and successfully resumed from an extracted checkpoint folder to two completed trials. The normal 30-trial/600-round settings are unchanged in the delivered source. No full historical retraining, GPU training, or complete Kaggle evaluation run has been performed during migration. A naming-only migration does not establish bitwise training reproduction on a different environment. The original stock-universe selection and long-horizon overlap limitations still apply.
