# Project rules

Student portfolio project for a Data Science internship: Remaining Useful Life
(RUL) prediction on the NASA C-MAPSS FD001 turbofan dataset.

## Rules (follow in every session)

- Python 3.10 to 3.12. Always use the interpreter in `.venv` (the system default may be newer).
- Libraries: pandas, numpy, scikit-learn, xgboost, tensorflow (Keras), matplotlib,
  joblib, streamlit, jupyter, nbconvert, pytest.
- Seed everything with 42. Use pathlib paths (the user is on Windows).
- Fit scalers on training data only. Split validation data by engine, never by row.
- NEVER invent or hard-code results. Every number in the notebooks, README and app
  must come from code that was actually run.
- Never generate fake data. If a file in `data/` is missing, stop and tell the user.
- Write for a beginner: markdown cells before each step explaining what we do and why
  in simple words, and a short "What this tells us" note after each chart or result.
- Every function gets a docstring. Keep code simple and readable over clever.

## Way of working

Do ONE phase at a time. After each phase: run the code, fix errors, show the real
output in a few lines, explain what to understand from it, then STOP and wait for
the user to say "next".

## Phases

### 1. Setup and EDA
- Install requirements and verify imports.
- `notebooks/01_eda.ipynb`: dataset shapes, number of engines in train and test,
  histogram of cycles per training engine, 6 sensors vs cycle for 3 engines, sensors
  with near-zero standard deviation (candidates to drop), and a written conclusion on
  which sensors trend up, down or stay flat.

### 2. Preprocessing (`src/preprocess.py`, `tests/`)
- Drop the constant sensors found in EDA (keep the list in one place).
- RUL labels for train: max cycle of that engine minus current cycle, capped at 125.
- Fit a MinMaxScaler on training data only, save to `models/scaler.joblib`, apply to test.
- pytest tests: RUL values and the cap, scaler fitted on train only, shapes.

### 3. Baselines (`src/features.py`, `notebooks/02_baselines.ipynb`)
- Per-engine rolling mean features (windows 5 and 10), no leakage across engines.
- Train Random Forest and XGBoost on all training rows. Evaluate on the LAST row of
  each test engine against `RUL_FD001.txt`.
- Metrics: RMSE, MAE and NASA score. With d = predicted - true, sum
  exp(-d/13) - 1 if d < 0, else exp(d/10) - 1.
- Plot predicted vs true RUL. Save models to `models/`, metrics to `reports/metrics.json`.

### 4. LSTM (`src/windows.py`, `notebooks/03_lstm.ipynb`)
- Sliding windows of 30 cycles per engine, predicting RUL at the window's last cycle.
  Test engines with fewer than 30 cycles: pad by repeating the first row. Evaluate on
  the last window of each test engine.
- Keras: 2 LSTM layers (64, then 32 units), dropout 0.2, dense output. Hold out 20
  training engines for validation. EarlyStopping, patience 10, restore best weights.
- Plot training and validation loss. Same three metrics. Save `models/lstm.keras` and
  add the metrics to `reports/metrics.json`.

### 5. Comparison (`notebooks/04_evaluation.ipynb`)
- One table comparing Random Forest, XGBoost and LSTM (RMSE, MAE, NASA score),
  predicted vs true plots and an error distribution plot, saved to `reports/figures/`.
- Honest conclusion: which model wins and by how much. If the LSTM does not beat
  XGBoost, say so plainly.

### 6. App and docs
- `app.py` (Streamlit): pick a test engine, show its sensor trends, the predicted RUL
  from the best saved model, and a status (healthy; plan maintenance if under 30
  cycles; urgent if under 15). State in the app that these thresholds are assumptions.
- `README.md`: problem, dataset with citation (NASA C-MAPSS, Saxena et al., PHM08),
  method, results table filled from `reports/metrics.json`, key charts, install and run
  steps, project structure, limitations (simulated data, FD001 only), future work.
- `NOTES.md`: add "Interview questions I must be able to answer" with these questions
  and NO answers: What is RUL and why cap it at 125? Why fit the scaler on train only?
  Why split validation by engine? Why windows and an LSTM? Did the LSTM beat XGBoost
  and why or why not? Why does the NASA score punish late predictions more? What would
  I do with more time?
- Execute all notebooks: `jupyter nbconvert --to notebook --execute --inplace`.

### 7. Challenge the result (`src/seed_study.py`, `notebooks/05_challenge.ipynb`)
- Tune XGBoost with cross-validation split by engine, give it 30 cycles of history, compare 5 seeds,
  and study the worst errors. Report honestly if the LSTM no longer clearly wins.

### Finish
Print the final results table, the list of files created, the command to run the
Streamlit app, and anything that did not work or needs the user's attention.
