# Turbofan Engine Remaining Useful Life (RUL) Prediction

Predicting how many more cycles (flights) a jet engine can run before it fails, using NASA's simulated
C-MAPSS FD001 sensor data. The project compares Random Forest, XGBoost and an LSTM, tests whether the
comparison was fair, and includes a small Streamlit app.

**Main finding:** at first the LSTM beat XGBoost clearly (RMSE 14.9 vs 19.6 cycles). I then checked whether that
was a fair fight. With tuning and the same 30 cycles of history, XGBoost reached 15.9 against 15.3 for the LSTM
(means over 5 seeds), which is **no clear difference** on 100 test engines. The history given to the model mattered
more than the type of model.

## The problem

If an engine is serviced too early, money is wasted. If it is serviced too late, it can fail. Good RUL
predictions help to plan maintenance at the right moment. Late predictions are the dangerous ones, so this
project also uses a score that punishes them more.

## The data

FD001 is one of four datasets in NASA's C-MAPSS collection.

- 100 training engines, recorded until they fail
- 100 test engines, recorded until some time *before* failure, with the true RUL in a separate file
- 3 operating settings and 21 sensor readings per cycle
- one operating condition and one type of fault

> A. Saxena, K. Goebel, D. Simon, and N. Eklund, "Damage Propagation Modeling for Aircraft Engine
> Run-to-Failure Simulation", in the Proceedings of the 1st International Conference on Prognostics and
> Health Management (PHM08), Denver CO, Oct 2008.

## Method

1. **Explore:** 7 sensors are nearly constant and are dropped. The other 14 are used by the models.
2. **Label:** RUL = last cycle of the engine minus current cycle, capped at 125, because early in life the
   sensors show almost no wear.
3. **Scale:** a MinMaxScaler is fitted on the training data only.
4. **Baselines:** Random Forest and XGBoost use the current readings plus rolling means over 5 and 10 cycles.
5. **LSTM:** two LSTM layers (64 and 32 units) read windows of 30 cycles. 20 whole training engines are held
   out for early stopping.
6. **Evaluate:** each model predicts the RUL at the last recorded cycle of every test engine.

7. **Challenge the result:** tune XGBoost with cross-validation split by engine, give it 30 cycles of history,
   repeat with 5 random seeds, and study the worst predictions.

Features and settings were chosen using training engines only.

## Results

### First comparison: untuned models, one seed

Lower is better for every metric. The numbers come from `reports/metrics.json`, and a test checks that this
table matches that file.

| Model | RMSE | MAE | NASA score |
|---|---|---|---|
| Random Forest | 20.44 | 14.80 | 1,445 |
| XGBoost | 19.60 | 14.04 | 1,410 |
| **LSTM** | **14.86** | **11.15** | **378** |

- **RMSE / MAE:** size of the error in cycles.
- **NASA score:** sum over all engines, where late predictions cost more than early ones.

Here the LSTM wins, mainly because it avoids the very late predictions the tree models make for a few engines. It is
also much more accurate close to failure. All three models are vague for healthy engines.

![Predicted vs true RUL for the three models](reports/figures/comparison_predicted_vs_true.png)

![Error distribution of the three models](reports/figures/comparison_error_distribution.png)

### Fair comparison: tuned XGBoost, equal history, five seeds

Mean over 5 random seeds, with the lowest and highest RMSE in brackets. "Basic" uses averages over 5 and 10 cycles.
"History" adds the average, spread and change over 30 cycles, the same amount of history the LSTM sees.

| Model | RMSE | MAE | NASA score |
|---|---|---|---|
| XGBoost, basic, tuned | 18.93 (18.82 to 19.04) | 13.36 | 1,157 |
| XGBoost, history, tuned | 15.87 (15.75 to 15.94) | 11.64 | 471 |
| LSTM | 15.26 (14.86 to 15.43) | 11.41 | 442 |

![RMSE of each model for five random seeds](reports/figures/challenge_seeds.png)

- **Tuning alone was not enough.** XGBoost with basic features stays clearly behind the LSTM.
- **History closed most of the gap.** The remaining difference is too small to call a winner (bootstrap over the test
  engines, see notebook 05).
- **Some engines fool every model.** Many of the worst errors come from engines that look healthier, or more worn, than
  training engines with the same RUL.

## Install

You need Python 3.10 to 3.12 and [Git](https://git-scm.com/). Commands are for Windows PowerShell, run from the project
folder.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Then download [CMAPSSData.zip from NASA](https://data.nasa.gov/docs/legacy/CMAPSSData.zip), extract it, and put
`train_FD001.txt`, `test_FD001.txt` and `RUL_FD001.txt` directly in `data/`.

## Run

The data and trained models are not stored in the repository, so run the notebooks **in this order** first.
This trains and saves the models.

```powershell
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb notebooks/02_baselines.ipynb notebooks/03_lstm.ipynb notebooks/04_evaluation.ipynb notebooks/05_challenge.ipynb
```

Notebook 05 reads the saved results of five LSTM trainings from `reports/lstm_seeds/`. To train them again, run this
once for each seed (42, 1, 2, 3 and 4):

```powershell
.\.venv\Scripts\python.exe -m src.seed_study 42
```

Start the app:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Run the tests:

```powershell
.\.venv\Scripts\python.exe -m pytest
```

## Project structure

```text
app.py                    Streamlit app
notebooks/
  01_eda.ipynb            Exploring the data
  02_baselines.ipynb      Random Forest and XGBoost
  03_lstm.ipynb           LSTM
  04_evaluation.ipynb     Comparison of the three models
  05_challenge.ipynb      Fair rematch, random seeds and worst errors
src/
  data.py                 Load the files, add the RUL column
  preprocess.py           Drop constant sensors, scale
  features.py             Rolling mean and history features
  windows.py              30-cycle windows, split by engine
  metrics.py              RMSE, MAE and NASA score
  predict.py              Helpers for the app
  seed_study.py           Train the LSTM with different seeds
tests/                    pytest tests
reports/                  Saved results and figures
data/                     NASA files (not in git)
models/                   Trained models and scaler (not in git)
```

## Limitations

- The data is **simulated**. Real engines have more noise, missing values and different faults.
- Only **FD001** is used, the simplest of the four datasets (one operating condition, one fault type).
- The test set is small, so small differences between models cannot be trusted.
- Test scores had been seen before the history features were tried. A new test set would be stronger evidence.
- The LSTM was not tuned.
- RUL is capped at 125, so the models cannot see further ahead than that.
- The app's maintenance limits (30 and 15 cycles) are assumptions, not official rules.

## Future work

- Tune the LSTM too, using training engines only.
- Try FD002 to FD004, which have more operating conditions and fault types.
- Predict a range instead of one number, so that users can see how uncertain a prediction is.
- Train with a loss that punishes late predictions more.
