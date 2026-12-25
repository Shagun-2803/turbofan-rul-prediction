"""Streamlit app: explore a test engine and see its predicted Remaining Useful Life.

Run from the project folder with:  python -m streamlit run app.py
"""

import matplotlib.pyplot as plt
import streamlit as st

from src.data import RUL_CAP, load_fd001
from src.predict import (
    MAINTENANCE_BELOW, URGENT_BELOW, best_model_name, get_status, load_metrics, load_model, predict_rul,
)
from src.preprocess import FEATURE_COLUMNS

DEFAULT_SENSORS = ["sensor_4", "sensor_11", "sensor_7", "sensor_12"]


@st.cache_data
def get_data():
    """Load the test engines and their true RUL once, then reuse them."""
    _, test, test_rul = load_fd001()
    return test, test_rul.set_index("engine_id")["RUL"]


@st.cache_data
def get_predictions(name):
    """Predict all test engines once with the given model, then reuse the result."""
    test, _ = get_data()
    return predict_rul(name, load_model(name), test)


def plot_sensor(engine, sensor):
    """Return a chart of one sensor: raw readings plus a 10-cycle rolling mean."""
    fig, ax = plt.subplots(figsize=(5, 2.8))
    ax.plot(engine["cycle"], engine[sensor], color="#b0b0b0", linewidth=1, label="Reading")
    ax.plot(engine["cycle"], engine[sensor].rolling(10, min_periods=1).mean(),
            color="#257de0", linewidth=2, label="10-cycle average")
    ax.set_title(sensor)
    ax.set_xlabel("Cycle")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def show_status(rul):
    """Show a coloured message for the engine's status."""
    status = get_status(rul)
    if status == "urgent":
        st.error(f"**Urgent:** fewer than {URGENT_BELOW} cycles predicted.", icon="🚨")
    elif status == "plan maintenance":
        st.warning(f"**Plan maintenance:** fewer than {MAINTENANCE_BELOW} cycles predicted.", icon="🔧")
    else:
        st.success(f"**Healthy:** {MAINTENANCE_BELOW} or more cycles predicted.", icon="✅")


def main():
    """Draw the page."""
    st.set_page_config(page_title="Engine RUL prediction", page_icon="✈️")
    st.title("How long will this engine last?")
    st.write("Predicts the **Remaining Useful Life (RUL)**: the number of cycles (flights) a "
             "simulated NASA turbofan engine has left before it fails.")

    try:
        test, true_rul = get_data()
        metrics = load_metrics()
        model_name = best_model_name(metrics)
        with st.spinner("Loading the model..."):
            predictions = get_predictions(model_name)
    except (FileNotFoundError, ValueError) as error:
        st.error("Data or model files are missing. Follow the setup steps in README.md first.")
        st.code(str(error))
        st.stop()

    engine_id = st.selectbox("Choose a test engine", sorted(predictions))
    engine = test[test["engine_id"] == engine_id]
    rul = predictions[engine_id]

    left, right = st.columns(2)
    left.metric("Predicted RUL", f"{rul:.1f} cycles")
    right.metric("Cycles recorded so far", len(engine))
    show_status(rul)
    st.caption(f"These limits ({MAINTENANCE_BELOW} and {URGENT_BELOW} cycles) are **assumptions** made for this "
               "project. They are not official maintenance rules.")

    with st.expander("Show the true answer"):
        difference = round(rul - true_rul[engine_id], 1) + 0.0  # adding 0.0 turns "-0.0" into "0.0"
        st.write(f"True RUL: **{true_rul[engine_id]} cycles**. "
                 f"The prediction is off by {difference:+.1f} cycles "
                 "(plus means too late, minus means too early).")

    st.subheader("Sensor trends")
    sensors = st.multiselect("Sensors to show", FEATURE_COLUMNS, default=DEFAULT_SENSORS)
    columns = st.columns(2)
    for position, sensor in enumerate(sensors):
        fig = plot_sensor(engine, sensor)
        columns[position % 2].pyplot(fig)
        plt.close(fig)

    st.subheader("About the model")
    st.write(f"Model: **{model_name}**, the one with the lowest RMSE in `reports/metrics.json`. On the "
             f"{len(true_rul)} test engines its average error (MAE) is "
             f"{metrics[model_name]['MAE']:.1f} cycles, so treat each prediction as an estimate. "
             f"It was trained with RUL capped at {RUL_CAP}, so it cannot tell apart engines "
             "that have more life left than that.")


if __name__ == "__main__":
    main()
