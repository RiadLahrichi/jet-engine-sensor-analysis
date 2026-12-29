import matplotlib.pyplot as plt
import streamlit as st

from model import LABELS, RUL_CAP, UNITS, train_and_evaluate

BLUE = "#2a78d6"
ORANGE = "#eb6834"
GREY = "#a3a29c"
DEFAULT_SENSORS = ["Ps30", "T50", "phi"]

plt.rcParams.update({
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#e6e5e1",
    "legend.frameon": False,
})


@st.cache_resource
def load_bundle():
    """Load NASA C-MAPSS FD001 data and train both models once."""
    return train_and_evaluate()


def wear_status(predicted_rul):
    """Map predicted remaining cycles to a simple wear status."""
    if predicted_rul <= 30:
        return "High Wear"
    if predicted_rul <= 80:
        return "Monitor"
    return "Healthy"


def plot_sensor_trajectories(engine_df, fleet_median, engine_id, selected_sensors):
    """Plot selected sensors over cycles against the training fleet median."""
    max_cycle = int(engine_df["cycle"].max())
    fig, axes = plt.subplots(
        len(selected_sensors), 1, figsize=(7.5, max(3.2, 2.6 * len(selected_sensors))), sharex=True, squeeze=False
    )
    axes = axes.ravel()

    for ax, sensor in zip(axes, selected_sensors):
        median_curve = fleet_median.loc[:max_cycle, sensor]
        ax.plot(median_curve.index, median_curve.values, color=GREY, linestyle="--", linewidth=1.8, label="Fleet median (training)")
        ax.plot(engine_df["cycle"], engine_df[sensor], color=BLUE, linewidth=2.0, label=f"Engine {engine_id}")
        ax.set_title(f"{sensor}: {LABELS[sensor]}")
        unit = UNITS[sensor]
        ax.set_ylabel(f"{sensor} ({unit})" if unit != "-" else LABELS[sensor])

    axes[0].legend(loc="best")
    axes[-1].set_xlabel("Flight cycle")
    fig.tight_layout()
    return fig


def plot_predicted_vs_true(test_rul, predictions, engine_id, model_name):
    """Plot predicted vs true RUL across all 100 test engines, highlighting the selected engine."""
    fig, ax = plt.subplots(figsize=(5.8, 5.4))
    ax.plot([0, 150], [0, 150], color="black", linestyle="--", linewidth=1.0, label="Perfect prediction")

    other = test_rul.index != engine_id
    ax.scatter(test_rul[other], predictions[other], s=28, color=BLUE, alpha=0.75, label="Other test engines")

    true_val = float(test_rul.loc[engine_id])
    pred_val = float(predictions.loc[engine_id])
    ax.scatter(
        [true_val], [pred_val], s=110, color=ORANGE, edgecolors="black", linewidths=1.0, zorder=5,
        label=f"Engine {engine_id} (true {true_val:.0f}, pred {pred_val:.1f})",
    )

    ax.set_xlim(0, 150)
    ax.set_ylim(0, 150)
    ax.set_aspect("equal")
    ax.set_xlabel("True cycles left (NASA)")
    ax.set_ylabel("Predicted cycles left")
    ax.set_title(f"{model_name} on the 100 test engines")
    ax.legend(loc="upper left")
    fig.tight_layout()
    return fig


def main():
    st.set_page_config(page_title="Jet engine sensor analysis", layout="wide")
    st.title("Jet engine sensor analysis (NASA C-MAPSS FD001)")
    st.caption(
        f"Inspect sensor trajectories and remaining useful life (RUL) predictions. "
        f"Training targets are capped at {RUL_CAP} cycles."
    )

    data = load_bundle()
    engine_ids = data["test_rul"].index.tolist()

    st.sidebar.header("Controls")
    engine_id = st.sidebar.selectbox("Test engine ID", engine_ids, index=0)
    model_name = st.sidebar.radio("Model", list(data["models"].keys()))
    selected_sensors = st.sidebar.multiselect(
        "Sensors to plot",
        data["sensors"],
        default=DEFAULT_SENSORS,
        format_func=lambda s: f"{s} ({LABELS[s]})",
    )

    model_metrics = data["metrics"][model_name]
    st.sidebar.divider()
    st.sidebar.subheader("Test set accuracy (100 engines)")
    st.sidebar.write(
        f"RMSE: **{model_metrics['rmse']:.1f} cycles**  \n"
        f"MAE: **{model_metrics['mae']:.1f} cycles**  \n"
        f"Within 20 cycles: **{model_metrics['within_20']:.0f}%**"
    )

    engine_df = data["test"][data["test"]["engine"] == engine_id]
    recorded_cycles = int(engine_df["cycle"].max())
    pred_rul = float(data["predictions"][model_name].loc[engine_id])
    true_rul = float(data["test_rul"].loc[engine_id])
    error = pred_rul - true_rul
    status = wear_status(pred_rul)

    cols = st.columns(5)
    cols[0].metric("Recorded cycles", f"{recorded_cycles}")
    cols[1].metric("Predicted RUL", f"{pred_rul:.1f} cycles")
    cols[2].metric("Actual RUL (NASA)", f"{true_rul:.0f} cycles")
    cols[3].metric("Prediction error", f"{error:+.1f} cycles")
    cols[4].metric("Status", status)
    st.caption("Status thresholds from predicted RUL: Healthy (> 80 cycles), Monitor (31 to 80), High Wear (<= 30).")

    left, right = st.columns([1.3, 1])
    with left:
        st.subheader(f"Engine {engine_id} sensor trajectories")
        if selected_sensors:
            fig_sensors = plot_sensor_trajectories(engine_df, data["fleet_median"], engine_id, selected_sensors)
            st.pyplot(fig_sensors)
            plt.close(fig_sensors)
        else:
            st.info("Select at least one sensor in the sidebar to plot.")

    with right:
        st.subheader("Predicted vs true RUL")
        fig_scatter = plot_predicted_vs_true(data["test_rul"], data["predictions"][model_name], engine_id, model_name)
        st.pyplot(fig_scatter)
        plt.close(fig_scatter)


if __name__ == "__main__":
    main()
