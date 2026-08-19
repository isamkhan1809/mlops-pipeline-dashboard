"""
Streamlit MLOps Dashboard
Provides:
  - Experiment comparison with metric charts
  - Model registry browser
  - Live prediction tester
  - Retrain trigger
"""

import os
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent))

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "mlops-pipeline-demo")
API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(
    page_title="MLOps Pipeline Dashboard",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  [data-testid="stAppViewContainer"] { background: #0d1117; }
  [data-testid="stSidebar"]          { background: #161b22; }
  h1, h2, h3, h4                     { color: #9333ea !important; }
  .metric-card {
    background: #161b22;
    border: 1px solid #9333ea33;
    border-radius: 12px;
    padding: 16px 20px;
    margin: 6px 0;
  }
  .stDataFrame { background: #161b22 !important; }
</style>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🚀 MLOps Dashboard")
    st.markdown("---")
    page = st.radio(
        "Navigate",
        ["📊 Experiments", "🏆 Model Registry", "🔮 Live Predict", "🔄 Retrain"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown(f"**Tracking URI**  \n`{MLFLOW_TRACKING_URI}`")
    st.markdown(f"**Experiment**  \n`{EXPERIMENT_NAME}`")
    st.markdown(f"**API**  \n`{API_URL}`")


# ── Helpers ───────────────────────────────────────────────────────────────────
@st.cache_resource
def get_mlflow_client():
    import mlflow
    from mlflow.tracking import MlflowClient
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    return MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)


def load_runs() -> pd.DataFrame | None:
    try:
        import mlflow
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        exp = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
        if exp is None:
            return None
        runs = mlflow.search_runs(
            experiment_ids=[exp.experiment_id],
            order_by=["metrics.roc_auc DESC"],
        )
        return runs if not runs.empty else None
    except Exception as e:
        st.error(f"MLflow error: {e}")
        return None


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: Experiments
# ══════════════════════════════════════════════════════════════════════════════
if page == "📊 Experiments":
    st.title("Experiment Tracker")
    st.markdown("Compare all training runs across models and metrics.")

    runs = load_runs()
    if runs is None:
        st.warning("No runs found. Run `python src/train.py` to generate experiments.")
        st.stop()

    # Summary cards
    metric_cols = ["metrics.roc_auc", "metrics.f1_score",
                   "metrics.accuracy", "metrics.avg_precision"]
    available_metrics = [c for c in metric_cols if c in runs.columns]

    col1, col2, col3, col4 = st.columns(4)
    colmap = {
        "metrics.roc_auc": (col1, "Best ROC-AUC"),
        "metrics.f1_score": (col2, "Best F1"),
        "metrics.accuracy": (col3, "Best Accuracy"),
        "metrics.avg_precision": (col4, "Best Avg Precision"),
    }
    for metric, (col, label) in colmap.items():
        if metric in runs.columns:
            val = runs[metric].max()
            col.metric(label, f"{val:.4f}")

    st.markdown("---")

    # Runs table
    st.subheader("All Runs")
    display_cols = {
        "tags.mlflow.runName": "Run Name",
        "tags.model_type": "Model",
        "metrics.roc_auc": "ROC-AUC",
        "metrics.f1_score": "F1",
        "metrics.accuracy": "Accuracy",
        "metrics.precision": "Precision",
        "metrics.recall": "Recall",
        "metrics.train_time_seconds": "Train Time (s)",
        "status": "Status",
    }
    avail = {k: v for k, v in display_cols.items() if k in runs.columns}
    table = runs[list(avail.keys())].rename(columns=avail)
    st.dataframe(table, use_container_width=True, height=300)

    st.markdown("---")
    st.subheader("Metric Comparison")

    if "tags.model_type" in runs.columns and available_metrics:
        metric_choice = st.selectbox(
            "Select metric",
            [m.replace("metrics.", "") for m in available_metrics],
        )
        full_metric = f"metrics.{metric_choice}"

        fig = px.bar(
            runs,
            x="tags.model_type",
            y=full_metric,
            color="tags.model_type",
            text=full_metric,
            color_discrete_sequence=px.colors.sequential.Purples_r,
            template="plotly_dark",
            title=f"{metric_choice} by Model Type",
        )
        fig.update_traces(texttemplate="%{text:.4f}", textposition="outside")
        fig.update_layout(
            plot_bgcolor="#0d1117",
            paper_bgcolor="#0d1117",
            showlegend=False,
            xaxis_title="Model",
            yaxis_title=metric_choice,
        )
        st.plotly_chart(fig, use_container_width=True)

        # Scatter: ROC-AUC vs F1
        if "metrics.roc_auc" in runs.columns and "metrics.f1_score" in runs.columns:
            fig2 = px.scatter(
                runs,
                x="metrics.roc_auc",
                y="metrics.f1_score",
                color="tags.model_type",
                size="metrics.accuracy",
                hover_name="tags.model_type",
                color_discrete_sequence=["#9333ea", "#7c3aed", "#a855f7"],
                template="plotly_dark",
                title="ROC-AUC vs F1-Score (bubble size = Accuracy)",
            )
            fig2.update_layout(paper_bgcolor="#0d1117", plot_bgcolor="#0d1117")
            st.plotly_chart(fig2, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: Model Registry
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🏆 Model Registry":
    st.title("Model Registry")
    st.markdown("Browse registered models and their versions.")

    try:
        client = get_mlflow_client()
        registered_models = client.search_registered_models()

        if not registered_models:
            st.info("No registered models. Run `python src/register.py` to register models.")
        else:
            for rm in registered_models:
                with st.expander(f"📦 {rm.name}", expanded=True):
                    versions = client.get_latest_versions(rm.name)
                    if versions:
                        rows = []
                        for v in versions:
                            rows.append({
                                "Version": v.version,
                                "Stage": v.current_stage,
                                "Run ID": v.run_id[:8] + "…",
                                "Status": v.status,
                                "Created": v.creation_timestamp,
                            })
                        st.dataframe(pd.DataFrame(rows), use_container_width=True)

                        # Stage transition
                        st.markdown("**Promote version:**")
                        pcol1, pcol2, pcol3 = st.columns(3)
                        version_to_promote = pcol1.selectbox(
                            "Version", [v.version for v in versions], key=f"ver_{rm.name}"
                        )
                        stage_target = pcol2.selectbox(
                            "Target stage",
                            ["Staging", "Production", "Archived"],
                            key=f"stage_{rm.name}",
                        )
                        if pcol3.button("Promote", key=f"btn_{rm.name}"):
                            client.transition_model_version_stage(
                                name=rm.name,
                                version=version_to_promote,
                                stage=stage_target,
                                archive_existing_versions=(stage_target == "Production"),
                            )
                            st.success(f"Promoted {rm.name} v{version_to_promote} → {stage_target}")
                            st.rerun()
    except Exception as e:
        st.error(f"Registry error: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: Live Predict
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔮 Live Predict":
    st.title("Live Prediction Tester")
    st.markdown("Send feature vectors to the model serving API.")

    # Check API health
    try:
        r = requests.get(f"{API_URL}/health", timeout=3)
        health = r.json()
        if health["model_loaded"]:
            st.success(f"API Online — Model: `{health['model_name']}` v{health['model_version']} ({health['model_stage']})")
        else:
            st.warning("API online but no model loaded.")
    except Exception:
        st.error(f"API not reachable at `{API_URL}`. Start with: `uvicorn src.serve:app`")

    st.markdown("---")
    st.subheader("Feature Input")

    col1, col2 = st.columns(2)
    with col1:
        age = st.slider("age (normalized)", -3.0, 3.0, 0.0, 0.1)
        income = st.slider("income (normalized)", -3.0, 3.0, 0.5, 0.1)
        credit_score = st.slider("credit_score (normalized)", -3.0, 3.0, 1.0, 0.1)
        num_accounts = st.slider("num_accounts (normalized)", -3.0, 3.0, 0.0, 0.1)
        balance = st.slider("balance (normalized)", -3.0, 3.0, 0.3, 0.1)
    with col2:
        months_active = st.slider("months_active (normalized)", -3.0, 3.0, -0.5, 0.1)
        num_transactions = st.slider("num_transactions (normalized)", -3.0, 3.0, 0.8, 0.1)
        avg_transaction = st.slider("avg_transaction (normalized)", -3.0, 3.0, -0.1, 0.1)
        num_late_payments = st.slider("num_late_payments (normalized)", -3.0, 3.0, 1.2, 0.1)
        debt_ratio = st.slider("debt_ratio (normalized)", -3.0, 3.0, -0.3, 0.1)

    features = {
        "age": age, "income": income, "credit_score": credit_score,
        "num_accounts": num_accounts, "balance": balance,
        "months_active": months_active, "num_transactions": num_transactions,
        "avg_transaction": avg_transaction, "num_late_payments": num_late_payments,
        "debt_ratio": debt_ratio,
        **{f"feature_{i}": 0.0 for i in range(10)},
    }

    if st.button("🔮 Predict", type="primary"):
        try:
            resp = requests.post(
                f"{API_URL}/predict",
                json={"features": [features]},
                timeout=10,
            )
            result = resp.json()
            pred = result["predictions"][0]
            prob = result["probabilities"][0]

            st.markdown("---")
            rcol1, rcol2 = st.columns(2)
            rcol1.metric("Prediction", "High Risk 🔴" if pred == 1 else "Low Risk 🟢")
            rcol2.metric("Probability", f"{prob:.2%}")

            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob * 100,
                title={"text": "Risk Score"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#9333ea"},
                    "steps": [
                        {"range": [0, 30], "color": "#1a1a2e"},
                        {"range": [30, 70], "color": "#16213e"},
                        {"range": [70, 100], "color": "#0f3460"},
                    ],
                    "threshold": {
                        "line": {"color": "#9333ea", "width": 4},
                        "thickness": 0.75,
                        "value": 50,
                    },
                },
            ))
            fig.update_layout(
                paper_bgcolor="#0d1117",
                font={"color": "#ffffff"},
                height=300,
            )
            st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.error(f"Prediction failed: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: Retrain
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔄 Retrain":
    st.title("Automated Retraining")
    st.markdown("Trigger the full retrain → evaluate → promote pipeline.")

    models_to_train = st.multiselect(
        "Select models to retrain",
        ["logistic_regression", "random_forest", "xgboost"],
        default=["logistic_regression", "random_forest", "xgboost"],
    )
    promote_best = st.checkbox("Auto-promote best model to Production", value=True)

    if st.button("🚀 Start Retraining", type="primary"):
        try:
            resp = requests.post(
                f"{API_URL}/retrain",
                json={"models": models_to_train, "promote_best": promote_best},
                timeout=10,
            )
            result = resp.json()
            st.success(f"Retraining started! Status: {result['status']}")
            st.json(result)
        except Exception as e:
            st.error(f"Could not trigger retraining: {e}\n\nMake sure the API server is running.")

    st.markdown("---")
    st.subheader("Or run locally:")
    st.code("python src/retrain.py --models logistic_regression random_forest xgboost", language="bash")
    st.code("python src/retrain.py --metric f1_score --no-promote", language="bash")
