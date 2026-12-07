"""Streamlit Web Application for Student Dropout Risk (XGBoost + SHAP + Guardrailed RAG)."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import pipeline as pl

APP_DIR = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Student Dropout Risk — ML & Guardrailed RAG",
    page_icon="🎓",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Cached Loaders (prevent re-running heavy steps on every UI click)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading dataset...")
def load_csv_from_path(path_str: str, mtime: float) -> pd.DataFrame:
    _ = mtime
    return pd.read_csv(path_str)


@st.cache_data(show_spinner="Reading uploaded CSV...")
def load_csv_from_bytes(file_bytes: bytes) -> pd.DataFrame:
    from io import BytesIO

    return pd.read_csv(BytesIO(file_bytes))


@st.cache_resource(show_spinner="Creating zero-leakage splits and student narratives...")
def get_splits(dataset_id: str, sample_size: int, _df: pd.DataFrame) -> Dict[str, Any]:
    _ = dataset_id
    return pl.prepare_splits(_df, sample_size=sample_size, eval_per_class=10, random_state=42)


@st.cache_resource(show_spinner="Loading HuggingFace embedding model...")
def get_embedding_model(embed_slot: str):
    return pl.load_embedding_model(embed_slot)


@st.cache_resource(show_spinner="Building/loading FAISS vector index...")
def get_faiss_index(
    dataset_id: str,
    embed_slot: str,
    sample_size: int,
    _documents,
    force_rebuild: bool = False,
):
    embed_model = get_embedding_model(embed_slot)
    storage_root = str(APP_DIR / "rag_storage" / dataset_id[:12])
    return pl.build_or_load_faiss_index(
        embed_slot=embed_slot,
        embed_model=embed_model,
        documents=_documents,
        storage_root=storage_root,
        sample_size=sample_size,
        force_rebuild=force_rebuild,
    )


@st.cache_resource(show_spinner="Training XGBoost baselines & computing SHAP values...")
def get_xgb_bundle(dataset_id: str, sample_size: int, _df: pd.DataFrame) -> Dict[str, Any]:
    splits = get_splits(dataset_id, sample_size, _df)
    return pl.train_xgboost_baselines(
        df=_df,
        sample_df=splits["sample_df"],
        eval_test_df=splits["eval_test_df"],
        random_state=42,
    )


def get_default_api_key() -> str:
    env_key = os.environ.get("KENARI_API_KEY", "")
    if env_key:
        return env_key
    try:
        return str(st.secrets.get("KENARI_API_KEY", ""))
    except Exception:
        return ""


# ---------------------------------------------------------------------------
# Chart Builders
# ---------------------------------------------------------------------------
def plot_local_shap(top_shap: pd.Series):
    ordered = top_shap.iloc[::-1]
    colors = ["#EF4444" if v > 0 else "#10B981" for v in ordered.values]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.barh(ordered.index, ordered.values, color=colors)
    ax.axvline(0, color="#6B7280", linewidth=1)
    ax.set_xlabel("SHAP Impact on Dropout Risk (+ increases risk, − reduces risk)")
    ax.set_title("Top Local Risk & Protective Drivers (XGBoost + SHAP)")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    return fig


def plot_global_shap(mean_abs_shap: pd.Series):
    top10 = mean_abs_shap.tail(10)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.barh(top10.index, top10.values, color="#10B981")
    ax.set_xlabel("Mean |SHAP value| (Impact on Dropout Risk)")
    ax.set_title("Top 10 Global Dropout Drivers (XGBoost + SHAP)")
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    plt.tight_layout()
    return fig


def plot_2x2_matrix(results_2x2_df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    labels_2x2 = [
        f"{r['Combination']}\n{r['LLM']}\n+ {str(r['Embedding']).replace('all-', '')}"
        for _, r in results_2x2_df.iterrows()
    ]
    x = np.arange(len(labels_2x2))
    w = 0.25

    axes[0].bar(x - w, results_2x2_df["Accuracy"], w, label="Accuracy", color="#2563EB")
    axes[0].bar(x, results_2x2_df["F1-Score"], w, label="F1-Score", color="#10B981")
    if "Faithfulness" in results_2x2_df.columns:
        axes[0].bar(x + w, results_2x2_df["Faithfulness"], w, label="Faithfulness", color="#F59E0B")
    axes[0].set_ylim(0, 1.15)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels_2x2, fontsize=9)
    axes[0].set_ylabel("Score")
    axes[0].set_title("2×2 RAG Matrix: Accuracy, F1-Score & Faithfulness")
    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.5)

    bar_colors = ["#93C5FD", "#3B82F6", "#FCD34D", "#F59E0B"][: len(labels_2x2)]
    bars = axes[1].bar(labels_2x2, results_2x2_df["Avg Latency (s)"], color=bar_colors, width=0.5)
    axes[1].set_ylabel("Avg Latency per Student (seconds)")
    axes[1].set_title("2×2 RAG Matrix: Inference Speed")
    axes[1].tick_params(axis="x", labelsize=9)
    axes[1].grid(axis="y", linestyle="--", alpha=0.5)
    for bar, val in zip(bars, results_2x2_df["Avg Latency (s)"]):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            val * 1.03 if val > 0 else 0.02,
            f"{val:.2f}s",
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    plt.tight_layout()
    return fig


def plot_master_and_shap(master_df: pd.DataFrame, mean_abs_shap: pd.Series):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    methods = master_df["Method"].tolist()
    palette = ["#1D4ED8", "#60A5FA", "#8B5CF6", "#FDE68A", "#FBBF24", "#F59E0B", "#D97706"]
    colors = [palette[i % len(palette)] for i in range(len(methods))]

    axes[0].barh(methods[::-1], master_df["F1-Score"].iloc[::-1], color=colors[::-1])
    axes[0].set_xlim(0, 1.12)
    axes[0].set_xlabel("F1-Score (Unseen Test Students)")
    axes[0].set_title("Master Comparison: F1-Score Across All Approaches")
    axes[0].grid(axis="x", linestyle="--", alpha=0.5)
    for idx_b, val in enumerate(master_df["F1-Score"].iloc[::-1]):
        axes[0].text(val + 0.02, idx_b, f"{val:.1%}", va="center", fontweight="bold", fontsize=9)

    top10_shap = mean_abs_shap.tail(10)
    axes[1].barh(top10_shap.index, top10_shap.values, color="#10B981")
    axes[1].set_xlabel("Mean |SHAP value| (Impact on Dropout Risk)")
    axes[1].set_title("Top 10 Dropout Drivers (XGBoost + SHAP)")
    axes[1].grid(axis="x", linestyle="--", alpha=0.5)

    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Sidebar Configuration
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("⚙️ Configuration")

    st.subheader("1. Kenari.id API Key")
    api_key = st.text_input(
        "API Key (kn-...)",
        value=get_default_api_key(),
        type="password",
        help="Required for LLM predictions, Guardrailed RAG Q&A, and the 2×2 benchmark. XGBoost & SHAP work offline without a key.",
    )
    if st.button("Test Kenari.id Connection", use_container_width=True):
        if not api_key:
            st.warning("Enter your Kenari.id API key first.")
        else:
            with st.spinner("Testing LLM A & LLM B connections..."):
                try:
                    replies = pl.test_kenari_connections(api_key)
                    for model_label, reply in replies.items():
                        st.success(f"{model_label}: `{reply}`")
                except Exception as exc:
                    st.error(f"Connection failed: {exc}")

    st.divider()
    st.subheader("2. Student Dataset")
    candidate_paths = [
        APP_DIR / "student_dropout_risk_2026.csv",
        Path("student_dropout_risk_2026.csv"),
    ]
    default_csv = next((p for p in candidate_paths if p.exists()), None)
    uploaded_csv = st.file_uploader(
        "Upload `student_dropout_risk_2026.csv`",
        type=["csv"],
        help="Or place student_dropout_risk_2026.csv next to app.py for automatic loading.",
    )

    df: Optional[pd.DataFrame] = None
    dataset_id = ""
    data_source_label = ""
    if uploaded_csv is not None:
        raw_bytes = uploaded_csv.getvalue()
        dataset_id = hashlib.sha256(raw_bytes).hexdigest()
        df = load_csv_from_bytes(raw_bytes)
        data_source_label = f"Uploaded: `{uploaded_csv.name}`"
    elif default_csv is not None:
        resolved = default_csv.resolve()
        mtime = resolved.stat().st_mtime
        dataset_id = hashlib.sha256(f"{resolved}:{mtime}".encode()).hexdigest()
        df = load_csv_from_path(str(resolved), mtime)
        data_source_label = f"Local file: `{default_csv.name}`"

    if df is not None:
        st.caption(f"Loaded {data_source_label} ({len(df):,} rows)")
    else:
        st.info("Place `student_dropout_risk_2026.csv` in the project folder or upload it above.")

    st.divider()
    st.subheader("3. Active RAG Settings")
    llm_slot = st.selectbox(
        "LLM Model",
        options=list(pl.LLM_LABELS.keys()),
        format_func=lambda k: f"{k} — {pl.LLM_LABELS[k]}",
    )
    embed_slot = st.selectbox(
        "Embedding Model",
        options=list(pl.EMBED_LABELS.keys()),
        format_func=lambda k: f"{k} — {pl.EMBED_LABELS[k]}",
    )
    top_k = st.slider("FAISS Retrieval Top-K", min_value=2, max_value=10, value=5)
    sample_size = st.number_input(
        "FAISS KB Sample Size",
        min_value=50,
        max_value=2000,
        value=300,
        step=50,
        help="Number of historical records indexed in FAISS (matches SAMPLE_SIZE=300 in Colab).",
    )


# ---------------------------------------------------------------------------
# Main Header & Dataset Gate
# ---------------------------------------------------------------------------
st.title("🎓 Student Dropout Risk — Early Warning & Guardrailed RAG")
st.caption(
    "NLP Group 2 • Combines Discriminative ML (XGBoost + SHAP), Zero-Shot LLM, "
    "and FAISS-backed Guardrailed RAG (Kenari.id LLMs + Local HuggingFace Embeddings)."
)

if df is None:
    st.warning(
        "No dataset loaded yet. Upload `student_dropout_risk_2026.csv` in the sidebar "
        "(or place it in the same directory as `app.py`) to activate the app."
    )
    st.stop()

missing_cols = pl.validate_dataset(df)
if missing_cols:
    st.error(f"Dataset is missing required columns: {', '.join(missing_cols)}")
    st.stop()

splits = get_splits(dataset_id, int(sample_size), df)
xgb_bundle = get_xgb_bundle(dataset_id, int(sample_size), df)


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_predict, tab_chat, tab_bench, tab_explore = st.tabs(
    [
        "🔍 Predict Single Student",
        "💬 Guardrailed RAG Chat",
        "📊 2×2 Benchmark & SHAP",
        "🗂️ Dataset & KB Explorer",
    ]
)


# ===========================================================================
# TAB 1: Predict Single Student
# ===========================================================================
with tab_predict:
    st.subheader("Interactive Student Dropout Risk Predictor")
    st.write(
        "Test an unseen student from the held-out evaluation set or enter custom metrics "
        "to compare **XGBoost + SHAP**, **Zero-Shot LLM**, and **RAG-Augmented LLM** side by side."
    )

    eval_df = splits["eval_test_df"].reset_index(drop=True)
    mode = st.radio(
        "Input Mode",
        ["Pick from Held-Out Unseen Students (20)", "Enter Custom Student Profile"],
        horizontal=True,
    )

    actual_label: Optional[int] = None
    if mode == "Pick from Held-Out Unseen Students (20)":
        options = [
            f"#{i + 1} — Student ID {int(r['person_id'])} ({r['course_type']}, GPA2={r['gpa_semester_2']}, Att={r['attendance_rate']}%)"
            for i, (_, r) in enumerate(eval_df.iterrows())
        ]
        chosen_idx = st.selectbox("Select an unseen test student", range(len(options)), format_func=lambda i: options[i])
        selected_row = eval_df.iloc[chosen_idx]
        student_data = selected_row.to_dict()
        actual_label = int(selected_row["dropout"])

        with st.expander("View Selected Student Narrative (Outcome Hidden from Models)", expanded=True):
            st.write(pl.format_student_profile(student_data, include_outcome=False))
    else:
        # Derive valid categorical choices dynamically from loaded dataset
        default_row = df.iloc[0]
        genders = sorted(df["gender"].dropna().astype(str).unique().tolist())
        nationalities = sorted(df["nationality"].dropna().astype(str).unique().tolist())
        course_types = sorted(df["course_type"].dropna().astype(str).unique().tolist())
        study_modes = sorted(df["study_mode"].dropna().astype(str).unique().tolist())
        incomes = ["Low", "Middle", "High"]

        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("**Demographics & Enrollment**")
            person_id = st.number_input("Student ID", min_value=1, value=999999, step=1)
            age = st.number_input("Age", min_value=16, max_value=70, value=int(default_row["age"]))
            gender = st.selectbox("Gender", genders)
            nationality = st.selectbox("Nationality", nationalities)
            course_type = st.selectbox("Course Type", course_types)
            study_mode = st.selectbox("Study Mode", study_modes)
            semester = st.number_input("Semester", min_value=1, max_value=12, value=int(default_row["semester"]))

        with col2:
            st.markdown("**Financial & Employment**")
            family_income_level = st.selectbox("Family Income Level", incomes, index=1)
            scholarship_holder = st.selectbox("Scholarship Holder", [0, 1], format_func=lambda x: "Yes" if x else "No")
            tuition_up_to_date = st.selectbox("Tuition Up to Date", [1, 0], format_func=lambda x: "Up to date" if x else "Overdue")
            part_time_job = st.selectbox("Part-Time Job", [0, 1], format_func=lambda x: "Yes" if x else "No")
            weekly_work_hours = st.slider("Weekly Work Hours", 0, 50, 0 if part_time_job == 0 else 15)

            st.markdown("**Well-Being**")
            stress_level = st.slider("Stress Level (1–10)", 1.0, 10.0, float(default_row["stress_level"]), 0.5)
            satisfaction_score = st.slider("Satisfaction Score (1–10)", 1.0, 10.0, float(default_row["satisfaction_score"]), 0.5)
            sleep_hours = st.slider("Sleep Hours / Night", 2.0, 12.0, float(default_row["sleep_hours"]), 0.5)

        with col3:
            st.markdown("**Academic Performance**")
            gpa_semester_1 = st.slider("GPA Semester 1", 0.0, 4.0, float(default_row["gpa_semester_1"]), 0.05)
            gpa_semester_2 = st.slider("GPA Semester 2", 0.0, 4.0, float(default_row["gpa_semester_2"]), 0.05)
            units_enrolled = st.number_input("Units Enrolled", min_value=1, max_value=30, value=int(default_row["units_enrolled"]))
            units_passed = st.number_input("Units Passed", min_value=0, max_value=int(units_enrolled), value=min(int(default_row["units_passed"]), int(units_enrolled)))
            units_failed = st.number_input("Units Failed", min_value=0, max_value=30, value=max(0, int(units_enrolled) - int(units_passed)))
            attendance_rate = st.slider("Attendance Rate (%)", 0.0, 100.0, float(default_row["attendance_rate"]), 1.0)
            assignments_submitted_rate = st.slider("Assignments Submitted (%)", 0.0, 100.0, float(default_row["assignments_submitted_rate"]), 1.0)
            missed_deadlines = st.number_input("Missed Deadlines", min_value=0, max_value=30, value=int(default_row["missed_deadlines"]))

        # Start from dataset median/mode defaults so any extra dataset columns are preserved
        student_data = {}
        for col in df.columns:
            if col in ("person_id", "dropout"):
                continue
            if pd.api.types.is_numeric_dtype(df[col]):
                student_data[col] = float(df[col].median())
            else:
                student_data[col] = str(df[col].mode().iloc[0])

        student_data.update(
            {
                "person_id": int(person_id),
                "age": int(age),
                "gender": gender,
                "nationality": nationality,
                "course_type": course_type,
                "study_mode": study_mode,
                "semester": int(semester),
                "family_income_level": family_income_level,
                "scholarship_holder": int(scholarship_holder),
                "tuition_up_to_date": int(tuition_up_to_date),
                "part_time_job": int(part_time_job),
                "weekly_work_hours": float(weekly_work_hours if part_time_job == 1 else 0),
                "gpa_semester_1": float(gpa_semester_1),
                "gpa_semester_2": float(gpa_semester_2),
                "units_enrolled": int(units_enrolled),
                "units_passed": int(units_passed),
                "units_failed": int(units_failed),
                "attendance_rate": float(attendance_rate),
                "assignments_submitted_rate": float(assignments_submitted_rate),
                "missed_deadlines": int(missed_deadlines),
                "stress_level": float(stress_level),
                "satisfaction_score": float(satisfaction_score),
                "sleep_hours": float(sleep_hours),
            }
        )

    opt_col1, opt_col2 = st.columns(2)
    run_llms = opt_col1.checkbox(
        f"Also run Zero-Shot & RAG LLM ({pl.LLM_LABELS[llm_slot]} + {pl.EMBED_LABELS[embed_slot]})",
        value=bool(api_key),
        disabled=not bool(api_key),
        help="Enter your Kenari.id API key in the sidebar to enable LLM predictions.",
    )
    predict_clicked = opt_col2.button("🚀 Run Dropout Risk Prediction", type="primary", use_container_width=True)

    if predict_clicked:
        profile_text = pl.format_student_profile(student_data, include_outcome=False)

        xgb_res = pl.predict_single_xgboost(xgb_bundle, student_data)

        if actual_label is not None:
            actual_str = "DROPOUT" if actual_label == 1 else "RETAINED"
            st.info(f"**Ground Truth (Held-Out Test Label):** `{actual_str}`")

        m1, m2, m3 = st.columns(3)
        full_label = "DROPOUT" if xgb_res["pred_full"] == 1 else "RETAINED"
        small_label = "DROPOUT" if xgb_res["pred_300"] == 1 else "RETAINED"

        m1.metric(
            "XGBoost (Full)",
            full_label,
            delta=f"{xgb_res['prob_full']:.1%} risk",
            delta_color="inverse",
        )
        m2.metric(
            "XGBoost (1:1 Small, 300 rows)",
            small_label,
            delta=f"{xgb_res['prob_300']:.1%} risk",
            delta_color="inverse",
        )
        m3.metric("XGBoost Latency", f"{xgb_res['latency_ms']:.2f} ms")

        st.progress(min(1.0, max(0.0, xgb_res["prob_full"])), text=f"Predicted Dropout Probability (Full XGBoost): {xgb_res['prob_full']:.1%}")

        fig_local = plot_local_shap(xgb_res["top_shap"])
        st.pyplot(fig_local)
        plt.close(fig_local)

        if run_llms and api_key:
            st.divider()
            col_zs, col_rag = st.columns(2)

            with st.spinner("Running Zero-Shot LLM & RAG-Augmented LLM..."):
                try:
                    llm_obj = pl.build_llm(llm_slot, api_key)
                    embed_model = get_embedding_model(embed_slot)
                    faiss_index = get_faiss_index(dataset_id, embed_slot, int(sample_size), splits["documents"])

                    zs_res = pl.predict_zero_shot(llm_obj, profile_text)
                    rag_res = pl.predict_rag(
                        llm=llm_obj,
                        embed_model=embed_model,
                        index=faiss_index,
                        profile_text=profile_text,
                        top_k=int(top_k),
                    )

                    with col_zs:
                        zs_lbl = "DROPOUT" if zs_res["prediction"] == 1 else "RETAINED"
                        st.markdown(f"### Zero-Shot LLM (`{pl.LLM_LABELS[llm_slot]}`)")
                        st.metric("Prediction", zs_lbl, delta=f"{zs_res['latency']:.2f}s")
                        st.code(zs_res["raw_output"], language=None)

                    with col_rag:
                        rag_lbl = "DROPOUT" if rag_res["prediction"] == 1 else "RETAINED"
                        st.markdown(f"### RAG LLM (`{pl.LLM_LABELS[llm_slot]}` + `{pl.EMBED_LABELS[embed_slot]}`)")
                        st.metric("Prediction", rag_lbl, delta=f"{rag_res['latency']:.2f}s")
                        st.code(rag_res["raw_output"], language=None)

                    with st.expander(f"📚 Retrieved Top-{len(rag_res['source_nodes'])} Similar Historical Students"):
                        for idx_n, node in enumerate(rag_res["source_nodes"], 1):
                            st.markdown(f"**{idx_n}. Score: `{node['score']:.4f}`** — {node['text']}")
                except Exception as exc:
                    st.error(f"LLM prediction failed: {exc}")


# ===========================================================================
# TAB 2: Guardrailed RAG Chat Playground
# ===========================================================================
with tab_chat:
    st.subheader("Guardrailed Student Dataset Q&A")
    st.write(
        f"Active Engine: **`{pl.LLM_LABELS[llm_slot]}`** + **`{pl.EMBED_LABELS[embed_slot]}`** "
        f"(Top-{top_k} FAISS retrieval, `structured_answer_filtering=True`, strict dataset-only grounding)."
    )

    if not api_key:
        st.warning("Enter your Kenari.id API key in the sidebar to chat with the Guardrailed RAG engine.")
    else:
        if "rag_chat_history" not in st.session_state:
            st.session_state["rag_chat_history"] = []

        # Quick test prompt buttons (including Cell 5 on-topic, Cell 5 off-topic guardrail, and Cell 10 prompt)
        st.caption("Quick Test Prompts:")
        q_cols = st.columns(4)
        preset_prompt: Optional[str] = None
        if q_cols[0].button("STEM Dropout Patterns", use_container_width=True):
            preset_prompt = "What common academic or stress patterns appear among STEM students who dropped out?"
        if q_cols[1].button("Sleep, Stress & Deadlines", use_container_width=True):
            preset_prompt = "Compare the sleep hours, stress levels, and missed deadlines of retained vs. dropped-out students."
        if q_cols[2].button("Overdue Tuition Cases", use_container_width=True):
            preset_prompt = "Which retrieved students have overdue tuition and dropped out?"
        if q_cols[3].button("🛡️ Guardrail Test (Giraffe)", use_container_width=True):
            preset_prompt = "Describe a giraffe."

        if st.session_state["rag_chat_history"]:
            if st.button("Clear Chat History"):
                st.session_state["rag_chat_history"] = []
                st.rerun()

        for msg in st.session_state["rag_chat_history"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("sources"):
                    with st.expander(f"Retrieved Source Records ({len(msg['sources'])})"):
                        for i, src in enumerate(msg["sources"], 1):
                            st.markdown(f"**{i}. [Score: `{src['score']:.4f}`]** {src['text']}")

        user_query = st.chat_input("Ask a question grounded in the historical student records...")
        active_query = preset_prompt or user_query

        if active_query:
            st.session_state["rag_chat_history"].append({"role": "user", "content": active_query})
            with st.chat_message("user"):
                st.markdown(active_query)

            with st.chat_message("assistant"):
                with st.spinner("Retrieving similar records and generating grounded answer..."):
                    try:
                        llm_obj = pl.build_llm(llm_slot, api_key)
                        embed_model = get_embedding_model(embed_slot)
                        faiss_index = get_faiss_index(dataset_id, embed_slot, int(sample_size), splits["documents"])
                        qe = pl.build_safe_query_engine(
                            llm=llm_obj,
                            embed_model=embed_model,
                            index=faiss_index,
                            top_k=int(top_k),
                        )
                        resp = pl.run_with_retry(qe.query, active_query)
                        answer_text = str(resp).strip() or "I cannot answer based on the student dataset."
                        sources = [
                            {
                                "score": float(n.score) if n.score is not None else 0.0,
                                "text": n.get_content(),
                            }
                            for n in getattr(resp, "source_nodes", [])
                        ]

                        st.markdown(answer_text)
                        if sources:
                            with st.expander(f"Retrieved Source Records ({len(sources)})"):
                                for i, src in enumerate(sources, 1):
                                    st.markdown(f"**{i}. [Score: `{src['score']:.4f}`]** {src['text']}")

                        st.session_state["rag_chat_history"].append(
                            {"role": "assistant", "content": answer_text, "sources": sources}
                        )
                    except Exception as exc:
                        st.error(f"Query failed: {exc}")


# ===========================================================================
# TAB 3: 2×2 Benchmark & SHAP Analysis
# ===========================================================================
with tab_bench:
    st.subheader("Discriminative ML Baselines (XGBoost + SHAP)")

    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Full XGBoost Global Acc", f"{xgb_bundle['global_metrics']['accuracy']:.2%}")
    b2.metric("Full XGBoost Global F1", f"{xgb_bundle['global_metrics']['f1']:.2%}")
    b3.metric("Full XGBoost ROC-AUC", f"{xgb_bundle['global_metrics']['roc_auc']:.4f}")
    b4.metric(
        "Small 1:1 XGBoost (Eval 20) F1",
        f"{xgb_bundle['eval_300']['f1']:.2%}",
        delta=f"Full Eval 20 F1: {xgb_bundle['eval_full']['f1']:.2%}",
    )

    with st.expander("View Top 10 Global SHAP Dropout Drivers", expanded=True):
        fig_shap = plot_global_shap(xgb_bundle["mean_abs_shap"])
        st.pyplot(fig_shap)
        plt.close(fig_shap)

    st.divider()
    st.subheader("2×2 RAG Matrix Benchmark (LLM A/B × Embedding M/N)")
    st.write(
        "Run the full experiment live (Zero-Shot + all 4 RAG combinations + Faithfulness/Relevancy judging), "
        "or upload previously exported CSVs (`experiment_2x2_results.csv` & `master_comparison_all_methods.csv`) from Colab."
    )

    run_col, upload_col = st.columns(2)
    with run_col:
        max_eval = st.slider(
            "Number of Unseen Students to Benchmark",
            min_value=2,
            max_value=len(splits["eval_test_df"]),
            value=min(6, len(splits["eval_test_df"])),
            step=2,
            help="Use 4–6 for a quick live check, or 20 to replicate the full Colab run.",
        )
        run_bench_btn = st.button(
            "▶️ Run Live 2×2 Benchmark",
            type="primary",
            disabled=not bool(api_key),
            use_container_width=True,
        )
        if not api_key:
            st.caption("Enter your Kenari.id API key in the sidebar to enable live benchmarking.")

    with upload_col:
        up_2x2 = st.file_uploader("Or upload `experiment_2x2_results.csv`", type=["csv"], key="up_2x2")
        up_master = st.file_uploader("And `master_comparison_all_methods.csv`", type=["csv"], key="up_master")
        if st.button(
            "📥 Load Uploaded Benchmark CSVs",
            disabled=(up_2x2 is None or up_master is None),
            use_container_width=True,
        ):
            st.session_state["benchmark_results"] = {
                "results_2x2_df": pd.read_csv(up_2x2),
                "master_df": pd.read_csv(up_master),
                "qualitative": None,
                "n_students": 20,
            }
            st.success("Loaded exported benchmark CSVs!")

    if run_bench_btn and api_key:
        progress_bar = st.progress(0.0, text="Initializing models & FAISS indexes...")
        status_text = st.empty()

        try:
            embed_models_dict = {
                slot: get_embedding_model(slot) for slot in pl.EMBED_LABELS
            }
            faiss_indexes_dict = {
                slot: get_faiss_index(dataset_id, slot, int(sample_size), splits["documents"])
                for slot in pl.EMBED_LABELS
            }

            def on_progress(frac: float, msg: str) -> None:
                progress_bar.progress(frac, text=msg)
                status_text.caption(msg)

            bench_out = pl.run_full_benchmark(
                api_key=api_key,
                embed_models=embed_models_dict,
                faiss_indexes=faiss_indexes_dict,
                eval_test_df=splits["eval_test_df"],
                unseen_profiles=splits["unseen_profiles"],
                xgb_bundle=xgb_bundle,
                max_students=int(max_eval),
                top_k=int(top_k),
                progress_callback=on_progress,
            )
            st.session_state["benchmark_results"] = bench_out
            st.success(f"Benchmark completed on {bench_out['n_students']} unseen students!")
        except Exception as exc:
            st.error(f"Benchmark failed: {exc}")

    # Display benchmark results if present (from live run or uploaded CSVs)
    bench_data = st.session_state.get("benchmark_results")
    if bench_data:
        res_2x2 = bench_data["results_2x2_df"]
        master_df = bench_data["master_df"]

        st.markdown("### 2×2 RAG Matrix Results")
        st.dataframe(res_2x2, use_container_width=True)

        me_col1, me_col2 = st.columns(2)
        numeric_cols = [c for c in ["Accuracy", "F1-Score", "Faithfulness", "Relevancy", "Avg Latency (s)"] if c in res_2x2.columns]
        with me_col1:
            st.markdown("**Main Effects: Average by LLM**")
            st.dataframe(res_2x2.groupby("LLM")[numeric_cols].mean(), use_container_width=True)
        with me_col2:
            st.markdown("**Main Effects: Average by Embedding**")
            st.dataframe(res_2x2.groupby("Embedding")[numeric_cols].mean(), use_container_width=True)

        st.markdown("### Master Comparison Table (All Methods)")
        st.dataframe(master_df, use_container_width=True)

        fig_2x2 = plot_2x2_matrix(res_2x2)
        st.pyplot(fig_2x2)
        plt.close(fig_2x2)

        fig_master = plot_master_and_shap(master_df, xgb_bundle["mean_abs_shap"])
        st.pyplot(fig_master)
        plt.close(fig_master)

        if bench_data.get("qualitative"):
            q = bench_data["qualitative"]
            st.markdown(f"### Qualitative Comparison (Student ID `{q['student_id']}` | Actual: `{q['actual']}`)")
            st.write(f"**XGBoost Full:** `{q['xgb_full_pred']}` (Dropout Prob: `{q['xgb_full_prob']:.1%}`)")
            qc1, qc2, qc3 = st.columns(3)
            with qc1:
                st.markdown("**Zero-Shot LLM**")
                st.code(q["zero_shot"], language=None)
            with qc2:
                st.markdown(f"**Combo 1 ({pl.LLM_A_ID} + {pl.EMBED_LABELS['Embed M']})**")
                st.code(q["combo_1"], language=None)
            with qc3:
                st.markdown(f"**Combo 4 ({pl.LLM_B_ID} + {pl.EMBED_LABELS['Embed N']})**")
                st.code(q["combo_4"], language=None)

        dl1, dl2 = st.columns(2)
        dl1.download_button(
            "⬇️ Download `experiment_2x2_results.csv`",
            data=res_2x2.to_csv(index=False).encode("utf-8"),
            file_name="experiment_2x2_results.csv",
            mime="text/csv",
            use_container_width=True,
        )
        dl2.download_button(
            "⬇️ Download `master_comparison_all_methods.csv`",
            data=master_df.to_csv(index=False).encode("utf-8"),
            file_name="master_comparison_all_methods.csv",
            mime="text/csv",
            use_container_width=True,
        )


# ===========================================================================
# TAB 4: Dataset & Knowledge Base Explorer
# ===========================================================================
with tab_explore:
    st.subheader("Dataset Summary & Zero-Leakage Split Verification")
    e1, e2, e3, e4 = st.columns(4)
    e1.metric("Total Rows", f"{len(df):,}")
    e2.metric("Dropout Rate", f"{df['dropout'].mean():.2%}")
    e3.metric("FAISS KB Documents", f"{len(splits['documents']):,}")
    e4.metric("KB / Eval Overlap", f"{splits['overlap']} (Zero Leakage ✓)")

    st.markdown("### Sample Formatted Student Narrative (Indexed in FAISS)")
    doc_idx = st.number_input("Preview KB Document #", min_value=0, max_value=len(splits["documents"]) - 1, value=0)
    st.info(splits["documents"][int(doc_idx)].text)

    st.markdown("### Raw Dataset Preview (First 100 Rows)")
    st.dataframe(df.head(100), use_container_width=True)
