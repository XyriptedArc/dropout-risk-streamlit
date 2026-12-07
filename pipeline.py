"""Core ML, RAG, and Evaluation Pipeline for Student Dropout Risk.

Refactored from the Google Colab notebook (`NLP - Group 2 - Dropout Risk`)
for clean integration with the Streamlit web app (`app.py`).
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

# Use a short cache path outside %LOCALAPPDATA% so Windows Store Python does not
# hit the 260-character MAX_PATH limit when downloading HuggingFace snapshots.
SHORT_CACHE_DIR = Path.home() / ".hf"
SHORT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("LLAMA_INDEX_CACHE_DIR", str(SHORT_CACHE_DIR))
os.environ.setdefault("HF_HOME", str(SHORT_CACHE_DIR))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(SHORT_CACHE_DIR))

import faiss
import nest_asyncio
import numpy as np
import pandas as pd
import shap
from llama_index.core import (
    Document,
    PromptTemplate,
    Settings,
    StorageContext,
    VectorStoreIndex,
    get_response_synthesizer,
    load_index_from_storage,
)
from llama_index.core.evaluation import FaithfulnessEvaluator, RelevancyEvaluator
from llama_index.core.prompts.prompt_type import PromptType
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.openai_like import OpenAILike
from llama_index.vector_stores.faiss import FaissVectorStore
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

try:
    nest_asyncio.apply()
except Exception:
    pass

# ---------------------------------------------------------------------------
# Constants & Model Configuration
# ---------------------------------------------------------------------------
KENARI_API_BASE = "https://kenari.id/v1"
LLM_A_ID = "deepseek-v4-1-flash"
LLM_B_ID = "gpt-6-1-terra"

LLM_LABELS: Dict[str, str] = {
    "LLM A": LLM_A_ID,
    "LLM B": LLM_B_ID,
}

EMBED_MODELS_HF: Dict[str, str] = {
    "Embed M": "sentence-transformers/all-MiniLM-L6-v2",
    "Embed N": "BAAI/bge-base-en-v1.5",
}

EMBED_LABELS: Dict[str, str] = {
    "Embed M": "all-MiniLM-L6-v2",
    "Embed N": "bge-base-en-v1.5",
}

REQUIRED_COLUMNS = [
    "person_id",
    "age",
    "gender",
    "nationality",
    "course_type",
    "study_mode",
    "semester",
    "family_income_level",
    "scholarship_holder",
    "tuition_up_to_date",
    "part_time_job",
    "weekly_work_hours",
    "gpa_semester_1",
    "gpa_semester_2",
    "units_passed",
    "units_enrolled",
    "units_failed",
    "attendance_rate",
    "assignments_submitted_rate",
    "missed_deadlines",
    "stress_level",
    "satisfaction_score",
    "sleep_hours",
    "dropout",
]

STRICT_QA_PROMPT = PromptTemplate(
    "Context information is below.\n"
    "---------------------\n"
    "{context_str}\n"
    "---------------------\n"
    "Given only the context information and no prior knowledge, answer the query.\n"
    "Cite Student IDs when referencing specific records.\n"
    "If the context does not contain the answer, state: I cannot answer based on the student dataset.\n"
    "Query: {query_str}\n"
    "Answer: ",
    prompt_type=PromptType.QUESTION_ANSWER,
)

QA_TEST_QUESTIONS = [
    "Which retrieved students have overdue tuition and dropped out?",
    "What GPA and attendance trends appear among retained students in the retrieved records?",
    "Identify retrieved students with high stress levels (8 or above) and summarize their outcomes.",
]


# ---------------------------------------------------------------------------
# Shared Helpers
# ---------------------------------------------------------------------------
def run_with_retry(
    func: Callable[..., Any],
    *args: Any,
    max_retries: int = 3,
    wait_seconds: int = 15,
    **kwargs: Any,
) -> Any:
    """Automatically retries if a 429 rate-limit response occurs."""
    for attempt in range(max_retries):
        try:
            return func(*args, **kwargs)
        except Exception as exc:
            err_str = str(exc)
            if ("429" in err_str or "rate" in err_str.lower()) and attempt < max_retries - 1:
                time.sleep(wait_seconds)
            else:
                raise


def parse_dropout_label(raw_text: str) -> int:
    """Extracts 1 (DROPOUT) or 0 (RETAINED) from the LLM's structured output."""
    lines = [line.strip() for line in str(raw_text).splitlines() if line.strip()]
    pred_line = next(
        (line.upper() for line in lines if "PREDICTION" in line.upper()),
        lines[0].upper() if lines else "",
    )
    if "DROPOUT" in pred_line and "RETAINED" not in pred_line:
        return 1
    if "RETAINED" in pred_line:
        return 0
    return 1 if "DROPOUT" in pred_line else 0


def build_llm(llm_slot: str, api_key: str) -> OpenAILike:
    """Creates a Kenari.id OpenAILike LLM client for the requested slot."""
    if not api_key or not api_key.strip():
        raise ValueError("Kenari.id API key is required.")
    return OpenAILike(
        model=LLM_LABELS[llm_slot],
        api_base=KENARI_API_BASE,
        api_key=api_key.strip(),
        is_chat_model=True,
        is_function_calling_model=True,
        context_window=128000,
        temperature=0.1,
    )


def build_all_llms(api_key: str) -> Dict[str, OpenAILike]:
    """Builds both LLM A and LLM B clients."""
    return {slot: build_llm(slot, api_key) for slot in LLM_LABELS}


def test_kenari_connections(api_key: str) -> Dict[str, str]:
    """Tests both Kenari.id models and returns their responses."""
    results: Dict[str, str] = {}
    for slot, llm_obj in build_all_llms(api_key).items():
        reply = str(run_with_retry(llm_obj.complete, "Reply with OK only.")).strip()
        results[f"{slot} ({LLM_LABELS[slot]})"] = reply
    return results


def load_embedding_model(embed_slot: str) -> HuggingFaceEmbedding:
    """Loads a local HuggingFace embedding model by slot into a short cache path."""
    return HuggingFaceEmbedding(
        model_name=EMBED_MODELS_HF[embed_slot],
        cache_folder=str(SHORT_CACHE_DIR),
    )


# ---------------------------------------------------------------------------
# Dataset, Zero-Leakage Splits & Formatting
# ---------------------------------------------------------------------------
def validate_dataset(df: pd.DataFrame) -> List[str]:
    """Returns a list of any missing required columns."""
    return [col for col in REQUIRED_COLUMNS if col not in df.columns]


def format_student_profile(row: pd.Series | Dict[str, Any], include_outcome: bool = True) -> str:
    """Formats a tabular student record into a natural-language narrative."""
    tuition = "up to date" if int(row["tuition_up_to_date"]) == 1 else "overdue"
    scholarship = "Yes" if int(row["scholarship_holder"]) == 1 else "No"
    job = (
        f"works {row['weekly_work_hours']} hrs/week"
        if int(row["part_time_job"]) == 1
        else "no part-time job"
    )

    text = (
        f"Student ID {row['person_id']} is a {row['age']}-year-old {row['study_mode']} "
        f"{row['course_type']} student in semester {row['semester']} ({row['nationality']}). "
        f"Family income: {row['family_income_level']}; Scholarship: {scholarship}; "
        f"Tuition status: {tuition}; Employment: {job}. "
        f"Academics: GPA Sem 1 = {row['gpa_semester_1']}, GPA Sem 2 = {row['gpa_semester_2']}, "
        f"Units Passed/Enrolled = {row['units_passed']}/{row['units_enrolled']} "
        f"(Failed: {row['units_failed']}), Attendance = {row['attendance_rate']}%, "
        f"Assignments Submitted = {row['assignments_submitted_rate']}%, "
        f"Missed Deadlines = {row['missed_deadlines']}. "
        f"Well-being: Stress Level = {row['stress_level']}/10, "
        f"Satisfaction = {row['satisfaction_score']}/10, Sleep = {row['sleep_hours']} hrs/night."
    )
    if include_outcome:
        status = "Dropped Out" if int(row["dropout"]) == 1 else "Retained"
        text += f" Outcome: {status}."
    return text


def prepare_splits(
    df: pd.DataFrame,
    sample_size: int = 300,
    eval_per_class: int = 10,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Creates zero-leakage FAISS KB sample, balanced unseen eval set, and LlamaIndex Documents."""
    effective_sample = min(sample_size, max(1, len(df) - 2 * eval_per_class))
    sample_df = df.sample(n=effective_sample, random_state=random_state)

    unseen_pool = df.drop(index=sample_df.index)
    dropout_pool = unseen_pool[unseen_pool["dropout"] == 1]
    retained_pool = unseen_pool[unseen_pool["dropout"] == 0]

    n_drop = min(eval_per_class, len(dropout_pool))
    n_ret = min(eval_per_class, len(retained_pool))
    eval_dropout = dropout_pool.sample(n=n_drop, random_state=random_state)
    eval_retained = retained_pool.sample(n=n_ret, random_state=random_state)
    eval_test_df = pd.concat([eval_dropout, eval_retained]).sample(
        frac=1, random_state=random_state
    )

    overlap = len(set(sample_df.index).intersection(set(eval_test_df.index)))
    if overlap != 0:
        raise RuntimeError(f"Data leakage detected: {overlap} overlapping indices.")

    documents = [
        Document(
            text=format_student_profile(row, include_outcome=True),
            metadata={
                "person_id": int(row["person_id"]),
                "course_type": str(row["course_type"]),
                "dropout": int(row["dropout"]),
            },
        )
        for _, row in sample_df.iterrows()
    ]

    unseen_profiles = [
        format_student_profile(row, include_outcome=False)
        for _, row in eval_test_df.iterrows()
    ]

    return {
        "sample_df": sample_df,
        "eval_test_df": eval_test_df,
        "y_eval": eval_test_df["dropout"].to_numpy(),
        "documents": documents,
        "unseen_profiles": unseen_profiles,
        "overlap": overlap,
    }


# ---------------------------------------------------------------------------
# FAISS Index Build / Persistence
# ---------------------------------------------------------------------------
def build_or_load_faiss_index(
    embed_slot: str,
    embed_model: HuggingFaceEmbedding,
    documents: List[Document],
    storage_root: str = "./rag_storage",
    sample_size: int = 300,
    force_rebuild: bool = False,
) -> VectorStoreIndex:
    """Builds or loads a persisted FAISS VectorStoreIndex for the given embedding slot."""
    slug = f"{embed_slot.replace(' ', '_').lower()}_n{sample_size}"
    save_dir = Path(storage_root) / f"student_rag_storage_{slug}"

    Settings.embed_model = embed_model

    if not force_rebuild and (save_dir / "docstore.json").exists():
        try:
            vector_store = FaissVectorStore.from_persist_dir(str(save_dir))
            storage_context = StorageContext.from_defaults(
                vector_store=vector_store,
                persist_dir=str(save_dir),
            )
            return load_index_from_storage(
                storage_context=storage_context,
                embed_model=embed_model,
            )
        except Exception:
            # Fall back to clean rebuild if persisted artifacts are incompatible
            pass

    dim = len(embed_model.get_text_embedding("dimension check"))
    faiss_idx = faiss.IndexFlatL2(dim)
    vector_store = FaissVectorStore(faiss_index=faiss_idx)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    index = VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
        embed_model=embed_model,
        show_progress=False,
    )
    save_dir.mkdir(parents=True, exist_ok=True)
    index.storage_context.persist(persist_dir=str(save_dir))
    return index


# ---------------------------------------------------------------------------
# Guardrailed RAG Query Engine & Single-Student Classifiers
# ---------------------------------------------------------------------------
def build_safe_query_engine(
    llm: OpenAILike,
    embed_model: HuggingFaceEmbedding,
    index: VectorStoreIndex,
    top_k: int = 5,
) -> RetrieverQueryEngine:
    """Assembles a guardrailed RAG QueryEngine with strict grounding prompt."""
    Settings.llm = llm
    Settings.embed_model = embed_model
    retriever = VectorIndexRetriever(index=index, similarity_top_k=top_k)
    synthesizer = get_response_synthesizer(
        llm=llm,
        structured_answer_filtering=True,
        response_mode="compact",
        text_qa_template=STRICT_QA_PROMPT,
    )
    return RetrieverQueryEngine(retriever=retriever, response_synthesizer=synthesizer)


def predict_zero_shot(llm: OpenAILike, profile_text: str) -> Dict[str, Any]:
    """Runs Zero-Shot LLM dropout classification for a single student profile."""
    prompt = (
        "Instruction: Predict whether the target university student will DROPOUT or be RETAINED.\n"
        "Context: You are an academic early-warning classifier. Rely only on the student's "
        "academic, financial, and well-being metrics provided below.\n"
        f"Input:\n{profile_text}\n\n"
        "Output Cue: Respond strictly in this 2-line format:\n"
        "PREDICTION: DROPOUT or RETAINED\n"
        "REASON: One short sentence explaining the key risk or protective factors."
    )
    t0 = time.perf_counter()
    raw_out = str(run_with_retry(llm.complete, prompt)).strip()
    latency = time.perf_counter() - t0
    return {
        "prediction": parse_dropout_label(raw_out),
        "raw_output": raw_out,
        "latency": latency,
    }


def predict_rag(
    llm: OpenAILike,
    embed_model: HuggingFaceEmbedding,
    index: VectorStoreIndex,
    profile_text: str,
    top_k: int = 5,
) -> Dict[str, Any]:
    """Runs RAG-augmented LLM dropout classification and returns retrieved similar cases."""
    Settings.llm = llm
    Settings.embed_model = embed_model
    retriever = VectorIndexRetriever(index=index, similarity_top_k=top_k)

    t0 = time.perf_counter()
    similar_nodes = retriever.retrieve(profile_text)
    similar_ctx = "\n".join([f"- {node.get_content()}" for node in similar_nodes])

    rag_prompt = (
        "You are an academic early-warning classifier. Predict whether the target student "
        f"will DROPOUT or be RETAINED based ONLY on the {len(similar_nodes)} most similar historical student cases below.\n\n"
        f"Historical Similar Cases:\n{similar_ctx}\n\n"
        f"Target Student (Unknown Outcome):\n{profile_text}\n\n"
        "Respond strictly in this 2-line format:\n"
        "PREDICTION: DROPOUT or RETAINED\n"
        "REASON: One short sentence citing relevant metrics and similar Student IDs."
    )

    raw_out = str(run_with_retry(llm.complete, rag_prompt)).strip()
    latency = time.perf_counter() - t0
    return {
        "prediction": parse_dropout_label(raw_out),
        "raw_output": raw_out,
        "latency": latency,
        "source_nodes": [
            {
                "score": float(node.score) if node.score is not None else 0.0,
                "text": node.get_content(),
                "metadata": dict(node.metadata or {}),
            }
            for node in similar_nodes
        ],
    }


# ---------------------------------------------------------------------------
# Tabular Feature Encoding, XGBoost Baselines & SHAP
# ---------------------------------------------------------------------------
def encode_features(df: pd.DataFrame, reference_columns: Optional[List[str]] = None) -> pd.DataFrame:
    """Encodes tabular student features uniformly for XGBoost."""
    drop_cols = [c for c in ["person_id", "dropout"] if c in df.columns]
    X = df.drop(columns=drop_cols).copy()

    if "family_income_level" in X.columns:
        income_map = {"Low": 0, "Middle": 1, "High": 2}
        X["family_income_level"] = X["family_income_level"].map(income_map).fillna(1)

    cat_cols = [
        c for c in ["gender", "nationality", "course_type", "study_mode"] if c in X.columns
    ]
    if reference_columns is None:
        X = pd.get_dummies(X, columns=cat_cols, drop_first=True, dtype=int)
    else:
        X = pd.get_dummies(X, columns=cat_cols, drop_first=False, dtype=int)
        X = X.reindex(columns=reference_columns, fill_value=0)

    return X.fillna(0)


def train_xgboost_baselines(
    df: pd.DataFrame,
    sample_df: pd.DataFrame,
    eval_test_df: pd.DataFrame,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Trains Full XGBoost & 1:1 Small-Data XGBoost and computes SHAP importances."""
    X_all = encode_features(df)
    y_all = df["dropout"].copy()
    feature_columns = list(X_all.columns)

    remaining_idx = df.drop(index=eval_test_df.index).index
    train_idx, full_test_idx = train_test_split(
        remaining_idx,
        test_size=0.2,
        stratify=y_all.loc[remaining_idx],
        random_state=random_state,
    )

    X_train_full, y_train_full = X_all.loc[train_idx], y_all.loc[train_idx]
    X_test_full, y_test_full = X_all.loc[full_test_idx], y_all.loc[full_test_idx]
    X_train_300, y_train_300 = X_all.loc[sample_df.index], y_all.loc[sample_df.index]
    X_eval = X_all.loc[eval_test_df.index]
    y_eval = eval_test_df["dropout"].to_numpy()

    # Full XGBoost
    t0 = time.perf_counter()
    xgb_full = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=random_state,
        eval_metric="logloss",
    )
    xgb_full.fit(X_train_full, y_train_full)
    xgb_full_train_s = time.perf_counter() - t0

    full_global_preds = xgb_full.predict(X_test_full)
    full_global_probs = xgb_full.predict_proba(X_test_full)[:, 1]

    t0 = time.perf_counter()
    xgb_full_preds_eval = xgb_full.predict(X_eval)
    xgb_full_probs_eval = xgb_full.predict_proba(X_eval)[:, 1]
    xgb_full_lat = (time.perf_counter() - t0) / max(1, len(X_eval))

    # 1:1 Small-Data XGBoost
    xgb_300 = XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=random_state,
        eval_metric="logloss",
    )
    xgb_300.fit(X_train_300, y_train_300)

    t0 = time.perf_counter()
    xgb_300_preds_eval = xgb_300.predict(X_eval)
    xgb_300_probs_eval = xgb_300.predict_proba(X_eval)[:, 1]
    xgb_300_lat = (time.perf_counter() - t0) / max(1, len(X_eval))

    # SHAP global importance on a 300-row sample of the global test split
    explainer = shap.TreeExplainer(xgb_full)
    shap_sample = X_test_full.sample(n=min(300, len(X_test_full)), random_state=random_state)
    shap_vals = explainer.shap_values(shap_sample)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]
    elif shap_vals.ndim == 3:
        shap_vals = shap_vals[:, :, 1]

    mean_abs_shap = pd.Series(
        np.abs(shap_vals).mean(axis=0), index=feature_columns
    ).sort_values(ascending=True)

    return {
        "xgb_full": xgb_full,
        "xgb_300": xgb_300,
        "explainer": explainer,
        "feature_columns": feature_columns,
        "train_full_count": len(X_train_full),
        "test_full_count": len(X_test_full),
        "train_small_count": len(X_train_300),
        "xgb_full_train_s": xgb_full_train_s,
        "global_metrics": {
            "accuracy": float(accuracy_score(y_test_full, full_global_preds)),
            "f1": float(f1_score(y_test_full, full_global_preds, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test_full, full_global_probs)),
        },
        "eval_full": {
            "preds": xgb_full_preds_eval,
            "probs": xgb_full_probs_eval,
            "accuracy": float(accuracy_score(y_eval, xgb_full_preds_eval)),
            "precision": float(precision_score(y_eval, xgb_full_preds_eval, zero_division=0)),
            "recall": float(recall_score(y_eval, xgb_full_preds_eval, zero_division=0)),
            "f1": float(f1_score(y_eval, xgb_full_preds_eval, zero_division=0)),
            "latency": float(xgb_full_lat),
        },
        "eval_300": {
            "preds": xgb_300_preds_eval,
            "probs": xgb_300_probs_eval,
            "accuracy": float(accuracy_score(y_eval, xgb_300_preds_eval)),
            "precision": float(precision_score(y_eval, xgb_300_preds_eval, zero_division=0)),
            "recall": float(recall_score(y_eval, xgb_300_preds_eval, zero_division=0)),
            "f1": float(f1_score(y_eval, xgb_300_preds_eval, zero_division=0)),
            "latency": float(xgb_300_lat),
        },
        "mean_abs_shap": mean_abs_shap,
    }


def predict_single_xgboost(
    xgb_bundle: Dict[str, Any],
    student_dict: Dict[str, Any],
) -> Dict[str, Any]:
    """Predicts dropout risk for a single student with XGBoost + local SHAP values."""
    row_df = pd.DataFrame([student_dict])
    X_single = encode_features(row_df, reference_columns=xgb_bundle["feature_columns"])

    t0 = time.perf_counter()
    pred_full = int(xgb_bundle["xgb_full"].predict(X_single)[0])
    prob_full = float(xgb_bundle["xgb_full"].predict_proba(X_single)[0, 1])
    latency_ms = (time.perf_counter() - t0) * 1000.0

    pred_300 = int(xgb_bundle["xgb_300"].predict(X_single)[0])
    prob_300 = float(xgb_bundle["xgb_300"].predict_proba(X_single)[0, 1])

    shap_raw = xgb_bundle["explainer"].shap_values(X_single)
    if isinstance(shap_raw, list):
        shap_vec = np.asarray(shap_raw[1]).reshape(-1)
    elif np.asarray(shap_raw).ndim == 3:
        shap_vec = np.asarray(shap_raw)[0, :, 1]
    else:
        shap_vec = np.asarray(shap_raw).reshape(-1)

    local_shap = pd.Series(shap_vec, index=xgb_bundle["feature_columns"])
    top_drivers = local_shap.reindex(local_shap.abs().sort_values(ascending=False).index[:8])

    return {
        "pred_full": pred_full,
        "prob_full": prob_full,
        "pred_300": pred_300,
        "prob_300": prob_300,
        "latency_ms": latency_ms,
        "top_shap": top_drivers,
    }


# ---------------------------------------------------------------------------
# Full 2x2 RAG + Zero-Shot Benchmark Runner
# ---------------------------------------------------------------------------
def run_full_benchmark(
    api_key: str,
    embed_models: Dict[str, HuggingFaceEmbedding],
    faiss_indexes: Dict[str, VectorStoreIndex],
    eval_test_df: pd.DataFrame,
    unseen_profiles: List[str],
    xgb_bundle: Dict[str, Any],
    max_students: int = 20,
    top_k: int = 5,
    sleep_seconds: float = 0.3,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> Dict[str, Any]:
    """Runs Zero-Shot baseline + 2x2 RAG Matrix (LLM A/B x Embed M/N) and builds benchmark tables."""
    llms = build_all_llms(api_key)
    n_students = min(max_students, len(eval_test_df))
    eval_subset = eval_test_df.iloc[:n_students]
    profiles_subset = unseen_profiles[:n_students]
    y_eval = eval_subset["dropout"].to_numpy()

    # Total steps: Zero-Shot (n) + 4 combos * (n + 3 QA questions)
    total_steps = n_students + 4 * (n_students + len(QA_TEST_QUESTIONS))
    completed = 0

    def report(msg: str) -> None:
        if progress_callback:
            progress_callback(min(1.0, completed / max(1, total_steps)), msg)

    # 1. Zero-Shot LLM A Baseline
    zs_preds, zs_reasons, zs_latencies = [], [], []
    for idx, profile_text in enumerate(profiles_subset, 1):
        report(f"Zero-Shot ({LLM_A_ID}): student {idx}/{n_students}...")
        res = predict_zero_shot(llms["LLM A"], profile_text)
        zs_preds.append(res["prediction"])
        zs_reasons.append(res["raw_output"])
        zs_latencies.append(res["latency"])
        completed += 1
        if sleep_seconds > 0:
            time.sleep(sleep_seconds)

    zs_preds_arr = np.array(zs_preds)
    zs_infer_avg = float(np.mean(zs_latencies))

    # 2. 2x2 RAG Matrix
    judge_llm = llms["LLM B"]
    faithfulness_eval = FaithfulnessEvaluator(llm=judge_llm)
    relevancy_eval = RelevancyEvaluator(llm=judge_llm)

    matrix_results = []
    combo_predictions: Dict[str, np.ndarray] = {}
    combo_reasons: Dict[str, List[str]] = {}
    combo_num = 0

    for llm_slot, llm_obj in llms.items():
        for embed_slot, embed_obj in embed_models.items():
            combo_num += 1
            llm_name = LLM_LABELS[llm_slot]
            embed_name = EMBED_LABELS[embed_slot]
            combo_key = f"Combo {combo_num}"

            preds, reasons, latencies = [], [], []
            for idx, profile_text in enumerate(profiles_subset, 1):
                report(
                    f"{combo_key} ({llm_name} + {embed_name}): classifying student {idx}/{n_students}..."
                )
                res = predict_rag(
                    llm=llm_obj,
                    embed_model=embed_obj,
                    index=faiss_indexes[embed_slot],
                    profile_text=profile_text,
                    top_k=top_k,
                )
                preds.append(res["prediction"])
                reasons.append(res["raw_output"])
                latencies.append(res["latency"])
                completed += 1
                if sleep_seconds > 0:
                    time.sleep(sleep_seconds)

            preds_arr = np.array(preds)
            combo_predictions[combo_key] = preds_arr
            combo_reasons[combo_key] = reasons

            qe = build_safe_query_engine(
                llm=llm_obj,
                embed_model=embed_obj,
                index=faiss_indexes[embed_slot],
                top_k=top_k,
            )
            f_passes, r_passes = [], []
            for q_idx, q in enumerate(QA_TEST_QUESTIONS, 1):
                report(
                    f"{combo_key} ({llm_name} + {embed_name}): evaluating QA {q_idx}/{len(QA_TEST_QUESTIONS)}..."
                )
                resp = run_with_retry(qe.query, q)
                combined_ctx = (
                    "\n\n".join(node.get_content() for node in resp.source_nodes)
                    or "No context retrieved."
                )
                f_res = run_with_retry(
                    faithfulness_eval.evaluate,
                    query=q,
                    response=str(resp),
                    contexts=[combined_ctx],
                )
                r_res = run_with_retry(
                    relevancy_eval.evaluate,
                    query=q,
                    response=str(resp),
                    contexts=[combined_ctx],
                )
                f_passes.append(bool(f_res.passing))
                r_passes.append(bool(r_res.passing))
                completed += 1
                if sleep_seconds > 0:
                    time.sleep(sleep_seconds)

            matrix_results.append(
                {
                    "Combination": combo_key,
                    "LLM": llm_name,
                    "Embedding": embed_name,
                    "Accuracy": float(accuracy_score(y_eval, preds_arr)),
                    "Precision": float(precision_score(y_eval, preds_arr, zero_division=0)),
                    "Recall": float(recall_score(y_eval, preds_arr, zero_division=0)),
                    "F1-Score": float(f1_score(y_eval, preds_arr, zero_division=0)),
                    "Faithfulness": float(np.mean(f_passes)),
                    "Relevancy": float(np.mean(r_passes)),
                    "Avg Latency (s)": round(float(np.mean(latencies)), 3),
                }
            )

    results_2x2_df = pd.DataFrame(matrix_results)

    # Slice XGBoost eval predictions to the exact same n_students subset
    xgb_full_preds_sub = xgb_bundle["eval_full"]["preds"][:n_students]
    xgb_full_probs_sub = xgb_bundle["eval_full"]["probs"][:n_students]
    xgb_300_preds_sub = xgb_bundle["eval_300"]["preds"][:n_students]

    baseline_rows = pd.DataFrame(
        [
            {
                "Method": f"XGBoost (Full: {xgb_bundle['train_full_count']:,} rows)",
                "Category": "Discriminative ML",
                "Accuracy": float(accuracy_score(y_eval, xgb_full_preds_sub)),
                "Precision": float(precision_score(y_eval, xgb_full_preds_sub, zero_division=0)),
                "Recall": float(recall_score(y_eval, xgb_full_preds_sub, zero_division=0)),
                "F1-Score": float(f1_score(y_eval, xgb_full_preds_sub, zero_division=0)),
                "Avg Latency (s)": round(xgb_bundle["eval_full"]["latency"], 6),
            },
            {
                "Method": f"XGBoost (1:1 Small: {xgb_bundle['train_small_count']:,} rows)",
                "Category": "Discriminative ML",
                "Accuracy": float(accuracy_score(y_eval, xgb_300_preds_sub)),
                "Precision": float(precision_score(y_eval, xgb_300_preds_sub, zero_division=0)),
                "Recall": float(recall_score(y_eval, xgb_300_preds_sub, zero_division=0)),
                "F1-Score": float(f1_score(y_eval, xgb_300_preds_sub, zero_division=0)),
                "Avg Latency (s)": round(xgb_bundle["eval_300"]["latency"], 6),
            },
            {
                "Method": f"Zero-Shot ({LLM_A_ID})",
                "Category": "Prompting (No RAG)",
                "Accuracy": float(accuracy_score(y_eval, zs_preds_arr)),
                "Precision": float(precision_score(y_eval, zs_preds_arr, zero_division=0)),
                "Recall": float(recall_score(y_eval, zs_preds_arr, zero_division=0)),
                "F1-Score": float(f1_score(y_eval, zs_preds_arr, zero_division=0)),
                "Avg Latency (s)": round(zs_infer_avg, 3),
            },
        ]
    )

    rag_rows = results_2x2_df[
        ["Accuracy", "Precision", "Recall", "F1-Score", "Avg Latency (s)"]
    ].copy()
    rag_rows.insert(0, "Category", "RAG (2x2 Matrix)")
    rag_rows.insert(
        0,
        "Method",
        results_2x2_df["Combination"]
        + ": "
        + results_2x2_df["LLM"]
        + " + "
        + results_2x2_df["Embedding"],
    )

    master_df = pd.concat([baseline_rows, rag_rows], ignore_index=True)

    # First student qualitative snapshot
    first_sid = int(eval_subset.iloc[0]["person_id"])
    qualitative = {
        "student_id": first_sid,
        "actual": "DROPOUT" if y_eval[0] == 1 else "RETAINED",
        "xgb_full_pred": "DROPOUT" if xgb_full_preds_sub[0] == 1 else "RETAINED",
        "xgb_full_prob": float(xgb_full_probs_sub[0]),
        "zero_shot": zs_reasons[0],
        "combo_1": combo_reasons["Combo 1"][0],
        "combo_4": combo_reasons["Combo 4"][0],
    }

    report("Benchmark complete!")
    return {
        "results_2x2_df": results_2x2_df,
        "master_df": master_df,
        "qualitative": qualitative,
        "n_students": n_students,
    }
