from datetime import datetime
from airflow import DAG
from airflow.operators.python import PythonOperator
import os, glob, joblib
import pandas as pd
import numpy as np

BASE = "/opt/airflow"
FEATURE_DIR = os.path.join(BASE, "data", "features_user")
PRED_DIR = os.path.join(BASE, "datamart", "predictions")
MODEL_BANK = os.path.join(BASE, "model_bank")
os.makedirs(PRED_DIR, exist_ok=True)

def score(**context):
    ds = context["ds"]  # yyyy-mm-dd
    bundle = joblib.load(os.path.join(MODEL_BANK, "best_model.pkl"))
    model, feature_cols = bundle["model"], bundle["features"]

    files = glob.glob(os.path.join(FEATURE_DIR, "*.parquet"))
    if not files:
        raise FileNotFoundError("No parquet in data/features_user/")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)

    # 保留一些识别列
    keep = [c for c in ["user_id","loan_id","snapshot_date","feature_snapshot_ts"] if c in df.columns]

    X = df.reindex(columns=feature_cols).fillna(0.0)

    # ===== 安全版打分开始 =====
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        if proba.shape[1] == 2 and hasattr(model, "classes_"):
            classes = list(model.classes_)
            if 1 in classes:
                pos_idx = classes.index(1)
                score = proba[:, pos_idx]
            else:
                # 模型没见过 label=1
                score = np.zeros(len(X))
        else:
            # 只有一类（例如 DummyClassifier 或极端单类）
            c = getattr(model, "classes_", [0])[0]
            score = np.ones(len(X)) if c == 1 else np.zeros(len(X))
    else:
        # 没有 predict_proba 就用 predict 的 0/1 当作分数
        score = model.predict(X).astype(float)
    # ===== 安全版打分结束 =====

    df["score"] = score
    out_cols = keep + ["score"] if keep else ["score"]
    out = os.path.join(PRED_DIR, f"predictions_{ds}.csv")
    df[out_cols].to_csv(out, index=False)
    print(f"[SCORE] Saved {out} with {len(df)} rows.")

with DAG(
    dag_id="model_scoring_dag",
    start_date=datetime(2025, 1, 1),
    schedule="@daily",
    catchup=False,
    tags=["cs611-a2"],
) as dag:
    PythonOperator(task_id="score_model", python_callable=score, provide_context=True)
