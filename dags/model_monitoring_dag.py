from datetime import datetime
from airflow import DAG
from airflow.operators.python import PythonOperator
import os, glob, pandas as pd
from sklearn.metrics import roc_auc_score
import numpy as np

BASE = "/opt/airflow"
PRED_DIR = os.path.join(BASE, "datamart", "predictions")
MON_DIR  = os.path.join(BASE, "datamart", "monitoring")
LOAN_DIR = os.path.join(BASE, "data", "loan_daily")
os.makedirs(MON_DIR, exist_ok=True)

def psi(a, b, bins=10):
    qa = np.quantile(a, np.linspace(0,1,bins+1))
    qb = np.quantile(b, np.linspace(0,1,bins+1))
    edges = np.unique(np.concatenate([qa, qb]))
    ca,_ = np.histogram(a, bins=edges)
    cb,_ = np.histogram(b, bins=edges)
    pa = (ca + 1e-6) / (len(a) + 1e-6*len(ca))
    pb = (cb + 1e-6) / (len(b) + 1e-6*len(cb))
    return float(np.sum((pa - pb) * np.log(pa / pb)))

def monitor(**context):
    ds = context["ds"]
    files = sorted(glob.glob(os.path.join(PRED_DIR, "predictions_*.csv")))
    if len(files) < 2:
        print("Need at least 2 prediction files for drift"); return

    df_ref = pd.read_csv(files[-2])
    df_cur = pd.read_csv(files[-1])

    if "score" not in df_ref.columns or "score" not in df_cur.columns:
        print("No score column to compute PSI"); return

    psi_score = psi(df_ref["score"].values, df_cur["score"].values)

       # Try compute AUC by joining with loan daily for the same month as 'ds'
    auc = None
    try:
        loan_files = glob.glob(os.path.join(LOAN_DIR, "*.csv"))
        if loan_files:
            df_loan = pd.concat([pd.read_csv(f) for f in loan_files], ignore_index=True)
            if "Customer_ID" in df_loan.columns and "user_id" not in df_loan.columns:
                df_loan = df_loan.rename(columns={"Customer_ID": "user_id"})
            df_loan["snapshot_date"] = pd.to_datetime(df_loan["snapshot_date"])
            df_loan["snap_month"] = df_loan["snapshot_date"].dt.to_period("M").astype(str)
            df_loan["default_flag"] = (df_loan["overdue_amt"] > 0).astype(int)

            df_cur["snapshot_date"] = pd.to_datetime(df_cur.get("snapshot_date", ds))
            df_cur["snap_month"] = df_cur["snapshot_date"].dt.to_period("M").astype(str)

            lab = (df_loan.groupby(["user_id","snap_month"], as_index=False)["default_flag"].max())
            if "user_id" in df_cur.columns:
                merged = df_cur.merge(lab, on=["user_id","snap_month"], how="inner")
                if not merged.empty and "score" in merged.columns:
                    auc = roc_auc_score(merged["default_flag"].astype(int), merged["score"])
    except Exception as e:
        print("AUC computation skipped, reason:", str(e))


    out = pd.DataFrame([{
        "ref_file": os.path.basename(files[-2]),
        "cur_file": os.path.basename(files[-1]),
        "psi_score": psi_score,
        "auc": auc
    }])
    out_path = os.path.join(MON_DIR, f"monitor_{ds}.csv")
    out.to_csv(out_path, index=False)
    print(f"[MONITOR] Saved {out_path}\n", out)

with DAG(
    dag_id="model_monitoring_dag",
    start_date=datetime(2025, 1, 1),
    schedule="@daily",
    catchup=False,
    tags=["cs611-a2"],
) as dag:
    PythonOperator(task_id="monitor_model", python_callable=monitor, provide_context=True)
