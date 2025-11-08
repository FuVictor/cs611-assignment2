from datetime import datetime
from airflow import DAG
from airflow.operators.python import PythonOperator
import os, glob, joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

BASE = "/opt/airflow"
FEATURE_DIR = os.path.join(BASE, "data", "features_user")
LOAN_DIR = os.path.join(BASE, "data", "loan_daily")
MODEL_BANK = os.path.join(BASE, "model_bank")
os.makedirs(MODEL_BANK, exist_ok=True)

def train_join_and_save():
    # 1) 读数据
    feat_files = glob.glob(os.path.join(FEATURE_DIR, "*.parquet"))
    if not feat_files:
        raise FileNotFoundError("No parquet in data/features_user/")
    df_feat = pd.concat([pd.read_parquet(f) for f in feat_files], ignore_index=True)

    loan_files = glob.glob(os.path.join(LOAN_DIR, "*.csv"))
    if not loan_files:
        raise FileNotFoundError("No CSV in data/loan_daily/")
    df_loan = pd.concat([pd.read_csv(f) for f in loan_files], ignore_index=True)

    # 2) 列名与时间标准化
    if "Customer_ID" in df_loan.columns and "user_id" not in df_loan.columns:
        df_loan = df_loan.rename(columns={"Customer_ID": "user_id"})

    # features：优先用 snapshot_date；没有就用 feature_snapshot_ts 转成日期
    if "snapshot_date" not in df_feat.columns:
        assert "feature_snapshot_ts" in df_feat.columns, "Expected snapshot_date or feature_snapshot_ts in features."
        df_feat["snapshot_date"] = pd.to_datetime(df_feat["feature_snapshot_ts"]).dt.date.astype(str)
    else:
        df_feat["snapshot_date"] = pd.to_datetime(df_feat["snapshot_date"]).dt.date.astype(str)

    df_loan["snapshot_date"] = pd.to_datetime(df_loan["snapshot_date"]).dt.date.astype(str)

    # 3) 升级为“按月对齐”
    df_feat["snap_month"] = pd.to_datetime(df_feat["snapshot_date"]).dt.to_period("M").astype(str)
    df_loan["snap_month"] = pd.to_datetime(df_loan["snapshot_date"]).dt.to_period("M").astype(str)

    # 4) 先在 loan 侧按 (user_id, snap_month) 聚合生成 label
    #    规则：当月若出现逾期(>0)则 default_flag=1
    if "overdue_amt" not in df_loan.columns:
        raise AssertionError("Expected 'overdue_amt' in loan daily to build default_flag.")
    df_label = (
        df_loan.assign(overdue_flag=(df_loan["overdue_amt"] > 0).astype(int))
               .groupby(["user_id","snap_month"], as_index=False)["overdue_flag"].max()
               .rename(columns={"overdue_flag":"default_flag"})
    )

    # 5) 左连接（保留全部特征行），避免把样本丢光
    df = df_feat.merge(df_label, on=["user_id","snap_month"], how="left")
    df["default_flag"] = df["default_flag"].fillna(0).astype(int)

    # 打印标签分布，便于排查
    counts = df["default_flag"].value_counts(dropna=False).to_dict()
    print(f"[LABEL] default_flag distribution: {counts}")

    # 6) 选特征
    drop_cols = set(["default_flag","user_id","loan_id","name","ssn","occupation",
                     "snapshot_date","feature_snapshot_ts","_ingest_ts","snap_month"])
    feature_cols = [c for c in df.columns if c not in drop_cols and pd.api.types.is_numeric_dtype(df[c])]
    if not feature_cols:
        raise AssertionError("No numeric feature columns after join.")
    X = df[feature_cols].fillna(0.0)
    y = df["default_flag"].astype(int)

    # 7) 若只有一类，降级为 DummyClassifier 保证管道可跑通
    unique_classes = y.unique()
    if len(unique_classes) < 2:
        from sklearn.dummy import DummyClassifier
        print("[WARN] Only one class found in labels. Falling back to DummyClassifier (most_frequent).")
        model = DummyClassifier(strategy="most_frequent")
        model.fit(X, y)
        auc = None
    else:
        from sklearn.model_selection import train_test_split
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score

        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        model = LogisticRegression(max_iter=1000, n_jobs=None)
        model.fit(X_tr, y_tr)
        auc = roc_auc_score(y_te, model.predict_proba(X_te)[:,1])

    print(f"[TRAIN] features={len(feature_cols)}, rows={len(X)}, AUC={auc}")
    joblib.dump({"model": model, "features": feature_cols, "auc": auc}, os.path.join(MODEL_BANK, "best_model.pkl"))


with DAG(
    dag_id="model_training_dag",
    start_date=datetime(2025, 1, 1),
    schedule=None,
    catchup=False,
    tags=["cs611-a2"],
) as dag:
    PythonOperator(task_id="train_model", python_callable=train_join_and_save)
