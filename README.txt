CS611 A2 Final (Windows)

DATA INPUTS (put your files here BEFORE starting):
- Assignment 1 features:
  data\features_user\ *.parquet
- Loan daily (provided in A1, used to build label):
  data\loan_daily\ lms_loan_daily.csv

Start:
1) Open PowerShell at the folder and run: docker-compose up
2) Visit http://localhost:8080 (user=admin, pass=admin)

DAG order:
- model_training_dag  (joins features_user with loan_daily on [user_id/Customer_ID, snapshot_date], builds default_flag = overdue_amt>0, trains & saves model_bank\best_model.pkl)
- model_scoring_dag   (scores features for each run day and writes datamart\predictions\predictions_YYYY-MM-DD.csv)
- model_monitoring_dag (computes PSI between last two score files; if loan data exists for 'ds', computes AUC by joining labels for that day)

Outputs:
- model_bank\best_model.pkl
- datamart\predictions\predictions_YYYY-MM-DD.csv
- datamart\monitoring\monitor_YYYY-MM-DD.csv
