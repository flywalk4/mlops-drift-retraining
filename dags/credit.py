from pathlib import Path
from datetime import datetime, timezone
from airflow import DAG
from airflow.operators.bash import BashOperator

root = Path(__file__).resolve().parents[1]
with DAG('credit_retraining',schedule='@daily',start_date=datetime(2025,1,1,tzinfo=timezone.utc),
         max_active_runs=1,catchup=False) as dag:
    def task(name):
        return BashOperator(task_id=name,cwd=str(root),skip_on_exit_code=99 if name=='monitor' else None,
                            bash_command=f'.venv/bin/python pipeline.py {name}')
    task('monitor') >> task('train') >> task('staging') >> task('replay') >> task('analyze')
