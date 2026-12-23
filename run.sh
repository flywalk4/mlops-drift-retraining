#!/bin/bash
set -eu
cd "$(dirname "$0")"
source env.sh
case "$1" in
  init)
    uv venv --python 3.11 .venv
    uv pip sync --python .venv/bin/python requirements.lock
    uv venv --python 3.11 .air
    uv pip sync --python .air/bin/python airflow.lock
    .air/bin/airflow db migrate
    echo normal > state/scenario
    .venv/bin/python monitor.py normal ;;
  flask) exec .venv/bin/python app.py ;;
  prom) exec prometheus --config.file=monitoring/prometheus.yml --storage.tsdb.path=state/prom --web.listen-address=127.0.0.1:9090 ;;
  normal|incident)
    echo "$1" > state/scenario
    exec .air/bin/airflow dags test credit_retraining "$(date -u +%Y-%m-%dT%H:%M:%S+00:00)" ;;
  ui) exec .venv/bin/mlflow ui --backend-store-uri "sqlite:///$PWD/state/tracking.db" --port 5056 ;;
  *) exit 2 ;;
esac
