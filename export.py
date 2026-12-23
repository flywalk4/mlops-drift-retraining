"""Export aggregate run evidence without raw applications or local paths."""
import json, shutil, sqlite3
from pathlib import Path

out = Path('evidence')
def rows(db,query):
    with sqlite3.connect('state/'+db) as c:
        c.row_factory=sqlite3.Row
        return [dict(x) for x in c.execute(query)]
def dump(name,value):
    (out/name).write_text(json.dumps(value,ensure_ascii=False,indent=2))
for file in ['ab.json','normal.json','incident.json','leaderboard.csv']:
    shutil.copy('state/'+file,out/file)
runs = rows('tracking.db',"""select run_uuid,name,status from runs where experiment_id in
(select experiment_id from experiments where name='credit_cv') order by start_time desc limit 6""")
for r in runs:
    for table in ['params','latest_metrics']:
        r[table]={v['key']:v['value'] for v in rows('tracking.db',f"select key,value from {table} where run_uuid='{r['run_uuid']}'")}
dump('experiments.json',runs)
dump('registry.json',rows('tracking.db','select name,version,current_stage,run_id from model_versions'))
dump('airflow.json',rows('airflow/airflow.db',"""select run_id,task_id,state,duration from task_instance
where dag_id='credit_retraining' and run_id in (select run_id from dag_run where dag_id='credit_retraining' and state='success' order by execution_date desc limit 2)
order by run_id,start_date"""))
