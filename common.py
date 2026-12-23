import os
from pathlib import Path
import mlflow
import pandas as pd
from mlflow import MlflowClient
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
S = ROOT / 'state'
S.mkdir(exist_ok=True)
NAME = 'GermanCredit'
FEATURES = ['months','amount','installment','residence','age','credits','dependents','balance']
mlflow.set_tracking_uri(f'sqlite:///{S}/tracking.db')
client = MlflowClient()

def data():
    import hashlib, requests
    path = S/'german.data'
    if not path.exists():
        r = requests.get('https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data',timeout=60)
        r.raise_for_status()
        path.write_bytes(r.content)
    if hashlib.sha256(path.read_bytes()).hexdigest() != 'b21f3d81db8071257d5ff1deaeba1fd4303b62712e6fcc9715c7a86202cb5871':
        raise ValueError('Unexpected UCI data')
    raw = pd.read_csv(path, sep=' ', header=None)
    d = raw[[1,4,7,10,12,15,17]].copy()
    d.columns = FEATURES[:-1]
    d['balance'] = raw[0].str[-1].astype(int)
    d['sex'] = raw[8].isin(['A92','A95']).map({True:'F',False:'M'})
    d['good'] = (raw[20]==1).astype(int)
    d = d.sample(frac=1,random_state=42)
    return d.iloc[:300].copy(), d.iloc[300:500].copy(), d.iloc[500:700].copy(), d.iloc[700:].copy()

def baseline():
    ref = data()[0]
    return make_pipeline(StandardScaler(), LogisticRegression()).fit(ref[FEATURES],ref.good)

def stage(version, target):
    client.transition_model_version_stage(NAME,version,target,archive_existing_versions=True)

def save(obj):
    with mlflow.start_run() as run:
        mlflow.sklearn.log_model(obj,'model')
        return run.info.run_id

def register(run):
    return mlflow.register_model(f'runs:/{run}/model',NAME).version
