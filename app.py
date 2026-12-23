import hashlib, json, sqlite3, time
from functools import lru_cache
from flask import Flask, Response, request, abort
from common import S, FEATURES, NAME, mlflow, pd

app = Flask(__name__)

@app.get('/metrics')
def metrics():
    r = json.loads((S/'current.json').read_text())
    return Response(f"credit_f1 {r['f1']}\ncredit_age_drift {int(r['drift'])}\n"
                    f"credit_fairness_failed {int(r['fairness']=='FAIL')}\n",
                    mimetype='text/plain')

@lru_cache(maxsize=3)
def load(version):
    return mlflow.sklearn.load_model(f'models:/{NAME}/{version}')

def arm(uid, pct):
    bucket = int(hashlib.sha256(str(uid).encode()).hexdigest(),16)%100
    return 'B' if bucket < pct else 'A'

@app.post('/predict')
def predict():
    body = request.get_json()
    config = json.loads((S/'routes.json').read_text())
    pct = int((S/'percent').read_text())
    if not 0 <= pct <= 100:
        abort(400)
    uid = str(body['user_id'])
    group = arm(uid,pct) if config.get('B') else 'A'
    version = config[group]
    x = {k:float(body['features'][k]) for k in FEATURES}
    prob = float(load(version).predict_proba(pd.DataFrame([x]))[0,1])
    row = dict(ts=time.time(), experiment=config['experiment'], uid=uid, arm=group,
               version=version, features=json.dumps(x), score=prob, prediction=int(prob>=.5))
    with sqlite3.connect(S/'requests.db') as db:
        db.execute('CREATE TABLE IF NOT EXISTS requests(ts REAL, experiment TEXT, uid TEXT, arm TEXT, version TEXT, features TEXT, score REAL, prediction INTEGER)')
        db.execute('INSERT INTO requests VALUES (?,?,?,?,?,?,?,?)',tuple(row.values()))
    return row

if __name__ == '__main__':
    app.run(host='127.0.0.1',port=5055)
