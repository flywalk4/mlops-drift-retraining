import json, sys, uuid, sqlite3, requests
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix)
from scipy.stats import chi2_contingency
from common import S, FEATURES, NAME, data, baseline, stage, register, mlflow, client, pd
from app import arm

def write(name,obj):
    tmp = S/(name+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False))
    tmp.replace(S/name)

def monitor():
    from monitor import check
    if not check((S/'scenario').read_text().strip()=='incident'):
        sys.exit(99)

def train():
    from pycaret.classification import ClassificationExperiment
    ref, recent, extra, _ = data()
    frame = pd.concat([ref,recent,extra],ignore_index=True)[FEATURES+['good']]
    exp = ClassificationExperiment()
    exp.setup(data=frame,target='good',session_id=42,normalize=True,fold=3,n_jobs=1,
              log_experiment=True,experiment_name='credit_cv',verbose=False,html=False)
    best = exp.compare_models(include=['lr','rf','et','gbc'],sort='F1',errors='raise',verbose=False)
    board = exp.pull()
    board.to_csv(S/'leaderboard.csv')
    if len(board)!=4:
        raise ValueError(board)
    final = exp.finalize_model(best)
    fitted,_ = exp.save_model(final,str(S/'best_model'),verbose=False)
    # Close PyCaret's session before starting the release run.
    while mlflow.active_run():
        mlflow.end_run()
    mlflow.set_experiment('credit_release')
    with mlflow.start_run(run_name='candidate') as r:
        mlflow.log_params({k:str(v) for k,v in final.get_params(deep=False).items()})
        mlflow.log_metric('cv_f1',float(board.iloc[0]['F1']))
        mlflow.log_artifact(str(S/'leaderboard.csv'))
        mlflow.sklearn.log_model(fitted,'model')
        write('candidate.json',dict(run=r.info.run_id,f1=float(board.iloc[0]['F1'])))

def staging():
    candidate = json.loads((S/'candidate.json').read_text())
    if not candidate['f1'] >= .75:
        raise ValueError('CV F1 below threshold')
    prod = client.get_latest_versions(NAME,stages=['Production']) if any(
        m.name==NAME for m in client.search_registered_models()) else []
    if prod:
        a = prod[0].version
    else:
        from common import save
        a = register(save(baseline()))
        stage(a,'Production')
    b = register(candidate['run'])
    stage(b,'Staging')
    write('routes.json',dict(A=a,B=b,experiment=uuid.uuid4().hex))
    (S/'percent').write_text('50')

def replay():
    holdout = data()[3]
    cfg = json.loads((S/'routes.json').read_text())
    pct = int((S/'percent').read_text())
    for uid,row in holdout.iterrows():
        response = requests.post('http://127.0.0.1:5055/predict',
            json=dict(user_id=str(uid),features=row[FEATURES].to_dict()),timeout=60)
        response.raise_for_status()
        pred = response.json()
        assert pred['arm']==arm(uid,pct) and pred['version']==cfg[pred['arm']]

def analyze():
    cfg = json.loads((S/'routes.json').read_text())
    with sqlite3.connect(S/'requests.db') as db:
        logs = pd.read_sql('SELECT * FROM requests WHERE experiment=?',db,params=[cfg['experiment']])
    target = data()[3].good
    logs.uid = logs.uid.astype(int)
    if len(logs)!=len(target) or set(logs.uid)!=set(target.index):
        raise ValueError('Incomplete or duplicated traffic')
    logs['good'] = logs.uid.map(target)
    table, report = [], {}
    for key in ['A','B']:
        g = logs[logs.arm==key]
        y, p = g.good,g.prediction
        tn,fp,fn,tp = map(int,confusion_matrix(y,p,labels=[0,1]).ravel())
        table.append([tn+tp,fn+fp])
        report[key] = dict(version=cfg[key],n=len(g),accuracy=accuracy_score(y,p),
            precision=precision_score(y,p),recall=recall_score(y,p),f1=f1_score(y,p),
            auc=roc_auc_score(y,g.score),matrix=[[tn,fp],[fn,tp]],
            approval=float(p.mean()),cost=(5*fp+fn)/len(g))
    a,b = report['A'],report['B']
    _,pvalue,_,expected = chi2_contingency(table,correction=False)
    promote = bool(expected.min()>=5 and pvalue<.05 and b['accuracy']>a['accuracy']
                   and b['recall']>=a['recall'] and b['cost']<=a['cost'])
    report.update(pvalue=pvalue,promote=promote,experiment=cfg['experiment'])
    write('ab.json',report)
    run = json.loads((S/'candidate.json').read_text())['run']
    with mlflow.start_run(run_id=run):
        mlflow.log_artifact(str(S/'ab.json'))
        mlflow.log_metric('accuracy_pvalue',pvalue)
        for key in 'AB':
            mlflow.log_metrics({key+'_'+k:v for k,v in report[key].items() if isinstance(v,(float,int))})
    if promote:
        stage(cfg['B'],'Production')
    write('routes.json',dict(A=cfg['B' if promote else 'A'],experiment='after-'+cfg['experiment']))
    print(report)

if __name__=='__main__':
    dict(monitor=monitor,train=train,staging=staging,replay=replay,analyze=analyze)[sys.argv[1]]()
