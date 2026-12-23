from evidently import ColumnMapping
import json, sys
from evidently.report import Report
from evidently.metrics import ColumnDriftMetric
from evidently.test_suite import TestSuite
from evidently.tests import TestColumnValueMean
from sklearn.metrics import f1_score
from common import S, FEATURES, data, baseline

def check(incident):
    ref, batch, _, _ = data()
    if incident:
        batch.age += 12
    report = Report(metrics=[ColumnDriftMetric(column_name='age',stattest='ks',stattest_threshold=.05)])
    report.run(reference_data=ref[['age']], current_data=batch[['age']])
    drift = report.as_dict()['metrics'][0]['result']
    batch['approval'] = baseline().predict(batch[FEATURES])
    if incident:
        # Ошибка в политике выдачи после скоринга. Модель не использует пол.
        batch.loc[batch.sex=='F','approval'] = 0
    rates = batch.groupby('sex').approval.mean().to_dict()
    lower, upper = sorted(rates,key=rates.get)
    if rates[upper] == 0:
        raise ValueError('No approvals, ratio undefined')
    # Evidently проверяет среднее бинарного решения менее одобряемой группы.
    tests = TestSuite(tests=[TestColumnValueMean(column_name='approval',gte=.8*rates[upper])])
    tests.run(column_mapping=ColumnMapping(numerical_features=['approval']), current_data=batch.loc[batch.sex==lower,['approval']],
              reference_data=batch.loc[batch.sex==upper,['approval']])
    status = tests.as_dict()['tests'][0]['status']
    if status not in ('SUCCESS','FAIL'):
        raise RuntimeError(tests.as_dict())
    result = dict(p=drift['drift_score'], drift=bool(drift['drift_detected']),
                  rates=rates, counts=batch.sex.value_counts().to_dict(),
                  tested=lower, ratio=rates[lower]/rates[upper], fairness=status,
                  f1=f1_score(batch.good,batch.approval))
    prefix = 'incident' if incident else 'normal'
    report.save_html(str(S/f'{prefix}-drift.html'))
    tests.save_html(str(S/f'{prefix}-fairness.html'))
    (S/f'{prefix}.json').write_text(json.dumps(result,indent=2))
    (S/'tmp.json').write_text(json.dumps(result))
    (S/'tmp.json').replace(S/'current.json')
    print(result)
    return result['drift']

if __name__ == '__main__':
    check(sys.argv[1]=='incident')
