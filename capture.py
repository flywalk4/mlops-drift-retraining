"""Save Prometheus API responses and the real Alerts page after each scenario."""
from pathlib import Path
import json, sys, time, urllib.request
from playwright.sync_api import sync_playwright
out = Path('evidence')
scenario = sys.argv[1]
url = 'http://127.0.0.1:9090'
def get(path):
    return json.load(urllib.request.urlopen(url+'/api/v1/'+path,timeout=5))['data']
for _ in range(35):
    rules = get('rules')['groups'][0]['rules']
    if len(rules)==3 and all(r['health']=='ok' and r['state']==('inactive' if scenario=='normal' else 'firing') for r in rules) and get('query?query=up')['result'][0]['value'][1]=='1':
        break
    time.sleep(1)
else:
    raise RuntimeError(rules)
(out/f'{scenario}-alerts.json').write_text(json.dumps(get('alerts'),indent=2))
(out/f'{scenario}-rules.json').write_text(json.dumps(rules,indent=2))
with sync_playwright() as pw:
    browser = pw.chromium.launch(channel='chrome')
    page = browser.new_page(viewport={'width':1400,'height':800})
    page.goto(url+'/alerts')
    page.get_by_text('CreditF1Low',exact=False).first.wait_for(timeout=10000)
    page.get_by_text('CreditF1Low',exact=False).first.click()
    page.wait_for_timeout(1000)
    page.screenshot(path=str(out/f'{scenario}.png'),full_page=True)
    print(page.locator('body').inner_text()[:800])
    browser.close()
