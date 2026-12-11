import json
src = open('src.html').read()
gen = open('gen.js').read()
models = dict(
    tcn=json.load(open('tcn_weights.json')),
    gbm=json.load(open('gbm_weights.json')),
    bg=json.load(open('shap_background.json')),
    eval=json.load(open('eval_results.json')),
)
models['threshold'] = models['eval']['threshold']
models['eval'].pop('origEpisodes', None)
out = src.replace('/*__GEN__*/', gen).replace('/*__MODELS__*/null', json.dumps(models, separators=(',', ':')))
assert '/*__' not in out
open('fatigue_risk_demo_v5.html', 'w').write(out)
print('built', len(out) // 1024, 'KB')
