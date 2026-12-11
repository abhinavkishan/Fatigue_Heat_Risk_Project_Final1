"""Cause model: gradient-boosted trees predict heart rate from heat, exertion and fatigue inputs.
Exact Shapley values over the three feature groups (baseline Shapley against a rested,
light-work, ambient-air reference) split the heart-rate elevation into named causes."""
import json, numpy as np
from sklearn.ensemble import GradientBoostingRegressor

def load(p):
    n = json.load(open(p + '_meta.json'))['n']
    return np.fromfile(p + '_C.f32', np.float32).reshape(n, 5).astype(np.float64), np.fromfile(p + '_CY.f32', np.float32).astype(np.float64)

Xtr, ytr = load('data/train'); Xva, yva = load('data/val'); Xte, yte = load('data/test')
gb = GradientBoostingRegressor(n_estimators=150, max_depth=4, learning_rate=0.1, subsample=0.8, random_state=0)
gb.fit(Xtr, ytr)
for nm, X, y in [('val', Xva, yva), ('test', Xte, yte)]:
    p = gb.predict(X); print(nm, 'MAE %.2f bpm  R2 %.3f' % (np.abs(p - y).mean(), 1 - ((p - y) ** 2).mean() / y.var()))
trees = []
for est in gb.estimators_[:, 0]:
    t = est.tree_
    trees.append(dict(f=t.feature.tolist(), t=np.round(t.threshold, 4).tolist(), l=t.children_left.tolist(), r=t.children_right.tolist(),
                      v=np.round(t.value[:, 0, 0], 4).tolist()))
init = float(gb.init_.constant_[0][0]) if hasattr(gb.init_, 'constant_') else float(np.mean(ytr))
json.dump(dict(init=round(init, 4), lr=gb.learning_rate, trees=trees), open('gbm_weights.json', 'w'), separators=(',', ':'))
# sanity: JS-style traversal equals sklearn
def tp(tr, x):
    n = 0
    while tr['l'][n] != -1:
        n = tr['l'][n] if x[tr['f'][n]] <= tr['t'][n] else tr['r'][n]
    return tr['v'][n]
x = Xte[0]; print('export check', gb.predict(x[None])[0], init + gb.learning_rate * sum(tp(t, x) for t in trees))
