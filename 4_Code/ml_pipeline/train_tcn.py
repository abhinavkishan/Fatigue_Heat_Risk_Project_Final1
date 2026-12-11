"""Temporal Convolutional Network (TCN) forecaster, written in NumPy with hand-derived gradients.

Input : last 8 readings (2 h) x 10 features + 4 static features
Output: change in heart rate at +15 / +30 / +60 min (mean and log-sigma, Gaussian NLL)
        + logit of P(HR >= personal ceiling at any reading within the next 60 min)
"""
import json, sys, numpy as np

WIN, F, S = 8, 10, 4
C, HD = 32, 32
DILS = [1, 2, 4]


def load(prefix):
    meta = json.load(open(prefix + '_meta.json'))
    n = meta['n']
    r = lambda k, w: np.fromfile(f'{prefix}_{k}.f32', np.float32).reshape(n, w).astype(np.float64)
    return dict(X=r('X', WIN * F).reshape(n, WIN, F), S=r('S', S), Y=r('Y', 4), M=r('M', 4), meta=np.array(meta['meta']))


def init(rng):
    P = {}
    fin = F
    for l, d in enumerate(DILS):
        sc = np.sqrt(2.0 / (2 * fin))
        P[f'w1_{l}'] = rng.normal(0, sc, (fin, C)); P[f'w0_{l}'] = rng.normal(0, sc, (fin, C)); P[f'b_{l}'] = np.zeros(C)
        if fin != C:
            P[f'rw_{l}'] = rng.normal(0, np.sqrt(1.0 / fin), (fin, C)); P[f'rb_{l}'] = np.zeros(C)
        fin = C
    P['hw1'] = rng.normal(0, np.sqrt(2.0 / (C + S)), (C + S, HD)); P['hb1'] = np.zeros(HD)
    P['hw2'] = rng.normal(0, 0.05, (HD, 7)); P['hb2'] = np.zeros(7)
    P['hb2'][3:6] = np.log(0.4)   # start sigma ~ 4 bpm
    return P


def shift(x, d):
    xs = np.zeros_like(x); xs[:, d:] = x[:, :-d]; return xs


def unshift(g, d):
    out = np.zeros_like(g); out[:, :-d] = g[:, d:]; return out


def forward(P, X, Sx):
    cache = []
    h = X
    for l, d in enumerate(DILS):
        hs = shift(h, d)
        pre = h @ P[f'w1_{l}'] + hs @ P[f'w0_{l}'] + P[f'b_{l}']
        a = np.maximum(pre, 0)
        res = h @ P[f'rw_{l}'] + P[f'rb_{l}'] if f'rw_{l}' in P else h
        cache.append((h, hs, pre))
        h = a + res
    z = np.concatenate([h[:, -1, :], Sx], 1)
    hp = z @ P['hw1'] + P['hb1']; hd = np.maximum(hp, 0)
    o = hd @ P['hw2'] + P['hb2']
    return o, (cache, h, z, hp, hd)


def loss_grad(P, X, Sx, Y, M, need_grad=True, wcls=1.0):
    o, (cache, hL, z, hp, hd) = forward(P, X, Sx)
    B = X.shape[0]
    mu, ls = o[:, :3], np.clip(o[:, 3:6], -4, 3)
    sig2 = np.exp(2 * ls)
    m = M[:, :3]; nm = np.maximum(m.sum(0), 1)
    r = Y[:, :3] - mu
    nll = ((0.5 * r * r / sig2 + ls) * m).sum(0) / nm
    logit = o[:, 6]; mc = M[:, 3]; nc = max(mc.sum(), 1)
    p = 1 / (1 + np.exp(-logit))
    bce = -((Y[:, 3] * np.log(p + 1e-9) + (1 - Y[:, 3]) * np.log(1 - p + 1e-9)) * mc).sum() / nc
    L = nll.sum() + wcls * bce
    if not need_grad:
        return L, o
    do = np.zeros_like(o)
    do[:, :3] = -(r / sig2) * m / nm
    gls = (1 - r * r / sig2) * m / nm
    gls[(o[:, 3:6] < -4) | (o[:, 3:6] > 3)] = 0
    do[:, 3:6] = gls
    do[:, 6] = wcls * (p - Y[:, 3]) * mc / nc
    G = {}
    G['hw2'] = hd.T @ do; G['hb2'] = do.sum(0)
    dhd = do @ P['hw2'].T; dhp = dhd * (hp > 0)
    G['hw1'] = z.T @ dhp; G['hb1'] = dhp.sum(0)
    dz = dhp @ P['hw1'].T
    dh = np.zeros_like(hL); dh[:, -1, :] = dz[:, :C]
    for l in reversed(range(len(DILS))):
        d = DILS[l]; h, hs, pre = cache[l]
        dpre = dh * (pre > 0)
        G[f'w1_{l}'] = np.einsum('btf,btc->fc', h, dpre)
        G[f'w0_{l}'] = np.einsum('btf,btc->fc', hs, dpre)
        G[f'b_{l}'] = dpre.sum((0, 1))
        dx = dpre @ P[f'w1_{l}'].T + unshift(dpre @ P[f'w0_{l}'].T, d)
        if f'rw_{l}' in P:
            G[f'rw_{l}'] = np.einsum('btf,btc->fc', h, dh); G[f'rb_{l}'] = dh.sum((0, 1))
            dx += dh @ P[f'rw_{l}'].T
        else:
            dx += dh
        dh = dx
    return L, G


def gradcheck():
    rng = np.random.default_rng(0)
    P = init(rng)
    X = rng.normal(size=(6, WIN, F)); Sx = rng.normal(size=(6, S))
    Y = rng.normal(size=(6, 4)); Y[:, 3] = rng.integers(0, 2, 6); M = np.ones((6, 4)); M[0, 1] = 0
    L, G = loss_grad(P, X, Sx, Y, M)
    worst = 0
    for k in P:
        for _ in range(4):
            idx = tuple(rng.integers(0, s) for s in P[k].shape)
            old = P[k][idx]; e = 1e-6
            P[k][idx] = old + e; Lp, _ = loss_grad(P, X, Sx, Y, M, False)
            P[k][idx] = old - e; Lm, _ = loss_grad(P, X, Sx, Y, M, False)
            P[k][idx] = old
            num = (Lp - Lm) / (2 * e); ana = G[k][idx]
            worst = max(worst, abs(num - ana) / max(1e-6, abs(num) + abs(ana)))
    print('gradcheck worst relative error', worst)
    assert worst < 1e-4


def train(epochs=18, bs=512, lr=2e-3, seed=0):
    tr, va = load('data/train'), load('data/val')
    rng = np.random.default_rng(seed)
    P = init(rng)
    mA = {k: np.zeros_like(v) for k, v in P.items()}; vA = {k: np.zeros_like(v) for k, v in P.items()}
    t = 0; best = (1e9, None); n = len(tr['X'])
    for ep in range(epochs):
        perm = rng.permutation(n); tot = 0
        lr_ep = lr * (0.5 * (1 + np.cos(np.pi * ep / epochs)))
        for s in range(0, n, bs):
            b = perm[s:s + bs]
            L, G = loss_grad(P, tr['X'][b], tr['S'][b], tr['Y'][b], tr['M'][b]); tot += L * len(b)
            t += 1
            for k in P:
                g = G[k] + 1e-5 * P[k]
                mA[k] = 0.9 * mA[k] + 0.1 * g; vA[k] = 0.999 * vA[k] + 0.001 * g * g
                P[k] -= lr_ep * (mA[k] / (1 - 0.9 ** t)) / (np.sqrt(vA[k] / (1 - 0.999 ** t)) + 1e-8)
        Lv, _ = loss_grad(P, va['X'], va['S'], va['Y'], va['M'], False)
        print(f'epoch {ep+1:2d}  train {tot/n:.4f}  val {Lv:.4f}', flush=True)
        if Lv < best[0]:
            best = (Lv, {k: v.copy() for k, v in P.items()})
    return best[1]


def export(P, path):
    layers = []
    for l, d in enumerate(DILS):
        L = dict(dil=d, w1=P[f'w1_{l}'].round(5).tolist(), w0=P[f'w0_{l}'].round(5).tolist(), b=P[f'b_{l}'].round(5).tolist())
        if f'rw_{l}' in P:
            L['res'] = 'proj'; L['rw'] = P[f'rw_{l}'].round(5).tolist(); L['rb'] = P[f'rb_{l}'].round(5).tolist()
        else:
            L['res'] = 'id'
        layers.append(L)
    head = dict(w1=P['hw1'].round(5).tolist(), b1=P['hb1'].round(5).tolist(), w2=P['hw2'].round(5).tolist(), b2=P['hb2'].round(5).tolist())
    json.dump(dict(layers=layers, head=head), open(path, 'w'), separators=(',', ':'))


if __name__ == '__main__':
    gradcheck()
    if 'check' in sys.argv:
        sys.exit()
    P = train()
    np.savez('tcn_params.npz', **P)
    export(P, 'tcn_weights.json')
    print('saved')
