"""Оптическое распознавание цифр. Эксперимент с градиентами."""
import os
for var in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[var] = '1'
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
from io import BytesIO
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
SOURCE = ('https://archive.ics.uci.edu/static/public/80/'
          'optical+recognition+of+handwritten+digits.zip')
SEEDS = (15, 42, 87)
MODES = ('sigmoid', 'tanh', 'relu-X', 'relu-He')


def load():
    paths = [Path('optdigits.' + s) for s in ('tra', 'tes')]
    if not all(p.exists() for p in paths):
        with urlopen(SOURCE, timeout=60) as response:
            zipdata = ZipFile(BytesIO(response.read()))
        for p in paths:
            p.write_bytes(zipdata.read(p.name))
    pairs = []
    for p, count in zip(paths, (3823, 1797)):
        raw = np.loadtxt(p, delimiter=',', dtype=int)
        assert raw.shape == (count, 65)
        x, y = raw[:, :-1], raw[:, -1]
        assert x.min() >= 0 and x.max() <= 16
        assert set(y) == set(range(10))
        pairs.append((x / 16., y))
    return pairs


def split(x, y):
    rng = np.random.default_rng(2026)
    train, valid = [], []
    for label in range(10):
        ids = rng.permutation(np.flatnonzero(y == label))
        valid.extend(ids[:76])
        train.extend(ids[76:])
    a, b = rng.permutation(train), rng.permutation(valid)
    return (x[a], y[a]), (x[b], y[b])


class Net:
    def __init__(self, mode, depth, seed):
        self.mode = mode
        rng = np.random.default_rng(seed)
        self.w, self.b = [], []
        for i in range(depth + 1):
            m = 10 if i == depth else 64
            var = 2 / (64 + m)
            if mode == 'relu-He' and i < depth:
                var = 2 / 64
            self.w.append(rng.normal(0, np.sqrt(var), (64, m)))
            self.b.append(np.zeros(m))

    def forward(self, x):
        self.a = [x]
        for w, b in zip(self.w[:-1], self.b[:-1]):
            z = self.a[-1] @ w + b
            if self.mode == 'sigmoid':
                a = 1 / (1 + np.exp(-z))
            elif self.mode == 'tanh':
                a = np.tanh(z)
            else:
                a = np.maximum(0, z)
            self.a.append(a)
        z = self.a[-1] @ self.w[-1] + self.b[-1]
        e = np.exp(z - z.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    def evaluate(self, x, y):
        p = self.forward(x)
        loss = -np.log(p[np.arange(len(y)), y]).mean()
        return loss, (p.argmax(axis=1) == y).mean()

    def backward(self, x, y):
        d = self.forward(x)
        d[np.arange(len(y)), y] -= 1
        d /= len(y)
        dw, db, rms = [], [], []
        for i in reversed(range(len(self.w))):
            a = self.a[i]
            dw.append(a.T @ d)
            db.append(d.sum(axis=0))
            if i:
                if self.mode == 'sigmoid':
                    deriv = a * (1 - a)
                elif self.mode == 'tanh':
                    deriv = 1 - a ** 2
                else:
                    deriv = a > 0
                d = (d @ self.w[i].T) * deriv
                rms.append(np.sqrt(np.mean(d ** 2)))
        return dw[::-1], db[::-1], rms[::-1]


def check(x, y):
    errors = []
    for mode in MODES:
        net = Net(mode, 2, 15)
        dw, _, _ = net.backward(x, y)
        for i, g in enumerate(dw):
            pos = np.unravel_index(abs(g).argmax(), g.shape)
            old = net.w[i][pos]
            h = 1e-6
            net.w[i][pos] = old + h
            hi = net.evaluate(x, y)[0]
            net.w[i][pos] = old - h
            lo = net.evaluate(x, y)[0]
            net.w[i][pos] = old
            errors.append(abs((hi-lo)/(2*h) - g[pos]))
    print('CHECK', max(errors), flush=True)
    Path('check.txt').write_text(str(max(errors)))
    assert max(errors) < 1e-5


def fit(train, valid, mode, depth, seed):
    x, y = train
    rng = np.random.default_rng(seed + 1000)
    net = Net(mode, depth, seed)
    rows = []
    for epoch in range(26):
        if epoch:
            order = rng.permutation(len(y))
            for j in range(0, len(y), 64):
                idx = order[j:j+64]
                dw, db, _ = net.backward(x[idx], y[idx])
                for i in range(depth + 1):
                    net.w[i] -= 0.05 * dw[i]
                    net.b[i] -= 0.05 * db[i]
        _, _, g = net.backward(x[:256], y[:256])
        loss, acc = net.evaluate(*valid)
        rows.append(dict(mode=mode, depth=depth, seed=seed,
                         epoch=epoch, loss=loss, acc=acc,
                         ratio=g[0]/g[-1], **{
                             f'g{i+1}': v for i, v in enumerate(g)}))
    return net, rows


def main():
    source, test = load()
    train, valid = split(*source)
    check(train[0][:12], train[1][:12])
    rows, models = [], {}
    for mode in MODES:
        for depth in (2, 5, 10):
            for seed in SEEDS:
                net, history = fit(train, valid, mode, depth, seed)
                rows.extend(history)
                models[mode, depth, seed] = net
    df = pd.DataFrame(rows)
    df.to_csv('history.csv', index=False)
    keys = ['mode', 'depth']
    stats = df[df.epoch == 25].groupby(keys).acc.agg(['mean','std'])
    stats['r0'] = df[df.epoch == 0].groupby(keys).ratio.median()
    stats['r25'] = df[df.epoch == 25].groupby(keys).ratio.median()
    stats.to_csv('summary.csv')
    print(stats.to_csv())
    mode, depth = stats['mean'].idxmax()
    # Номер запуска задан заранее, тест не участвует в выборе.
    net = models[mode, depth, SEEDS[0]]
    x, y = test
    p = net.forward(x)
    pred = p.argmax(axis=1)
    cm = np.zeros((10, 10), dtype=int)
    np.add.at(cm, (y, pred), 1)
    np.savetxt('confusion.csv', cm, fmt='%d', delimiter=',')
    np.save('probabilities.npy', p)
    print('TEST', mode, depth, cm.trace(), net.evaluate(x, y))
    print(cm)


if __name__ == '__main__':
    main()
