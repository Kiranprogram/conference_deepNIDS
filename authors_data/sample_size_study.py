"""
Sample-size study for Deep ResNIDS Stage 1 (malicious packet detector) retraining.
Algorithm 1: for each h, repeat R times: draw h of the retraining pool, retrain (hybrid update from the
authors' notebook), test, log accuracy / trainable params / time.   Algorithm 2: pick the smallest h within eps.

Put this file in the folder that has the CSVs and the baseline model, then run e.g.:
    python sample_size_study.py                      # full run (5 sizes x 10 repeats, 50 epochs)
    python sample_size_study.py --repeats 2 --epochs 5   # quick check first
Needs: pip install tensorflow pandas numpy matplotlib
"""
import argparse, time, os
import numpy as np, pandas as pd
import tensorflow as tf
from tensorflow.keras.layers import Dense

ap = argparse.ArgumentParser()
ap.add_argument('--data', default='.', help='folder with the CSV files and the baseline .h5')
ap.add_argument('--sizes', default='0.05,0.1,0.2,0.5,1.0', help='fractions of the retraining pool (list H)')
ap.add_argument('--repeats', type=int, default=10)
ap.add_argument('--epochs', type=int, default=50)       # 50 = value in the authors' notebook
ap.add_argument('--eps', type=float, default=0.5)       # tolerance in percentage points
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--out', default='results')
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
NF = 1525
P = lambda f: os.path.join(a.data, f)

def load(f):
    df = pd.read_csv(P(f))
    return df

# ---------- data (same files and columns as the authors' retraining notebook) ----------
d17 = load('Malicious_Packet_Detector_Test_Data.csv')          # CICIDS2017
d18 = load('Malicious_Packet_Detector_Test_Data_2018.csv')     # CICIDS2018
bot = load('botnet_train_normalized.csv')                      # Botnet (zero-day) train part
bot_te = load('botnet_test_normalized.csv')                    # Botnet (zero-day) held-out part

def xy(df, pos='Malicious'):
    X = df.iloc[:, 0:NF].values.astype('float32')
    y = (df['Label_binary'] == pos).astype('float32').values
    return X, y
X17, y17 = xy(d17); X18, y18 = xy(d18)
Xb = bot.iloc[:, 0:NF].values.astype('float32'); yb = (bot['Label'] == 'Botnet').astype('float32').values
Xz = bot_te[bot_te['Label'] == 'Botnet'].iloc[:, 0:NF].values.astype('float32')   # zero-day test: attacks only

rng0 = np.random.RandomState(a.seed)
def split(X, y, frac=0.5):
    idx = rng0.permutation(len(X)); k = int(len(X) * frac)
    return (X[idx[:k]], y[idx[:k]]), (X[idx[k:]], y[idx[k:]])
(pool17, test17) = split(X17, y17); (pool18, test18) = split(X18, y18)
# retraining pool = half of 2017 + half of 2018 + botnet train (twice, as in the notebook). Other halves are held-out tests.
pool_X = np.concatenate([pool17[0], pool18[0], Xb, Xb]); pool_y = np.concatenate([pool17[1], pool18[1], yb, yb])
src = np.concatenate([np.zeros(len(pool17[0])), np.ones(len(pool18[0])), np.full(2 * len(Xb), 2)])
print('pool', pool_X.shape, 'test17', test17[0].shape, 'test18', test18[0].shape, 'zero-day', Xz.shape)

def acc(model, X, y=None):
    p = (model.predict(X, batch_size=2048, verbose=0).ravel() > 0.5).astype('float32')
    return 100 * float((p == (1.0 if y is None else y)).mean())
def evaluate(m):
    return dict(in_dist=acc(m, *test17), ood=acc(m, *test18), zero_day=acc(m, Xz))

BASE = [f for f in os.listdir(a.data) if f.lower().startswith('malicious_packet_detector_baseline') and f.endswith('.h5')][0]

def retrain(Xs, ys):
    """hybrid update copied from the authors' notebook: freeze all but layers 2,3, add Dense(32) after layer 3"""
    base = tf.keras.models.load_model(P(BASE), compile=False)
    new = tf.keras.Sequential()
    for i, layer in enumerate(base.layers):
        if i not in (2, 3):
            layer.trainable = False; new.add(layer)
        else:
            new.add(layer)
            if i == 3: new.add(Dense(32, activation='relu', name='trainable_new'))
    new.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    t = time.time(); new.fit(Xs, ys, batch_size=256, epochs=a.epochs, shuffle=True, verbose=0)
    return new, time.time() - t, int(sum(np.prod(w.shape) for w in new.trainable_weights))

rows = []
base_model = tf.keras.models.load_model(P(BASE), compile=False)
rows.append(dict(h=0.0, rep=0, **evaluate(base_model), params=0, time=0.0))   # baseline, no retraining
sizes = [float(s) for s in a.sizes.split(',')]
for h in sizes:
    for r in range(a.repeats):
        rng = np.random.RandomState(1000 * r + int(h * 1000))
        keep = []
        for s in (0, 1, 2):                       # stratified draw: h of every source
            for c in (0, 1):
                ix = np.where((src == s) & (pool_y == c))[0]
                if len(ix): keep.append(rng.choice(ix, max(1, int(round(h * len(ix)))), replace=False))
        keep = np.concatenate(keep)
        tf.keras.backend.clear_session()
        m, t, npar = retrain(pool_X[keep], pool_y[keep])
        rows.append(dict(h=h, rep=r, **evaluate(m), params=npar, time=t))
        print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(a.out, 'results_raw.csv'), index=False)

raw = pd.DataFrame(rows)
summ = raw[raw.h > 0].groupby('h').agg(['mean', 'std'])
summ.to_csv(os.path.join(a.out, 'results_summary.csv'))
mean = raw[raw.h > 0].groupby('h').mean(numeric_only=True)

# ---------- Algorithm 2 ----------
hmax = mean.index.max(); ref = mean.loc[hmax]
ok = [h for h in mean.index if all(ref[c] - mean.loc[h, c] <= a.eps for c in ('in_dist', 'ood', 'zero_day'))]
hstar = min(ok) if ok else hmax
msg = f'selected h* = {hstar} (eps={a.eps} pp, reference h_max={hmax})'
print(msg); open(os.path.join(a.out, 'selected_h.txt'), 'w').write(msg + '\n\n' + mean.round(3).to_string())

import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(6.2, 3.0))
sd = raw[raw.h > 0].groupby('h').std(numeric_only=True).fillna(0)
for c, lab in (('in_dist', 'In-distribution'), ('ood', 'OOD'), ('zero_day', 'Zero-day')):
    ax.errorbar([100 * x for x in mean.index], mean[c], yerr=sd[c], marker='o', capsize=3, label=lab)
ax.axvline(100 * hstar, ls='--', c='gray'); ax.set_xlabel('Retraining sample size h (% of pool)'); ax.set_ylabel('Detection accuracy (%)')
ax.legend(); fig.savefig(os.path.join(a.out, 'fig3.png'), dpi=250, bbox_inches='tight')
