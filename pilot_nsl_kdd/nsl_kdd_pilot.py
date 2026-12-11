"""Pilot sample-size study on NSL-KDD (public), mirroring Algorithms 1 and 2 with the hybrid update of the Stage 1 notebook."""
import os, sys, time, argparse
import numpy as np, pandas as pd
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import tensorflow as tf
from tensorflow.keras.layers import Dense
ap = argparse.ArgumentParser(); ap.add_argument('--repeats', type=int, default=10); ap.add_argument('--epochs', type=int, default=30)
ap.add_argument('--eps', type=float, default=0.5); ap.add_argument('--out', default='out'); ap.add_argument('--data', default='NSL-KDD-Dataset/'); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
D = a.data if a.data.endswith('/') else a.data + '/'
cols = ['duration','protocol_type','service','flag','src_bytes','dst_bytes','land','wrong_fragment','urgent','hot','num_failed_logins','logged_in','num_compromised','root_shell','su_attempted','num_root','num_file_creations','num_shells','num_access_files','num_outbound_cmds','is_host_login','is_guest_login','count','srv_count','serror_rate','srv_serror_rate','rerror_rate','srv_rerror_rate','same_srv_rate','diff_srv_rate','srv_diff_host_rate','dst_host_count','dst_host_srv_count','dst_host_same_srv_rate','dst_host_diff_srv_rate','dst_host_same_src_port_rate','dst_host_srv_diff_host_rate','dst_host_serror_rate','dst_host_srv_serror_rate','dst_host_rerror_rate','dst_host_srv_rerror_rate','label','difficulty']
tr = pd.read_csv(D + 'KDDTrain+.txt', header=None, names=cols); te = pd.read_csv(D + 'KDDTest+.txt', header=None, names=cols)
CAT = {}
for c, names in dict(dos='back land neptune pod smurf teardrop mailbomb apache2 processtable udpstorm worm',
    probe='satan ipsweep nmap portsweep mscan saint',
    r2l='guess_passwd ftp_write imap phf multihop warezmaster warezclient spy xlock xsnoop snmpguess snmpgetattack httptunnel sendmail named',
    u2r='buffer_overflow loadmodule rootkit perl sqlattack xterm ps').items():
    for n in names.split(): CAT[n] = c
CAT['normal'] = 'normal'
for df in (tr, te):
    df['cat'] = df['label'].map(CAT); df['y'] = (df['label'] != 'normal').astype('float32')
print('unmapped', set(tr.label[tr.cat.isna()]) | set(te.label[te.cat.isna()]))
tr = tr.dropna(subset=['cat']); te = te.dropna(subset=['cat'])
allx = pd.concat([tr, te]); num = [c for c in cols[:41] if c not in ('protocol_type', 'service', 'flag')]
def enc(df):
    X = pd.get_dummies(df[cols[:41]], columns=['protocol_type', 'service', 'flag'])
    return X
X_all = enc(pd.concat([tr, te])); X_tr, X_te = X_all.iloc[:len(tr)], X_all.iloc[len(tr):]
rng = np.random.RandomState(0); idx = rng.permutation(len(tr)); half = len(tr) // 2
A, B = tr.iloc[idx[:half]], tr.iloc[idx[half:]]; XA, XB = X_tr.iloc[idx[:half]], X_tr.iloc[idx[half:]]
known = A.cat.isin(['normal', 'dos', 'probe']).values; A, XA = A[known], XA[known]
k = int(0.85 * len(A)); fitA, indA = A.iloc[:k], A.iloc[k:]; XfitA, XindA = XA.iloc[:k], XA.iloc[k:]
mn, mx = XfitA[num].min(), XfitA[num].max()
def prep(X):
    X = X.copy().astype('float32')
    X[num] = ((X[num] - mn) / (mx - mn + 1e-9)).clip(0, 5)
    return X.values.astype('float32')
Xfit, Xind, Xpool = prep(XfitA), prep(XindA), prep(XB)
yfit, yind, ypool, catpool = fitA.y.values, indA.y.values, B.y.values, B.cat.values
kn = te.cat.isin(['normal', 'dos', 'probe']).values
Xood, yood = prep(X_te[kn]), te.y.values[kn]
zd = te.cat.isin(['r2l', 'u2r']).values; Xzd = prep(X_te[zd])
print('fit', Xfit.shape, 'ind', Xind.shape, 'pool', Xpool.shape, 'ood', Xood.shape, 'zero-day', Xzd.shape, flush=True)

def base_model():
    tf.keras.utils.set_random_seed(1)
    m = tf.keras.Sequential([tf.keras.layers.Input((Xfit.shape[1],)), Dense(128, activation='relu'), Dense(128, activation='relu'), Dense(64, activation='relu'), Dense(32, activation='relu'), Dense(1, activation='sigmoid')])
    m.compile(optimizer='adam', loss='binary_crossentropy'); m.fit(Xfit, yfit, batch_size=256, epochs=20, verbose=0); return m
base = base_model(); base.save(os.path.join(a.out, 'base.keras'))
def acc(m, X, y=None):
    p = (m.predict(X, batch_size=4096, verbose=0).ravel() > 0.5).astype('float32')
    return 100 * float((p == (1.0 if y is None else y)).mean())
def evaluate(m): return dict(in_dist=acc(m, Xind, yind), ood=acc(m, Xood, yood), zero_day=acc(m, Xzd))
def retrain(Xs, ys):
    b = tf.keras.models.load_model(os.path.join(a.out, 'base.keras'), compile=False)
    new = tf.keras.Sequential()
    for i, l in enumerate(b.layers):
        if i not in (2, 3): l.trainable = False; new.add(l)
        else:
            new.add(l)
            if i == 3: new.add(Dense(32, activation='relu', name='trainable_new'))
    new.compile(optimizer='adam', loss='binary_crossentropy')
    t = time.time(); new.fit(Xs, ys, batch_size=256, epochs=a.epochs, shuffle=True, verbose=0)
    return new, time.time() - t, int(sum(np.prod(w.shape) for w in new.trainable_weights))
rows = [dict(h=0.0, rep=0, **evaluate(base), params=0, time=0.0)]; print(rows[0], flush=True)
for h in (0.05, 0.1, 0.2, 0.5, 1.0):
    for r in range(a.repeats):
        rg = np.random.RandomState(1000 * r + int(h * 1000)); keep = []
        for c in ('normal', 'dos', 'probe', 'r2l', 'u2r'):
            ix = np.where(catpool == c)[0]; keep.append(rg.choice(ix, max(1, int(round(h * len(ix)))), replace=False))
        keep = np.concatenate(keep); tf.keras.backend.clear_session()
        m, t, npar = retrain(Xpool[keep], ypool[keep]); rows.append(dict(h=h, rep=r, **evaluate(m), params=npar, time=t))
        pd.DataFrame(rows).to_csv(os.path.join(a.out, 'results_raw.csv'), index=False)
    print('done h', h, flush=True)
raw = pd.DataFrame(rows); mean = raw[raw.h > 0].groupby('h').mean(numeric_only=True); sd = raw[raw.h > 0].groupby('h').std(numeric_only=True)
mean.to_csv(os.path.join(a.out, 'summary_mean.csv')); sd.to_csv(os.path.join(a.out, 'summary_std.csv'))
hmax = mean.index.max(); ref = mean.loc[hmax]
ok = [h for h in mean.index if all(ref[c] - mean.loc[h, c] <= a.eps for c in ('in_dist', 'ood', 'zero_day'))]
hstar = min(ok) if ok else hmax
open(os.path.join(a.out, 'selected.txt'), 'w').write('h*=%s eps=%s\n%s\n%s' % (hstar, a.eps, raw[raw.h == 0].iloc[0].to_string(), mean.round(3).to_string()))
print('h*', hstar); print(mean.round(2)); print(sd.round(2))
