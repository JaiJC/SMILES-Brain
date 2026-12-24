"""Export the trained affinity model, atlas and training fingerprints for the demo."""
import joblib, numpy as np, pandas as pd, json
b = joblib.load('artifacts/affinity_baseline.joblib')
keys = b['keys']; m = b['model']
W = np.zeros((2048, len(keys)), np.float32); bias = np.zeros(len(keys), np.float32)
fitted = []
for j,k in enumerate(keys):
    est = m.estimators_.get(k)
    if est is None: bias[j]=np.nan; W[:,j]=np.nan; continue
    W[:,j]=est.coef_.astype(np.float32); bias[j]=float(est.intercept_); fitted.append(k)
atlas = pd.read_csv('data/atlas/density_scale100.csv', index_col=0)
used = [k for k in keys if k in atlas.columns]
A = atlas[used].to_numpy().astype(np.float32)
tx = (b['training_X'] > 0.5)
packed = np.packbits(tx, axis=1)
pc = tx.sum(1).astype(np.uint16)
np.savez_compressed('demo/api/model.npz', W=W, bias=bias, atlas=A,
                    pop=pc, packed=packed,
                    keys=np.array(keys), used=np.array(used))
json.dump({"keys":keys,"fitted":fitted,"used":used,"n_train":int(tx.shape[0]),
           "n_regions":int(A.shape[0])}, open('demo/api/meta.json','w'))
print(len(fitted), len(used), A.shape, packed.shape)
