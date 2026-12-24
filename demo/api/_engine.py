"""SMILES to receptor affinities to a brain map, with numpy only.

Same maths as the smilesbrain package (ridge per receptor on 2048-bit Morgan
fingerprints, z-scored weights projected through the Hansen PET atlas); the
weights are exported from the trained artifact so the demo cannot drift from it.
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_B = np.load(os.path.join(HERE, "model.npz"), allow_pickle=False)
META = json.load(open(os.path.join(HERE, "meta.json")))
W, BIAS, ATLAS = _B["W"], _B["bias"], _B["atlas"]
PACKED, POP = _B["packed"], _B["pop"]
KEYS = [str(k) for k in _B["keys"]]
USED = [str(k) for k in _B["used"]]
LUT = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1).astype(np.uint16)
OUT_OF_DOMAIN = 0.3


def fingerprint(smiles):
    """2048-bit Morgan fingerprint (radius 2), or None if the SMILES does not parse."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    bits = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
    arr = np.zeros(2048, dtype=np.float32)
    from rdkit.DataStructs import ConvertToNumpyArray

    ConvertToNumpyArray(bits, arr)
    return arr


def max_training_tanimoto(fp):
    """Highest Tanimoto similarity to any training molecule."""
    q = np.packbits(fp > 0.5)
    inter = LUT[np.bitwise_and(PACKED, q)].sum(1)
    union = POP.astype(np.int32) + int(LUT[q].sum()) - inter
    return float(np.max(np.where(union > 0, inter / np.maximum(union, 1), 1.0)))


def predict(smiles):
    fp = fingerprint(smiles)
    if fp is None:
        raise ValueError("Could not parse that SMILES.")
    affinity = fp @ W + BIAS
    weights = (affinity - affinity.mean()) / (affinity.std() + 1e-8)
    regions = ATLAS @ weights[[KEYS.index(k) for k in USED]]
    similarity = max_training_tanimoto(fp)
    return {
        "smiles": smiles,
        "receptors": [{"key": k, "pchembl": round(float(v), 3)}
                      for k, v in zip(KEYS, affinity)],
        "regions": [round(float(v), 4) for v in regions],
        "max_training_tanimoto": round(similarity, 3),
        "out_of_domain": bool(similarity < OUT_OF_DOMAIN),
        "n_train": META["n_train"],
    }
