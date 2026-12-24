# demo

The hosted version of this project: type a SMILES, get the predicted 19-receptor
affinity profile and the (unvalidated) projected brain map.

- `api/predict.py` is a serverless function; `api/_engine.py` reimplements the trained
  ridge model in numpy alone, so the deployment needs only numpy and RDKit.
- `api/model.npz` is exported from `artifacts/affinity_baseline.joblib` by
  `scripts/export_demo_model.py`, together with the Hansen atlas and the training
  fingerprints used for the applicability-domain check. Its predictions match
  `smilesbrain.service.predict_molecule` to 3 decimal places.
- `public/index.html` is the whole front end: no build step, no dependencies.

Rebuild the bundle after retraining:

    python -m smilesbrain.data.assemble --affinity-dir data/affinity_merged
    python scripts/train_affinity.py --config configs/affinity_baseline.yaml
    python -m smilesbrain.data.fetch_atlas
    python scripts/export_demo_model.py

The atlas values inside `model.npz` come from the Hansen et al. 2022 PET atlas
(CC BY-NC-SA 4.0, non-commercial); the deployed demo is non-commercial and
attributes it in the page footer.
