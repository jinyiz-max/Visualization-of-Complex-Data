"""Build the model the server loads (server/model/bundle.joblib) and the data files the repository ships.

    python scripts/build_model.py                       # from the data already in data/ (fresh clone)
    python scripts/build_model.py --import-from ../ML-Project   # first time: copy data in from the ML project

The model is the one the CSCI 6364 paper found best: an RBF-kernel SVM on the 38 features, trained on the
"diverse" synthetic recipe (2,000 clips per class, seed 0), with Platt-scaled probabilities so it can report
how sure it is.
Everything the app says about real-world reliability is measured here, on the 121 real recordings that both
listeners labelled the same, using exactly the decision rule the server uses (the most probable class).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.decomposition import PCA
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
import audio_features as af  # noqa: E402

DATA = Path(os.environ.get("SSOFF_DATA", ROOT / "data"))
CLASSES = ["clean", "wind", "hum", "clipping", "noise"]
BANDS = [("below 40%", 0.0, 0.4), ("40 to 60%", 0.4, 0.6), ("60 to 80%", 0.6, 0.8), ("80% and up", 0.8, 1.01)]
VERSION = "svm-diverse-seed0-1.0"


# --- 1. bring the data into this repository (once) ------------------------------------------------------
def import_from_ml_project(ml: Path) -> None:
    raw = ml / "data" / "raw"
    feats = raw / "features"
    for name, target in [("diverse_train_n2000_seed0.npz", "train_features.npz"),
                         ("diverse_synth_test_n400_seed1000.npz", "synth_test_features.npz")]:
        src = feats / name
        if not src.exists():
            sys.exit(f"Missing {src}. Copy data/raw/features/ from the project's Google Drive first.")
        shutil.copy(src, DATA / target)
    res = sorted((raw / "results").glob("experiments_n2000_s10*.json"))
    if res:
        shutil.copy(res[-1], DATA / "experiments.json")
    sources = pd.read_csv(ml / "data" / "manifests" / "sources.csv", dtype=str).fillna("")
    lab = {w: pd.read_csv(ml / "data" / "manifests" / f"labels_{w}.csv", dtype=str) for w in "AB"}
    real = (sources[sources.role == "real_test"][["source_id", "label", "local_path", "device", "location_note"]]
            .rename(columns={"label": "intended"})
            .merge(lab["A"].rename(columns={"label": "label_a"}), on="source_id", how="left")
            .merge(lab["B"].rename(columns={"label": "label_b"}), on="source_id", how="left").fillna(""))
    real["final"] = np.where((real.label_a == real.label_b) & real.label_a.isin(CLASSES), real.label_a, "")
    real = real[real.final != ""].reset_index(drop=True)
    # The real recordings are our own voices, so the audio stays out of this repository: only each clip's
    # 38 features, labels and its path inside the ML project's data/raw folder are saved.
    rows = []
    for r in real.itertuples():
        src = raw / r.local_path
        if not src.exists():
            sys.exit(f"Missing real clip {src}. Copy data/raw/team/real_test/ from Google Drive first.")
        y, _ = af.librosa.load(src, sr=af.SAMPLE_RATE, mono=True)
        rows.append(af.extract(af.most_active_window(y)[0]))
    out = real[["source_id", "intended", "label_a", "label_b", "final", "device"]].copy()
    out["file"] = real["local_path"].to_numpy()
    out = pd.concat([out.reset_index(drop=True), pd.DataFrame(rows, columns=af.FEATURE_NAMES)], axis=1)
    out.to_csv(DATA / "real_clips.csv", index=False)
    print(f"Imported {len(out)} agreed real clips, the training features and the experiment results.")


# --- 2. train and measure ---------------------------------------------------------------------------------
def build() -> None:
    tr = np.load(DATA / "train_features.npz", allow_pickle=False)
    te = np.load(DATA / "synth_test_features.npz", allow_pickle=False)
    real = pd.read_csv(DATA / "real_clips.csv")
    Xr, yr = real[af.FEATURE_NAMES].to_numpy(np.float32), real["final"].to_numpy()

    # SVC(probability=True) fits Platt scaling with internal cross-validation. scikit-learn 1.9 deprecates the
    # argument in favour of CalibratedClassifierCV(SVC(), ensemble=False), but we tried that and on the real
    # recordings it put 113 of 121 clips above 80% confidence while getting only 55% of them right. This
    # version spreads its confidence more honestly (see the reliability table), so we keep it and pin
    # scikit-learn to 1.9.x in server/requirements.txt.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        model = make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced", probability=True,
                                                    random_state=0))
        model.fit(tr["X"], tr["y"])

    def decide(X):
        P = model.predict_proba(X)
        return np.asarray(model.classes_)[P.argmax(1)], P.max(1)

    ps, _ = decide(te["X"])
    pr, conf = decide(Xr)
    synth_f1 = f1_score(te["y"], ps, labels=CLASSES, average="macro", zero_division=0)
    real_f1 = f1_score(yr, pr, labels=CLASSES, average="macro", zero_division=0)
    rng = np.random.default_rng(0)
    boot = [f1_score(yr[i], pr[i], labels=CLASSES, average="macro", zero_division=0)
            for i in (rng.integers(0, len(yr), len(yr)) for _ in range(2000))]
    majority = pd.Series(tr["y"]).mode()[0]
    maj_f1 = f1_score(yr, np.full(len(yr), majority), labels=CLASSES, average="macro", zero_division=0)

    reliability = []
    for name, lo, hi in BANDS:
        m = (conf >= lo) & (conf < hi)
        reliability.append({"name": name, "low": lo, "high": hi, "n": int(m.sum()),
                            "accuracy": round(float((pr[m] == yr[m]).mean()), 3) if m.any() else None})
    real_precision = {c: {"n": int((pr == c).sum()),
                          "precision": round(float((yr[pr == c] == c).mean()), 3) if (pr == c).any() else None,
                          "recall": round(float((pr[yr == c] == c).mean()), 3) if (yr == c).any() else None,
                          "support": int((yr == c).sum())} for c in CLASSES}

    imp = permutation_importance(model, Xr, yr, scoring="f1_macro", n_repeats=20, random_state=0)
    importance = (pd.DataFrame({"feature": af.FEATURE_NAMES, "importance": imp.importances_mean,
                                "sd": imp.importances_std}).sort_values("importance", ascending=False)
                  .head(12).round(4).to_dict("records"))

    pca = PCA(n_components=2, random_state=0).fit(model[0].transform(tr["X"]))
    idx = np.random.default_rng(1).choice(len(tr["X"]), size=min(1500, len(tr["X"])), replace=False)
    pts_tr = pca.transform(model[0].transform(tr["X"][idx]))
    pts_re = pca.transform(model[0].transform(Xr))
    map_points = ([{"x": round(float(a), 3), "y": round(float(b), 3), "set": "synthetic training clip",
                    "label": str(l), "id": ""} for (a, b), l in zip(pts_tr, tr["y"][idx])]
                  + [{"x": round(float(a), 3), "y": round(float(b), 3), "set": "real recording", "label": str(l),
                      "id": str(i), "predicted": str(p), "correct": bool(l == p)}
                     for (a, b), l, i, p in zip(pts_re, yr, real["source_id"], pr)])

    failures = (pd.DataFrame({"id": real["source_id"], "file": real["file"], "true": yr, "predicted": pr,
                              "confidence": conf.round(3)})
                .query("true != predicted").sort_values("confidence", ascending=False))

    gap_table, seed_table = None, None
    if (DATA / "experiments.json").exists():
        ex = json.loads((DATA / "experiments.json").read_text())
        gap_table, seed_table = ex.get("h1_table"), ex.get("h2_table")

    first = int(np.where(yr == "clipping")[0][0]) if (yr == "clipping").any() else 0
    bundle = {
        "model": model, "version": VERSION, "model_type": "RBF-kernel SVM (scikit-learn SVC, Platt-scaled probabilities)",
        "trained_on": f"{len(tr['y']):,} synthetic clips (diverse recipe, seed 0)",
        "sklearn_version": sklearn.__version__, "classes": CLASSES, "feature_names": af.FEATURE_NAMES,
        "metrics": {"synthetic_macro_f1": round(float(synth_f1), 3), "synthetic_n": int(len(te["y"])),
                    "real_macro_f1": round(float(real_f1), 3),
                    "real_macro_f1_ci95": [round(float(np.percentile(boot, 2.5)), 3),
                                           round(float(np.percentile(boot, 97.5)), 3)],
                    "real_accuracy": round(float(accuracy_score(yr, pr)), 3), "real_n": int(len(yr)),
                    "majority_baseline_real_macro_f1": round(float(maj_f1), 3),
                    "real_class_counts": pd.Series(yr).value_counts().reindex(CLASSES).fillna(0).astype(int).to_dict()},
        "reliability": reliability, "real_precision": real_precision,
        "confusion_real": {"labels": CLASSES, "matrix": confusion_matrix(yr, pr, labels=CLASSES).tolist()},
        "gap_table": gap_table, "seed_table": seed_table, "importance": importance,
        "pca": pca, "map_points": map_points, "failures": failures.head(25).to_dict("records"),
        "example_features": {k: round(float(v), 4) for k, v in zip(af.FEATURE_NAMES, Xr[first])},
        "limits": [
            "Trained only on synthetic defects; real recordings score much lower than synthetic ones.",
            f"Real test set: {len(yr)} clips from two speakers on their own phones, unbalanced by class.",
            "One label per clip: a recording with two problems (say wind and clipping) gets only one answer.",
            "Listens to the 3 seconds with the most talking, so a defect elsewhere in a long file can be missed.",
            "Real hum is usually mistaken for noise; treat a 'noise' answer on a humming recording with care.",
        ],
    }
    out = Path(os.environ.get("SSOFF_BUNDLE", ROOT / "server" / "model" / "bundle.joblib"))
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out, compress=3)
    print(json.dumps(bundle["metrics"], indent=1))
    print("reliability:", reliability)
    print(f"Saved {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--import-from", type=Path, help="path to the ML-Project repository (with data/raw from Drive)")
    a = ap.parse_args()
    DATA.mkdir(exist_ok=True)
    if a.import_from:
        import_from_ml_project(a.import_from)
    build()
