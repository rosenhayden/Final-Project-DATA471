import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

K = ["FlightDate", "Tail_Number", "Origin", "CRSDepTime"]
HERE = Path(__file__).resolve().parent

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", required=True, help="split name")
    p.add_argument("--data-dir", type=Path, default=HERE / "task13_bts_ontime",
                   help="folder with split.txt, split.X, feature_names.txt")
    p.add_argument("--model", type=Path, default=HERE / "bts_model.joblib",
                   help="saved bundle from the notebook")
    p.add_argument("--out", type=Path, default=None,
                   help="where to write predictions. default: split.pred)")
    args = p.parse_args()

    bundle = joblib.load(args.model)
    pred = predict(bundle, args.data_dir, args.split)

    out = args.out or Path(f"{args.split}.pred")
    np.savetxt(out, pred, fmt="%d")

    ct = args.data_dir / f"{args.split}.CT"
    if ct.exists():
        from sklearn.metrics import f1_score
        y = pd.read_csv(ct, header=None).iloc[:, 0].to_numpy()
        print(f"F1 vs {ct.name}: {f1_score(y, pred):.4f}")


def prepare(data_dir: Path, name: str, bundle: dict) -> pd.DataFrame:
    #Does the preprocessing done on training data in the notebook.
    keys = pd.read_csv(data_dir / f"{name}.txt", sep="|", header=None)
    keys = keys.apply(lambda c: c.str.split("=", n=1).str[1].str.strip())
    keys.columns = K
    keys["CRSDepTime"] = keys["CRSDepTime"].astype(int)

    feature_names = (data_dir / "feature_names.txt").read_text(encoding="utf-8").splitlines()
    X = pd.read_csv(data_dir / f"{name}.X", sep=r"\s+", header=None)
    X.columns = feature_names

    new_cols = bundle["new_cols"]
    L = bundle["L"]
    feats = keys.merge(L[K + new_cols], on=K, how="left", validate="many_to_one")[new_cols]

    X_new = pd.concat([X, feats], axis=1)
    return X_new[bundle["columns"]]


def predict(bundle: dict, data_dir: Path, name: str) -> np.ndarray:
    #Returns predictions, and
    X_new = prepare(data_dir, name, bundle)
    proba = bundle["model"].predict_proba(X_new)[:, 1]
    return (proba >= bundle["threshold"]).astype(int)

if __name__ == "__main__":
    main()
