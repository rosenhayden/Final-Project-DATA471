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
    p.add_argument(
        "--data-dir",
        type=Path,
        default=HERE / "data",
        help="folder with train.txt",
    )
    p.add_argument(
        "--model",
        type=Path,
        default=HERE / "final_model.joblib",
        help="saved pipeline from the notebook",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="where to write predictions. default: split.pred)",
    )
    args = p.parse_args()

    bundle = joblib.load(args.model)
    pred = predict(bundle, args.data_dir, args.split)

    out = args.out or Path(f"{args.split}.pred")
    np.savetxt(out, pred, fmt="%d")

    ct = args.data_dir / f"{args.split}.CT"
    if ct.exists():
        from sklearn.metrics import f1_score

        y = pd.read_csv(ct, header=None)[0].to_numpy()
        print(f"Macro F1 vs {ct.name}: {f1_score(y, pred, average='macro'):.4f}")


def prepare(data_dir: Path, name: str) -> np.ndarray:
    lines = (data_dir / f"{name}.txt").read_text(encoding="utf-8").splitlines()
    return np.asarray(lines, dtype=object)


def predict(bundle: dict, data_dir: Path, name: str) -> np.ndarray:
    X = prepare(data_dir, name)
    model = bundle["model"] if isinstance(bundle, dict) else bundle
    return model.predict(X).astype(int)


if __name__ == "__main__":
    main()
