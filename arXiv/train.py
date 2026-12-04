import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

HERE = Path(__file__).resolve().parent
SEED = 471


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=HERE / "data")
    p.add_argument("--out", type=Path, default=HERE / "fresh_final_model.joblib")
    args = p.parse_args()

    X = np.asarray(
        (args.data_dir / "train.txt").read_text(encoding="utf-8").splitlines(),
        dtype=object,
    )
    y = pd.read_csv(args.data_dir / "train.CT", header=None)[0].to_numpy()

    features = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.9,
                    sublinear_tf=True,
                    dtype=np.float32,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=5,
                    sublinear_tf=True,
                    dtype=np.float32,
                ),
            ),
        ],
        transformer_weights={"word": 1.0, "char": 0.35},
    )

    clf = Pipeline(
        [
            ("tfidf", features),
            ("model", LinearSVC(C=0.25, random_state=SEED)),
        ]
    )

    clf.fit(X, y)
    joblib.dump(clf, args.out)
    print(f"Saved model to {args.out}")


if __name__ == "__main__":
    main()
