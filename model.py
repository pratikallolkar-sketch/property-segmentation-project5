"""Train and save model.pkl:  python model.py"""
import pickle
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

import config

PATH = Path(__file__).parent / "model.pkl"
COLUMNS = [field[0] for field in config.FIELDS]


def train():
    df = config.make_data(np.random.default_rng(42))
    X = df[COLUMNS]
    if config.KIND == "classify":
        x1, x2, y1, y2 = train_test_split(X, df.result, test_size=0.2, random_state=42)
        model = DecisionTreeClassifier(max_depth=6, random_state=42).fit(x1, y1)
        print("Test accuracy:", round(accuracy_score(y2, model.predict(x2)), 3))
        names = {c: c for c in model.classes_}
        labels = df.result
    else:
        model = make_pipeline(StandardScaler(),
                              KMeans(n_clusters=config.K, n_init=10, random_state=42))
        raw = model.fit_predict(X)
        print("Silhouette score:", round(silhouette_score(model[0].transform(X), raw), 3))
        order = X.groupby(raw)[COLUMNS[0]].mean().sort_values().index
        names = {int(c): f"Cluster {i}" for i, c in enumerate(order, 1)}
        labels = [names[int(c)] for c in raw]
    profiles = X.groupby(np.asarray(labels)).mean().round(1).to_dict(orient="index")
    bundle = {"model": model, "names": names, "profiles": profiles}
    with open(PATH, "wb") as f:
        pickle.dump(bundle, f)
    return bundle


if __name__ == "__main__":
    train()