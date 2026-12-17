"""Compare each from-scratch model with scikit-learn on the same data. Writes docs/results.json."""
import json, time
from pathlib import Path
import numpy as np
from sklearn import datasets, linear_model, neighbors, tree, ensemble, naive_bayes, cluster, metrics
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from . import LinearRegression, LogisticRegression, KNN, DecisionTree, RandomForest, GaussianNB, KMeans, accuracy, r2


def timed(f):
    t = time.perf_counter(); r = f(); return r, time.perf_counter() - t


def main(out="docs"):
    rows = []
    sets = {"breast_cancer": datasets.load_breast_cancer(return_X_y=True),
            "synthetic_8d": datasets.make_classification(1500, 8, n_informative=5, random_state=1)}
    for dn, (X, y) in sets.items():
        X = StandardScaler().fit_transform(X)
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
        pairs = [("Logistic regression", LogisticRegression(lr=0.5, epochs=3000), linear_model.LogisticRegression()),
                 ("k-NN (k=5)", KNN(5), neighbors.KNeighborsClassifier(5)),
                 ("Decision tree (depth 5)", DecisionTree(max_depth=5), tree.DecisionTreeClassifier(max_depth=5, random_state=0)),
                 ("Random forest (30 trees)", RandomForest(30, 8), ensemble.RandomForestClassifier(30, max_depth=8, random_state=0)),
                 ("Gaussian naive Bayes", GaussianNB(), naive_bayes.GaussianNB())]
        for name, mine, ref in pairs:
            _, t1 = timed(lambda: mine.fit(Xtr, ytr)); a1 = accuracy(yte, mine.predict(Xte))
            _, t2 = timed(lambda: ref.fit(Xtr, ytr)); a2 = float(ref.score(Xte, yte))
            rows.append({"dataset": dn, "model": name, "scratch_acc": round(a1, 4), "sklearn_acc": round(a2, 4),
                         "scratch_s": round(t1, 3), "sklearn_s": round(t2, 3)})
    X, y = datasets.make_blobs(600, centers=4, cluster_std=0.9, random_state=2)
    a, b = KMeans(4).fit(X), cluster.KMeans(4, n_init=5, random_state=0).fit(X)
    kmeans = {"scratch_inertia": round(float(a.inertia_), 2), "sklearn_inertia": round(float(b.inertia_), 2),
              "scratch_ari": round(metrics.adjusted_rand_score(y, a.labels_), 4)}
    Path(out).mkdir(exist_ok=True)
    (Path(out) / "results.json").write_text(json.dumps({"classification": rows, "kmeans": kmeans}, indent=1))
    return rows, kmeans


if __name__ == "__main__":
    r, k = main()
    for x in r:
        print(x)
    print(k)
