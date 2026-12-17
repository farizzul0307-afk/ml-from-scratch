"""Eight classic models using only NumPy. Each follows fit / predict."""
from __future__ import annotations
import numpy as np


def accuracy(y, p):
    return float(np.mean(np.asarray(y) == np.asarray(p)))


def r2(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


class LinearRegression:
    """Ordinary least squares via the normal equation (solved with lstsq for stability)."""
    def fit(self, X, y):
        A = np.c_[np.ones(len(X)), X]
        w, *_ = np.linalg.lstsq(A, y, rcond=None)
        self.intercept_, self.coef_ = w[0], w[1:]
        return self

    def predict(self, X):
        return X @ self.coef_ + self.intercept_


class LogisticRegression:
    """Binary logistic regression with L2 penalty, trained by batch gradient descent."""
    def __init__(self, lr=0.1, epochs=2000, l2=1.0, tol=1e-9):
        self.lr, self.epochs, self.l2, self.tol = lr, epochs, l2, tol

    @staticmethod
    def _sig(z):
        return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

    def fit(self, X, y):
        n, d = X.shape
        self.w, self.b = np.zeros(d), 0.0
        prev = np.inf
        for _ in range(self.epochs):
            p = self._sig(X @ self.w + self.b)
            gw = X.T @ (p - y) / n + self.l2 * self.w / n
            gb = (p - y).mean()
            self.w -= self.lr * gw
            self.b -= self.lr * gb
            loss = -np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))
            if abs(prev - loss) < self.tol:
                break
            prev = loss
        return self

    def predict_proba(self, X):
        return self._sig(X @ self.w + self.b)

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)


class KNN:
    """k-nearest neighbours classifier (Euclidean, majority vote, ties go to the lowest label)."""
    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        self.X, self.y = np.asarray(X, float), np.asarray(y)
        self.classes_ = np.unique(self.y)
        return self

    def predict(self, X):
        X = np.asarray(X, float)
        d = (X ** 2).sum(1)[:, None] - 2 * X @ self.X.T + (self.X ** 2).sum(1)[None, :]
        idx = np.argsort(d, axis=1, kind="stable")[:, : self.k]
        votes = np.stack([(self.y[idx] == c).sum(1) for c in self.classes_], axis=1)
        return self.classes_[votes.argmax(1)]


class DecisionTree:
    """CART classifier using Gini impurity with max depth and min samples per leaf."""
    def __init__(self, max_depth=6, min_leaf=2, max_features=None, seed=0):
        self.max_depth, self.min_leaf, self.max_features = max_depth, min_leaf, max_features
        self.rng = np.random.default_rng(seed)

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        yi = np.searchsorted(self.classes_, y)
        self.tree = self._grow(np.asarray(X, float), yi, 0)
        return self

    @staticmethod
    def _gini(counts):
        n = counts.sum()
        return 1 - ((counts / n) ** 2).sum() if n else 0.0

    def _best_split(self, X, y):
        n, d = X.shape
        k = len(self.classes_)
        feats = np.arange(d)
        if self.max_features and self.max_features < d:
            feats = self.rng.choice(d, self.max_features, replace=False)
        best = (-1.0, None, None)  # allow zero-gain splits (needed for XOR-like data)
        parent = self._gini(np.bincount(y, minlength=k))
        for f in feats:
            order = np.argsort(X[:, f], kind="stable")
            xs, ys = X[order, f], y[order]
            left = np.zeros(k)
            right = np.bincount(ys, minlength=k).astype(float)
            for i in range(n - 1):
                left[ys[i]] += 1
                right[ys[i]] -= 1
                if xs[i] == xs[i + 1] or i + 1 < self.min_leaf or n - i - 1 < self.min_leaf:
                    continue
                g = parent - ((i + 1) * self._gini(left) + (n - i - 1) * self._gini(right)) / n
                if g > best[0] + 1e-12:
                    best = (g, f, (xs[i] + xs[i + 1]) / 2)
        return best

    def _grow(self, X, y, depth):
        counts = np.bincount(y, minlength=len(self.classes_))
        node = {"leaf": True, "pred": int(counts.argmax()), "n": len(y)}
        if depth >= self.max_depth or counts.max() == len(y) or len(y) < 2 * self.min_leaf:
            return node
        gain, f, t = self._best_split(X, y)
        if f is None:
            return node
        m = X[:, f] <= t
        return {"leaf": False, "f": int(f), "t": float(t), "n": len(y),
                "l": self._grow(X[m], y[m], depth + 1), "r": self._grow(X[~m], y[~m], depth + 1)}

    def _one(self, x):
        n = self.tree
        while not n["leaf"]:
            n = n["l"] if x[n["f"]] <= n["t"] else n["r"]
        return n["pred"]

    def predict(self, X):
        return self.classes_[np.array([self._one(x) for x in np.asarray(X, float)])]


class RandomForest:
    """Bagged decision trees with random feature subsets and majority vote."""
    def __init__(self, n_trees=25, max_depth=8, seed=0):
        self.n_trees, self.max_depth, self.seed = n_trees, max_depth, seed

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        X, y = np.asarray(X, float), np.asarray(y)
        self.classes_ = np.unique(y)
        mf = max(1, int(np.sqrt(X.shape[1])))
        self.trees = []
        for i in range(self.n_trees):
            idx = rng.integers(0, len(X), len(X))
            self.trees.append(DecisionTree(self.max_depth, 2, mf, seed=int(rng.integers(1e9))).fit(X[idx], y[idx]))
        return self

    def predict(self, X):
        votes = np.stack([np.searchsorted(self.classes_, t.predict(X)) for t in self.trees])
        return self.classes_[np.apply_along_axis(lambda c: np.bincount(c, minlength=len(self.classes_)).argmax(), 0, votes)]


class KMeans:
    """Lloyd's algorithm with k-means++ seeding and several restarts."""
    def __init__(self, k=3, n_init=5, max_iter=100, seed=0):
        self.k, self.n_init, self.max_iter, self.seed = k, n_init, max_iter, seed

    def _seed(self, X, rng):
        c = [X[rng.integers(len(X))]]
        for _ in range(self.k - 1):
            d = np.min([((X - ci) ** 2).sum(1) for ci in c], axis=0)
            c.append(X[rng.choice(len(X), p=d / d.sum())] if d.sum() > 0 else X[rng.integers(len(X))])
        return np.array(c)

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        rng = np.random.default_rng(self.seed)
        best = None
        for _ in range(self.n_init):
            C = self._seed(X, rng)
            for _ in range(self.max_iter):
                lab = ((X[:, None, :] - C[None]) ** 2).sum(2).argmin(1)
                new = np.array([X[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(self.k)])
                if np.allclose(new, C):
                    break
                C = new
            inertia = ((X - C[lab]) ** 2).sum()
            if best is None or inertia < best[0]:
                best = (inertia, C, lab)
        self.inertia_, self.centers_, self.labels_ = best
        return self

    def predict(self, X):
        return ((np.asarray(X, float)[:, None, :] - self.centers_[None]) ** 2).sum(2).argmin(1)


class PCA:
    """Principal component analysis through the SVD of the centred data."""
    def __init__(self, n_components=2):
        self.n_components = n_components

    def fit(self, X):
        X = np.asarray(X, float)
        self.mean_ = X.mean(0)
        _, s, vt = np.linalg.svd(X - self.mean_, full_matrices=False)
        self.components_ = vt[: self.n_components]
        var = s ** 2 / (len(X) - 1)
        self.explained_variance_ = var[: self.n_components]
        self.explained_variance_ratio_ = var[: self.n_components] / var.sum()
        return self

    def transform(self, X):
        return (np.asarray(X, float) - self.mean_) @ self.components_.T


class GaussianNB:
    """Gaussian naive Bayes with variance smoothing, computed in log space."""
    def __init__(self, var_smoothing=1e-9):
        self.vs = var_smoothing

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y)
        self.classes_ = np.unique(y)
        self.theta = np.array([X[y == c].mean(0) for c in self.classes_])
        self.var = np.array([X[y == c].var(0) for c in self.classes_]) + self.vs * X.var(0).max()
        self.prior = np.array([(y == c).mean() for c in self.classes_])
        return self

    def predict(self, X):
        X = np.asarray(X, float)
        ll = -0.5 * (np.log(2 * np.pi * self.var)[None] + (X[:, None, :] - self.theta[None]) ** 2 / self.var[None]).sum(2)
        return self.classes_[(ll + np.log(self.prior)[None]).argmax(1)]
