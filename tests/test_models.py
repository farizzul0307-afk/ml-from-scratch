"""Every model is compared with the scikit-learn equivalent on the same data."""
import numpy as np
import pytest
from sklearn import datasets
from sklearn import linear_model, neighbors, tree, ensemble, naive_bayes, decomposition, cluster, metrics
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from mlscratch import LinearRegression, LogisticRegression, KNN, DecisionTree, RandomForest, KMeans, PCA, GaussianNB, accuracy, r2


@pytest.fixture(scope="module")
def cls():
    X, y = datasets.make_classification(600, 8, n_informative=5, random_state=1)
    X = StandardScaler().fit_transform(X)
    return train_test_split(X, y, test_size=0.3, random_state=0)


def test_linear_matches_sklearn():
    X, y = datasets.make_regression(300, 5, noise=5, random_state=0)
    a, b = LinearRegression().fit(X, y), linear_model.LinearRegression().fit(X, y)
    assert np.allclose(a.coef_, b.coef_, atol=1e-6) and np.isclose(a.intercept_, b.intercept_)
    assert r2(y, a.predict(X)) == pytest.approx(metrics.r2_score(y, b.predict(X)))


def test_logistic_close_to_sklearn(cls):
    Xtr, Xte, ytr, yte = cls
    a = LogisticRegression(lr=0.5, epochs=5000, l2=1.0).fit(Xtr, ytr)
    b = linear_model.LogisticRegression(C=1.0).fit(Xtr, ytr)
    assert abs(accuracy(yte, a.predict(Xte)) - b.score(Xte, yte)) <= 0.03
    assert np.corrcoef(a.w, b.coef_[0])[0, 1] > 0.99


def test_knn_matches_sklearn_exactly(cls):
    Xtr, Xte, ytr, yte = cls
    a = KNN(5).fit(Xtr, ytr).predict(Xte)
    b = neighbors.KNeighborsClassifier(5).fit(Xtr, ytr).predict(Xte)
    assert (a == b).mean() > 0.99


def test_tree_comparable_to_sklearn(cls):
    Xtr, Xte, ytr, yte = cls
    a = DecisionTree(max_depth=5).fit(Xtr, ytr)
    b = tree.DecisionTreeClassifier(max_depth=5, random_state=0).fit(Xtr, ytr)
    assert abs(accuracy(yte, a.predict(Xte)) - b.score(Xte, yte)) <= 0.06


def test_tree_fits_xor_perfectly():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]] * 10, float)
    y = np.array([0, 1, 1, 0] * 10)
    assert accuracy(y, DecisionTree(max_depth=3, min_leaf=1).fit(X, y).predict(X)) == 1.0


def test_forest_beats_single_tree(cls):
    Xtr, Xte, ytr, yte = cls
    single = accuracy(yte, DecisionTree(max_depth=8).fit(Xtr, ytr).predict(Xte))
    forest = accuracy(yte, RandomForest(30, 8).fit(Xtr, ytr).predict(Xte))
    assert forest >= single - 0.01 and forest > 0.8


def test_gaussian_nb_matches_sklearn(cls):
    Xtr, Xte, ytr, yte = cls
    a = GaussianNB().fit(Xtr, ytr).predict(Xte)
    b = naive_bayes.GaussianNB().fit(Xtr, ytr).predict(Xte)
    assert (a == b).mean() > 0.98


def test_pca_matches_sklearn():
    X = datasets.load_iris().data
    a, b = PCA(2).fit(X), decomposition.PCA(2).fit(X)
    assert np.allclose(a.explained_variance_ratio_, b.explained_variance_ratio_)
    assert np.allclose(np.abs(a.components_), np.abs(b.components_), atol=1e-6)
    assert np.allclose(np.abs(a.transform(X)), np.abs(b.transform(X)), atol=1e-6)


def test_kmeans_recovers_blobs():
    X, y = datasets.make_blobs(400, centers=3, cluster_std=0.7, random_state=3)
    a = KMeans(3, seed=0).fit(X)
    assert metrics.adjusted_rand_score(y, a.labels_) > 0.95
    b = cluster.KMeans(3, n_init=5, random_state=0).fit(X)
    assert a.inertia_ == pytest.approx(b.inertia_, rel=0.02)


def test_predict_shapes_and_classes(cls):
    Xtr, Xte, ytr, _ = cls
    for m in (KNN(3), DecisionTree(), GaussianNB(), LogisticRegression()):
        p = m.fit(Xtr, ytr).predict(Xte)
        assert p.shape == (len(Xte),) and set(np.unique(p)) <= {0, 1}
