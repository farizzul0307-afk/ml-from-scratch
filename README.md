# ML from scratch

Eight classic machine learning algorithms written in plain NumPy, each checked against scikit-learn, with a live browser page that shows how five of them draw decision boundaries.

**Live demo:** https://farizzul0307-afk.github.io/ml-from-scratch/

## Models

| Model | Notes |
|---|---|
| Linear regression | Least squares via `lstsq`; matches scikit-learn to 1e-6 |
| Logistic regression | Binary, L2 penalty, gradient descent |
| k-nearest neighbours | Vectorised distances |
| Decision tree | CART with Gini impurity, depth and leaf-size limits |
| Random forest | Bagging with random feature subsets |
| k-means | k-means++ seeding, several restarts |
| PCA | SVD of the centred data |
| Gaussian naive Bayes | Log-space, variance smoothing |

## How it is checked

`python -m pytest -q` runs 10 tests. Each model is compared with the scikit-learn equivalent on the same data: the same coefficients, the same predictions, or accuracy within a stated tolerance. The tests also include XOR (a tree must fit it perfectly) and cluster recovery for k-means.

One test caught a real bug: my tree refused to make a split with zero immediate gain, so it failed on XOR. scikit-learn allows such splits. I fixed the tree and kept the test.

## Results (held-out 30%)

| Dataset | Model | From scratch | scikit-learn |
|---|---|---|---|
| breast_cancer | Logistic regression | 0.959 | 0.959 |
| breast_cancer | k-NN (k=5) | 0.947 | 0.947 |
| breast_cancer | Decision tree (depth 5) | 0.918 | 0.912 |
| breast_cancer | Random forest (30 trees) | 0.924 | 0.930 |
| breast_cancer | Gaussian naive Bayes | 0.912 | 0.912 |

Full results, including a second synthetic dataset and timings, are in `docs/results.json` and on the live page. k-means reaches the same inertia as scikit-learn (918.91).

## Honest limits

- The from-scratch code is much slower than scikit-learn (the random forest takes about 1 to 2 seconds against under 0.1). It is written to be read, not to be fast.
- Binary classification only for logistic regression. No multi-class, no sample weights, no pruning.
- Random forest and decision tree accuracy differ from scikit-learn by small amounts because tie-breaking and random sampling differ.
- The browser page uses small JavaScript versions for the demo. The tested code is the Python in `mlscratch/models.py`.

## Run it

```bash
pip install numpy scikit-learn pytest
python -m pytest -q
python -m mlscratch.bench      # writes docs/results.json
```

## Licence

MIT
