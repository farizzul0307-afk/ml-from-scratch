"""mlscratch: classic ML algorithms written from scratch in NumPy and checked against scikit-learn."""
from .models import (LinearRegression, LogisticRegression, KNN, DecisionTree, RandomForest,
                     KMeans, PCA, GaussianNB, accuracy, r2)
__all__ = ["LinearRegression", "LogisticRegression", "KNN", "DecisionTree", "RandomForest",
           "KMeans", "PCA", "GaussianNB", "accuracy", "r2"]
__version__ = "0.1.0"
