from torch.utils.data import Dataset
import pandas as pd
from pandas import DataFrame
import numpy as np

class TabularDataset(Dataset):

    def __init__(
            self,
            data: DataFrame,
            cont_cols: list,
            cat_cols: list,
            label_col: str = None,
            weighting_col: str = None,  # allow for assigning weights to balance classes (single column)
            verbose: bool = False):
        self.n = data.shape[0]

        self.cat_cols = cat_cols
        self.cont_cols = cont_cols
        self.label_col = label_col
        self.verbose = verbose

        self.data = data
        self.cont_X = self.data[self.cont_cols].astype(np.float32).values
        self.cat_X = self.data[self.cat_cols].astype(np.int64).values

        if self.label_col:
            self.label = self.data[label_col].astype(np.int64)

        if weighting_col is not None:
            self.weights = self._calculate_weights(weighting_id=weighting_col)

    def _calculate_weights(self, weighting_id):
        user_counts = self.data[weighting_id].value_counts()
        weights = 1 / user_counts
        weights = weights / (weights.sum() * len(user_counts))
        return self.data[weighting_id].map(weights).values

    def __len__(self):
        return self.n

    def __getitem__(self, idx) -> list:
        # Return continuous features, categorical features, and weights
        cont_data = self.cont_X[idx]
        cat_data = self.cat_X[idx]
        if self.label_col:
            label = self.label[idx]
        else:
            weight = self.weights[idx]

        return [cont_data, cat_data, label] if self.label_col else \
            [cont_data, cat_data, weight]

    def get_feature_metadata(self):
        return {
            "continuous_features": self.cont_cols,
            "cont_shape": self.cont_X.shape,
            "cat_features": self.cat_cols,
            "cat_shape": self.cat_X.shape
        }