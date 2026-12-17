import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from imblearn.pipeline import make_pipeline


def pipeline(model, sampler=None):
    transform = ColumnTransformer([
        ("valor", FunctionTransformer(np.log1p), ["Amount"])
    ], remainder="passthrough")
    return make_pipeline(transform, StandardScaler(), sampler, model)
