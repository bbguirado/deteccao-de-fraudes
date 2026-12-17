import numpy as np
import pandas as pd
from src.data import split
from src.evaluate import threshold, metrics


def test_time():
    a, b, c = split(pd.DataFrame({"Time": [0,1,2,3,4,5,5,6,6,7]}))
    assert a.Time.max() < b.Time.min() and b.Time.max() < c.Time.min()
    assert len(a)+len(b)+len(c) == 10


def test_threshold():
    assert threshold([0,1,1], [.2,.4,.7]) == .4


def test_amounts():
    df = pd.DataFrame({"Class":[0,1,1,0], "Amount":[3,5,8,4]})
    m = metrics(df, np.array([.8,.5,.1,.2]), .5)
    assert (m["detectado"], m["perdido"], m["FP"], m["F1"]) == (5,8,1,.5)
