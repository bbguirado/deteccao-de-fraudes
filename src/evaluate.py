import numpy as np
from sklearn.metrics import precision_recall_curve, average_precision_score, confusion_matrix


def threshold(y, scores):
    if not np.any(y):
        raise ValueError("Validação sem fraudes")
    p, r, cuts = precision_recall_curve(y, scores)
    f = 2*p*r / np.maximum(p+r, 1e-15)
    return float(cuts[np.argmax(f[:-1])])


def metrics(df, scores, cut):
    pred = scores >= cut
    tn, fp, fn, tp = confusion_matrix(df.Class, pred, labels=[0, 1]).ravel()
    fraud = df.Class.eq(1)
    return dict(corte=cut, F1=2*tp/max(1, 2*tp+fp+fn), recall=tp/max(1, tp+fn),
                precisao=tp/max(1, tp+fp), AP=average_precision_score(df.Class, scores),
                TP=tp, FP=fp, FN=fn, TN=tn,
                detectado=df.Amount[fraud & pred].sum(), perdido=df.Amount[fraud & ~pred].sum())
