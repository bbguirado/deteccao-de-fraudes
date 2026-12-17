import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap
from sklearn.metrics import ConfusionMatrixDisplay
from .data import ROOT, FEATURES


def save(name):
    plt.savefig(ROOT/f"reports/figures/{name}.png", dpi=150, bbox_inches="tight")
    plt.close()


def render(df, test, result, models):
    fig, ax = plt.subplots(figsize=(8, 3))
    for fraud, label in enumerate(["Legítimas", "Fraudes"]):
        values = df.Amount[df.Class == fraud]
        ax.hist(np.log1p(values), bins=35, density=True, alpha=.65, label=label)
    ax.set(xlabel="log(1 + valor da transação)", ylabel="Densidade", title="Distribuição por classe")
    ax.legend()
    save("valores")
    tn, fp, fn, tp = (result[k] for k in ("TN", "FP", "FN", "TP"))
    ConfusionMatrixDisplay(np.array([[tn, fp], [fn, tp]]),
                           display_labels=["Normal", "Fraude"]).plot(cmap="Blues", values_format="d")
    plt.xlabel("Previsão")
    plt.ylabel("Classe real")
    plt.title(result["modelo"] + " no teste temporal")
    save("matriz")
    pipe = models["XGBoost"]
    x = pipe[:2].transform(test[FEATURES].sample(min(1000, len(test)), random_state=42))
    values = shap.TreeExplainer(pipe[-1])(x)
    values.feature_names = ["log(1 + Amount)", *FEATURES[:-1]]
    shap.plots.bar(values, max_display=11, show=False)
    plt.title("XGBoost · importância global")
    plt.xlabel("Média do valor absoluto de SHAP (log-odds)")
    save("shap")
