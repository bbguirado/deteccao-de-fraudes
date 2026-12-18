import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from .data import ROOT, FEATURES, load, split
from .preprocessing import pipeline
from .evaluate import threshold, metrics


def main():
    for folder in ("data/raw", "data/processed", "models", "reports/figures"):
        (ROOT/folder).mkdir(parents=True, exist_ok=True)
    df = load()
    train, val, test = split(df)
    print([(len(d), int(d.Class.sum())) for d in (train, val, test)])
    df[["Time", "Class"]].assign(periodo=["treino"]*len(train) + ["validacao"]*len(val)
                                + ["teste"]*len(test)).to_csv(ROOT/"data/processed/divisao.csv", index=False)
    models = {
        "Logistic Regression": pipeline(LogisticRegression(max_iter=500)),
        "Logistic Regression + SMOTE": pipeline(LogisticRegression(max_iter=500), SMOTE(random_state=42)),
        "XGBoost": pipeline(XGBClassifier(n_estimators=100, max_depth=4, n_jobs=4, random_state=42)),
        "Random Forest": pipeline(RandomForestClassifier(n_estimators=80, max_depth=16,
                             class_weight="balanced", random_state=42, n_jobs=4))
    }
    rows = []
    for name, model in models.items():
        print(name)
        model.fit(train[FEATURES], train.Class)
        scores = model.predict_proba(val[FEATURES])[:, 1]
        cut = threshold(val.Class, scores)
        rows.append(dict(modelo=name, **metrics(val, scores, cut)))
        joblib.dump((model, cut), ROOT/f"models/{name}.joblib")
    results = pd.DataFrame(rows).sort_values("F1", ascending=False)
    best = results.iloc[0]
    print(results.to_string())
    scores = models[best.modelo].predict_proba(test[FEATURES])[:, 1]
    final = dict(modelo=best.modelo, **metrics(test, scores, best.corte))
    print(final)
    results.to_csv(ROOT/"reports/validacao.csv", index=False)
    pd.DataFrame([final]).to_csv(ROOT/"reports/teste.csv", index=False)
    from .plots import render
    render(df, test, final, models)


if __name__ == "__main__":
    main()
