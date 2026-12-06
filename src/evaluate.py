import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)




def cv_scores(make_model, X, y, fit_kwargs=None):
    """Кросс-валидация на обучающей части. make_model создаёт новую модель на каждый фолд."""
    fit_kwargs = fit_kwargs or {}
    rows = []
    for train_idx, valid_idx in CV.split(X, y):
        model = make_model()
        model.fit(X.iloc[train_idx], y.iloc[train_idx], **fit_kwargs)
        proba = model.predict_proba(X.iloc[valid_idx])[:, 1]
        y_valid = y.iloc[valid_idx]
        rows.append((
            roc_auc_score(y_valid, proba),
            average_precision_score(y_valid, proba),
            log_loss(y_valid, proba),
        ))
    r = np.array(rows)
    return {
        "roc_auc": r[:, 0].mean(),
        "roc_auc_std": r[:, 0].std(),
        "pr_auc": r[:, 1].mean(),
        "log_loss": r[:, 2].mean(),
    }
    
def brier_score(make_model, X, y, fit_kwargs=None):
    from sklearn.metrics import brier_score_loss
    fit_kwargs = fit_kwargs or {}
    rows = []
    for train_idx, valid_idx in CV.split(X, y):
        model = make_model()
        model.fit(X.iloc[train_idx], y.iloc[train_idx], **fit_kwargs)
        proba = model.predict_proba(X.iloc[valid_idx])[:, 1]
        y_valid = y.iloc[valid_idx]
        rows.append((
                brier_score_loss(y_valid, proba),
        ))
    r = np.array(rows)
    return {
            "brier_score": r[:, 0].mean(),
            "brier_score_std": r[:, 0].std(),
    }
def oof_proba(make_model, X, y, fit_kwargs=None):
    fit_kwargs = fit_kwargs or {}
    proba = np.zeros(len(y))
    for train_idx, valid_idx in CV.split(X, y):
        model = make_model()
        model.fit(X.iloc[train_idx], y.iloc[train_idx], **fit_kwargs)
        proba[valid_idx] = model.predict_proba(X.iloc[valid_idx])[:, 1]
    return proba