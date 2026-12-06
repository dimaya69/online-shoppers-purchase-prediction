def make_catboost():
    from catboost import CatBoostClassifier
    return CatBoostClassifier(iterations=500, learning_rate=0.1, depth=5,
                              random_seed=42, verbose=False, allow_writing_files=False)


def make_logistic_regression(columns):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler, OneHotEncoder
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import make_pipeline
    cat = ["VisitorType", "Month"]
    num = [c for c in columns if c not in cat]
    pre = ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
    ])
    return make_pipeline(pre, LogisticRegression(max_iter=2000))