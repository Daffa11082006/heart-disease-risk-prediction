from pathlib import Path
import yaml
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def main() -> None:
    with open("config/config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    df = pd.read_csv(cfg["data"]["raw_path"])
    target = cfg["data"]["target_col"]
    num_cols = cfg["data"]["numeric_cols"]
    cat_cols = cfg["data"]["categorical_cols"]

    X = df[num_cols + cat_cols]
    y = df[target]

    # Split BEFORE preprocessing to avoid data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=cfg["split"]["test_size"],
        random_state=cfg["split"]["random_state"],
        stratify=y,
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=cfg["models"]["logistic_regression"]["max_iter"],
            C=cfg["models"]["logistic_regression"]["C"],
            random_state=cfg["split"]["random_state"],
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=cfg["models"]["random_forest"]["n_estimators"],
            max_depth=cfg["models"]["random_forest"]["max_depth"],
            random_state=cfg["split"]["random_state"],
        ),
    }

    metrics_path = Path(cfg["output"]["metrics_csv"])
    roc_path = Path(cfg["output"]["roc_plot"])
    cm_path = Path(cfg["output"]["cm_plot"])
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    roc_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    fig_roc, ax_roc = plt.subplots(figsize=(7, 5))
    fig_cm, axes_cm = plt.subplots(1, len(models), figsize=(10, 4))

    for ax_cm, (name, estimator) in zip(axes_cm, models.items()):
        pipe = Pipeline(
            steps=[
                ("preprocess", preprocessor),
                ("model", estimator),
            ]
        )
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        rows.append(
            {
                "Model": name,
                "Accuracy": round(accuracy_score(y_test, y_pred), 4),
                "Precision": round(precision_score(y_test, y_pred), 4),
                "Recall": round(recall_score(y_test, y_pred), 4),
                "F1": round(f1_score(y_test, y_pred), 4),
                "ROC_AUC": round(roc_auc_score(y_test, y_prob), 4),
            }
        )

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc_val = roc_auc_score(y_test, y_prob)
        ax_roc.plot(fpr, tpr, label=f"{name} (AUC = {auc_val:.3f})")

        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Normal (0)", "Disease (1)"],
            yticklabels=["Normal (0)", "Disease (1)"],
            ax=ax_cm,
        )
        ax_cm.set_title(name)
        ax_cm.set_xlabel("Predicted")
        ax_cm.set_ylabel("Actual")

    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(metrics_path, index=False)

    ax_roc.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title("ROC Curve Comparison")
    ax_roc.legend(loc="lower right")
    fig_roc.tight_layout()
    fig_roc.savefig(roc_path, dpi=150)

    fig_cm.tight_layout()
    fig_cm.savefig(cm_path, dpi=150)

    print(metrics_df.to_string(index=False))
    print(f"\nSaved metrics -> {metrics_path}")
    print(f"Saved ROC plot -> {roc_path}")
    print(f"Saved confusion matrices -> {cm_path}")


if __name__ == "__main__":
    main()
