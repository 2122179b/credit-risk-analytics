"""Entrena, selecciona umbral en validación y evalúa un modelo didáctico de PD.

Partición: 60 % entrenamiento, 15 % validación y 25 % prueba.
El umbral se selecciona maximizando F1 en validación. El test se reserva
exclusivamente para la evaluación final.
"""
from pathlib import Path
import json
import sqlite3

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    RocCurveDisplay, PrecisionRecallDisplay, brier_score_loss,
)

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "outputs" / "credit_risk.db"
OUT = ROOT / "outputs"
FIG = ROOT / "figures"
TARGET = "default_next_month"

FEATURES = [
    "credit_limit_ntd",
    "pay_status_sep", "pay_status_aug", "pay_status_jul",
    "pay_status_jun", "pay_status_may", "pay_status_apr",
    "bill_sep_ntd", "bill_aug_ntd", "bill_jul_ntd",
    "bill_jun_ntd", "bill_may_ntd", "bill_apr_ntd",
    "payment_sep_ntd", "payment_aug_ntd", "payment_jul_ntd",
    "payment_jun_ntd", "payment_may_ntd", "payment_apr_ntd",
]

RANDOM_STATE = 42
TEST_SIZE = 0.25
VALIDATION_SIZE_WITHIN_TRAIN = 0.20
THRESHOLD_GRID = np.round(np.arange(0.10, 0.601, 0.01), 2)
REFERENCE_THRESHOLDS = [0.30, 0.35, 0.40, 0.50]
LGD_ASSUMPTION = 0.45


def make_model():
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    preprocess = ColumnTransformer([
        ("numeric", numeric_pipe, FEATURES),
    ])
    return Pipeline([
        ("preprocess", preprocess),
        ("logit", LogisticRegression(
            max_iter=2000, class_weight=None, random_state=RANDOM_STATE
        )),
    ])


def threshold_metrics(y_true, probabilities, threshold):
    pred = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        y_true, pred, labels=[0, 1]
    ).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


def main():
    if not DB.exists():
        raise FileNotFoundError(
            "No existe la base SQLite. Ejecute primero "
            "src/01_download_data.py y src/02_build_database.py."
        )

    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(DB) as con:
        df = pd.read_sql_query("SELECT * FROM credit_clients", con)

    required = set(FEATURES + [TARGET])
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Faltan columnas necesarias para entrenar: {sorted(missing)}")
    if df.empty:
        raise ValueError("La tabla credit_clients está vacía.")

    X = df[FEATURES].apply(pd.to_numeric, errors="coerce")
    y_numeric = pd.to_numeric(df[TARGET], errors="coerce")
    if y_numeric.isna().any():
        raise ValueError("La variable objetivo contiene valores faltantes/no numéricos.")
    if not set(y_numeric.unique()).issubset({0, 1}):
        raise ValueError("La variable objetivo debe ser binaria 0/1.")
    y = y_numeric.astype(int)

    if y.nunique() != 2:
        raise ValueError("Se requieren ambas clases (0 y 1) para entrenar.")

    # Test se reserva primero: 25 % del total.
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    # 20 % del 75 % restante equivale al 15 % del total.
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval,
        test_size=VALIDATION_SIZE_WITHIN_TRAIN,
        random_state=RANDOM_STATE, stratify=y_trainval,
    )

    model = make_model()
    model.fit(X_train, y_train)
    val_prob = model.predict_proba(X_val)[:, 1]

    validation_table = pd.DataFrame([
        threshold_metrics(y_val, val_prob, t) for t in THRESHOLD_GRID
    ])

    best_f1 = validation_table["f1"].max()
    best_candidates = validation_table[
        np.isclose(validation_table["f1"], best_f1)
    ]
    selected_threshold = float(best_candidates["threshold"].max())

    # Evaluación final; no se usa test para seleccionar ni ajustar.
    test_prob = model.predict_proba(X_test)[:, 1]
    test_pred = (test_prob >= selected_threshold).astype(int)
    test_result = threshold_metrics(y_test, test_prob, selected_threshold)

    metrics = {
        "n_total": int(len(df)),
        "n_train": int(len(X_train)),
        "n_validation": int(len(X_val)),
        "n_test": int(len(X_test)),
        "default_rate_total": float(y.mean()),
        "threshold_selection_method": "Maximizar F1 en conjunto de validación",
        "selected_threshold": selected_threshold,
        "validation_f1_at_selected_threshold": float(best_f1),
        "test_accuracy": test_result["accuracy"],
        "test_precision": test_result["precision"],
        "test_recall": test_result["recall"],
        "test_f1": test_result["f1"],
        "test_specificity": test_result["specificity"],
        "test_true_negative": test_result["true_negative"],
        "test_false_positive": test_result["false_positive"],
        "test_false_negative": test_result["false_negative"],
        "test_true_positive": test_result["true_positive"],
        "test_roc_auc": float(roc_auc_score(y_test, test_prob)),
        "test_brier_score": float(brier_score_loss(y_test, test_prob)),
        "random_state": RANDOM_STATE,
        "note": (
            "Partición aleatoria estratificada, no temporal. El umbral se "
            "seleccionó en validación; test se reservó para evaluación final. "
            "No constituye calibración regulatoria ni validación para decisiones reales."
        ),
    }
    (OUT / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    pd.DataFrame([
        threshold_metrics(y_val, val_prob, t) for t in REFERENCE_THRESHOLDS
    ]).to_csv(OUT / "validation_threshold_comparison.csv", index=False)
    validation_table.to_csv(
        OUT / "validation_threshold_grid.csv", index=False
    )

    predictions = pd.DataFrame({
        "observed_default": y_test.to_numpy(),
        "estimated_pd": test_prob,
        "predicted_class_selected_threshold": test_pred,
        "selected_threshold": selected_threshold,
    })
    predictions.to_csv(OUT / "test_predictions.csv", index=False)

    sns.set_theme(style="whitegrid")

    # Matriz de confusión.
    fig, ax = plt.subplots(figsize=(6.5, 5))
    sns.heatmap(
        confusion_matrix(y_test, test_pred, labels=[0, 1]),
        annot=True, fmt="d", cmap="Blues",
        xticklabels=["No incumple", "Incumple"],
        yticklabels=["No incumple", "Incumple"], ax=ax,
    )
    ax.set_title(f"Matriz de confusión | Umbral = {selected_threshold:.2f}")
    ax.set_xlabel("Clase predicha")
    ax.set_ylabel("Clase observada")
    fig.tight_layout()
    fig.savefig(FIG / "matriz_confusion.png", dpi=180)
    plt.close(fig)

    # Curva ROC.
    fig, ax = plt.subplots(figsize=(6.5, 5))
    RocCurveDisplay.from_predictions(
        y_test, test_prob, ax=ax, name="Regresión logística"
    )
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Clasificador aleatorio")
    ax.set_title("Curva ROC | Conjunto de prueba")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "curva_roc.png", dpi=180)
    plt.close(fig)

    # Curva Precision-Recall.
    fig, ax = plt.subplots(figsize=(6.5, 5))
    PrecisionRecallDisplay.from_predictions(
        y_test, test_prob, ax=ax, name="Regresión logística"
    )
    ax.set_title("Curva Precision-Recall | Conjunto de prueba")
    fig.tight_layout()
    fig.savefig(FIG / "curva_precision_recall.png", dpi=180)
    plt.close(fig)

    # Distribución de PD.
    fig, ax = plt.subplots(figsize=(7, 5))
    plot_df = pd.DataFrame({
        "PD estimada": test_prob,
        "Resultado observado": y_test.map(
            {0: "No incumple", 1: "Incumple"}
        ).to_numpy(),
    })
    sns.histplot(
        data=plot_df, x="PD estimada", hue="Resultado observado",
        bins=30, stat="density", common_norm=False,
        element="step", fill=False, ax=ax,
    )
    ax.set_title("Distribución de PD estimada según resultado observado")
    fig.tight_layout()
    fig.savefig(FIG / "distribucion_pd.png", dpi=180)
    plt.close(fig)

    # Comparación de umbrales en validación.
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(validation_table["threshold"], validation_table["precision"], label="Precisión")
    ax.plot(validation_table["threshold"], validation_table["recall"], label="Recall")
    ax.plot(validation_table["threshold"], validation_table["f1"], label="F1-score", linewidth=2)
    ax.axvline(
        selected_threshold, linestyle="--", color="gray",
        label=f"Umbral seleccionado = {selected_threshold:.2f}",
    )
    ax.set_xlabel("Umbral de clasificación")
    ax.set_ylabel("Métrica")
    ax.set_ylim(0, 1)
    ax.set_title("Selección del umbral en validación")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "comparacion_umbrales_validacion.png", dpi=180)
    plt.close(fig)

    # Pérdida esperada didáctica: EAD aproximada por límite de crédito.
    ead = X_test["credit_limit_ntd"].clip(lower=0).to_numpy()
    expected_loss = test_prob * LGD_ASSUMPTION * ead
    el_summary = {
        "lgd_assumption": LGD_ASSUMPTION,
        "ead_proxy": "credit_limit_ntd",
        "mean_estimated_expected_loss_ntd": float(np.mean(expected_loss)),
        "sum_estimated_expected_loss_ntd": float(np.sum(expected_loss)),
        "warning": (
            "Escenario didáctico: PD no calibrada y EAD aproximada por límite "
            "de crédito; no usar como provisión ni decisión real."
        ),
    }
    (OUT / "expected_loss_scenario.json").write_text(
        json.dumps(el_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("Métricas finales en test:")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print("\nReporte de clasificación en test:\n")
    print(classification_report(y_test, test_pred, zero_division=0))
    print(f"\nResultados en: {OUT}")
    print(f"Gráficas en: {FIG}")


if __name__ == "__main__":
    main()
