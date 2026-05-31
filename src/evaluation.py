"""Metricas para evaluar salidas multilabel."""

import numpy as np


def apply_threshold(probabilities: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Convierte probabilidades a etiquetas binarias usando un umbral fijo."""
    return (probabilities >= threshold).astype(np.float32)


def hamming_loss(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Hamming Loss: fraccion de etiquetas mal clasificadas.
    Valor ideal = 0. Penaliza cada componente incorrecta por separado.
    """
    y_true = np.asarray(y_true, dtype=np.float32)
    y_pred = np.asarray(y_pred, dtype=np.float32)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true e y_pred deben tener la misma forma.")
    return float(np.not_equal(y_true, y_pred).mean())


def exact_match_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Exact Match Accuracy (subset accuracy).
    Una prediccion es correcta SOLO si el vector completo coincide exactamente.
    Es la metrica mas estricta para clasificacion multilabel.
    """
    y_true = np.asarray(y_true, dtype=np.float32)
    y_pred = np.asarray(y_pred, dtype=np.float32)
    exact_matches = np.all(y_true == y_pred, axis=1)
    return float(exact_matches.mean())


def f1_multilabel(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    average: str = "macro",
) -> float:
    """
    F1-score para clasificacion multilabel.

    average:
      - 'macro'  : promedia F1 por clase sin ponderar por frecuencia.
      - 'micro'  : calcula F1 global sobre todos los elementos.
      - 'weighted': promedia F1 por clase ponderando por soporte real.
    """
    y_true = np.asarray(y_true, dtype=np.float32)
    y_pred = np.asarray(y_pred, dtype=np.float32)

    if average == "micro":
        tp = np.sum(y_true * y_pred)
        fp = np.sum((1 - y_true) * y_pred)
        fn = np.sum(y_true * (1 - y_pred))
        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)
        return float(f1)

    f1_per_class = []
    support_per_class = []
    for col in range(y_true.shape[1]):
        tp = np.sum(y_true[:, col] * y_pred[:, col])
        fp = np.sum((1 - y_true[:, col]) * y_pred[:, col])
        fn = np.sum(y_true[:, col] * (1 - y_pred[:, col]))
        p = tp / (tp + fp + 1e-8)
        r = tp / (tp + fn + 1e-8)
        f1_per_class.append(2 * p * r / (p + r + 1e-8))
        support_per_class.append(int(y_true[:, col].sum()))

    if average == "macro":
        return float(np.mean(f1_per_class))
    if average == "weighted":
        total = sum(support_per_class)
        if total == 0:
            return 0.0
        return float(
            sum(f * s for f, s in zip(f1_per_class, support_per_class)) / total
        )
    raise ValueError(f"average debe ser 'macro', 'micro' o 'weighted'. Recibido: {average}")


def precision_multilabel(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Precision macro-promediada por clase."""
    y_true = np.asarray(y_true, dtype=np.float32)
    y_pred = np.asarray(y_pred, dtype=np.float32)
    precisions = []
    for col in range(y_true.shape[1]):
        tp = np.sum(y_true[:, col] * y_pred[:, col])
        fp = np.sum((1 - y_true[:, col]) * y_pred[:, col])
        precisions.append(tp / (tp + fp + 1e-8))
    return float(np.mean(precisions))


def recall_multilabel(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Recall macro-promediado por clase."""
    y_true = np.asarray(y_true, dtype=np.float32)
    y_pred = np.asarray(y_pred, dtype=np.float32)
    recalls = []
    for col in range(y_true.shape[1]):
        tp = np.sum(y_true[:, col] * y_pred[:, col])
        fn = np.sum(y_true[:, col] * (1 - y_pred[:, col]))
        recalls.append(tp / (tp + fn + 1e-8))
    return float(np.mean(recalls))


def compute_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict:
    """
    Calcula todas las metricas del laboratorio en un solo llamado.
    Retorna un diccionario con los resultados.
    """
    return {
        "hamming_loss":       hamming_loss(y_true, y_pred),
        "exact_match":        exact_match_accuracy(y_true, y_pred),
        "f1_macro":           f1_multilabel(y_true, y_pred, average="macro"),
        "f1_micro":           f1_multilabel(y_true, y_pred, average="micro"),
        "f1_weighted":        f1_multilabel(y_true, y_pred, average="weighted"),
        "precision_macro":    precision_multilabel(y_true, y_pred),
        "recall_macro":       recall_multilabel(y_true, y_pred),
    }
