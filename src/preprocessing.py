"""Funciones para preparar el target multilabel del experimento activo."""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from config import TARGET_COLUMNS
from data_loader import build_input_matrix


def encode_target_as_one_hot(
    dataframe: pd.DataFrame, target_name: str
) -> tuple[np.ndarray, list[int], dict[int, int]]:
    """
    Toma una sola columna objetivo y la convierte a formato one-hot.

    Ejemplo:
    Si la clase original es 2 y el experimento tiene tres clases,
    entonces el vector queda como [0, 1, 0].
    """

    if target_name not in TARGET_COLUMNS:
        raise ValueError(
            f"Target invalido: {target_name}. Debe ser uno de {TARGET_COLUMNS}."
        )

    if target_name not in dataframe.columns:
        raise ValueError(f"La columna objetivo {target_name} no existe en el dataset.")

    y_raw = dataframe[target_name].astype(int)
    classes = sorted(y_raw.unique().tolist())
    class_to_idx = {class_value: idx for idx, class_value in enumerate(classes)}

    y_idx = y_raw.map(class_to_idx).to_numpy()
    y_encoded = np.zeros((len(y_idx), len(classes)), dtype=np.float32)
    y_encoded[np.arange(len(y_idx)), y_idx] = 1.0

    return y_encoded, classes, class_to_idx


def prepare_experiment_data(
    dataframe: pd.DataFrame, target_name: str
) -> tuple[np.ndarray, np.ndarray, list[int], dict[int, int]]:
    """Prepara X e Y para un experimento puntual."""

    X = build_input_matrix(dataframe)
    Y, classes, class_to_idx = encode_target_as_one_hot(dataframe, target_name)
    return X, Y, classes, class_to_idx


def split_for_validation(
    Y: np.ndarray, n_splits: int, random_state: int = 42
) -> list[tuple[np.ndarray, np.ndarray]]:
    """API publica para crear folds estratificados del laboratorio."""

    return build_nested_splits(Y, n_splits=n_splits, random_state=random_state)


def build_stratification_labels(Y: np.ndarray) -> np.ndarray:
    """
    Construye etiquetas auxiliares para estratificar los folds.

    En esta version minima del laboratorio, cada experimento toma una sola
    columna objetivo y la codifica como one-hot. Eso permite estratificar
    usando la clase activa de cada fila.
    """

    Y = np.asarray(Y, dtype=np.int64)

    if Y.ndim != 2:
        raise ValueError("Y debe ser una matriz 2D para construir folds estratificados.")

    label_counts = Y.sum(axis=1)
    if np.any(label_counts <= 0):
        raise ValueError("Cada muestra debe activar al menos una etiqueta en Y.")

    if np.all(label_counts == 1):
        return np.argmax(Y, axis=1)

    return np.asarray(["|".join(map(str, row.tolist())) for row in Y], dtype=object)


def build_nested_splits(
    Y: np.ndarray, n_splits: int, random_state: int = 42
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Genera folds estratificados para la validacion del laboratorio.
    Fusiona clases con pocas muestras en la clase mas frecuente para
    garantizar que todos los folds tengan al menos una muestra de cada clase.
    """
    labels = build_stratification_labels(Y)
    int_labels = np.asarray(labels, dtype=np.int64)

    # Reasignar clases raras a la clase mas frecuente
    unique, counts = np.unique(int_labels, return_counts=True)
    most_frequent_class = unique[np.argmax(counts)]
    for cls, cnt in zip(unique, counts):
        if cnt < n_splits:
            int_labels[int_labels == cls] = most_frequent_class

    unique_labels, _ = np.unique(int_labels, return_counts=True)
    if len(unique_labels) < 2:
        raise ValueError(
            "Se requieren al menos dos clases distintas para realizar validacion."
        )

    splitter = StratifiedKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )
    dummy_inputs = np.zeros(len(int_labels), dtype=np.float32)
    return list(splitter.split(dummy_inputs, int_labels))


def merge_rare_classes(labels: np.ndarray, min_count: int = 5) -> np.ndarray:
    """
    Agrupa iterativamente las clases con menos de min_count muestras
    en la etiqueta 'rare', hasta que todas las clases restantes tengan
    al menos min_count muestras.
    """
    str_labels = np.asarray([str(l) for l in labels], dtype=object)
    max_iters = 20
    for _ in range(max_iters):
        unique, counts = np.unique(str_labels, return_counts=True)
        rare_mask = counts < min_count
        if not rare_mask.any():
            break
        rare_vals = set(unique[rare_mask])
        mask = np.isin(str_labels, list(rare_vals))
        str_labels[mask] = "rare"
        # Check if 'rare' itself now has enough samples
        rare_count = int((str_labels == "rare").sum())
        if rare_count >= min_count:
            break
    return str_labels
