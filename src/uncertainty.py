"""Monte Carlo Dropout para estimacion de incertidumbre."""

import numpy as np
import torch
import torch.nn as nn


def enable_dropout_during_inference(model: nn.Module) -> None:
    """
    Activa las capas Dropout durante inferencia.

    Por defecto, model.eval() desactiva el dropout.
    Esta funcion pone el modelo en eval() para todo EXCEPTO
    las capas Dropout, que se mantienen activas (train mode).
    Esto permite muestrear multiples predicciones estocasticas.
    """
    model.eval()
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.train()


def mc_dropout_predict(
    model: nn.Module,
    inputs: torch.Tensor,
    n_samples: int = 30,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Genera n_samples predicciones con Dropout activo (Monte Carlo Dropout).

    Retorna:
      - mean_probs : (N, C) tensor con la probabilidad media por clase.
      - uncertainty: (N, C) tensor con la desviacion estandar (proxy de incertidumbre).

    Cuanto mayor es la desviacion estandar, menos seguro esta el modelo
    de su prediccion para esa muestra.
    """
    enable_dropout_during_inference(model)

    all_probs = []
    with torch.no_grad():
        for _ in range(n_samples):
            logits = model(inputs)
            probs = torch.sigmoid(logits)      # shape: (N, C)
            all_probs.append(probs.unsqueeze(0))  # shape: (1, N, C)

    stacked = torch.cat(all_probs, dim=0)     # shape: (n_samples, N, C)
    mean_probs = stacked.mean(dim=0)          # shape: (N, C)
    uncertainty = stacked.std(dim=0)          # shape: (N, C)

    return mean_probs, uncertainty


def mc_dropout_summary(
    model: nn.Module,
    inputs: torch.Tensor,
    threshold: float = 0.5,
    n_samples: int = 30,
) -> dict:
    """
    Resumen completo de incertidumbre para un batch de entradas.

    Retorna:
      - mean_probs   : probabilidades promedio (N, C)
      - uncertainty  : desviacion estandar (N, C)
      - predictions  : etiquetas binarizadas (N, C)
      - mean_uncertainty_per_sample: incertidumbre promedio por muestra (N,)
    """
    mean_probs, uncertainty = mc_dropout_predict(model, inputs, n_samples=n_samples)

    predictions = (mean_probs >= threshold).float()
    mean_uncertainty_per_sample = uncertainty.mean(dim=1)

    return {
        "mean_probs": mean_probs,
        "uncertainty": uncertainty,
        "predictions": predictions,
        "mean_uncertainty_per_sample": mean_uncertainty_per_sample,
    }
