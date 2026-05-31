"""Laboratorio 02 Deep Learning — version completa."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import (
    DEFAULT_BATCH_SIZE, DEFAULT_DROPOUT, DEFAULT_EPOCHS,
    DEFAULT_HIDDEN_DIM, DEFAULT_INNER_FOLDS, DEFAULT_LEARNING_RATE,
    DEFAULT_OUTER_FOLDS, DEFAULT_RANDOM_SEED, DEFAULT_TARGET,
    DEFAULT_THRESHOLD, DEFAULT_WEIGHT_DECAY, TARGET_COLUMNS,
)
from data_loader import CognitiveMultiLabelDataset, load_dataframe
from evaluation import apply_threshold, compute_all_metrics, hamming_loss
from models import ShallowMultiLabelNet
from preprocessing import prepare_experiment_data, split_for_validation
from uncertainty import mc_dropout_summary

# ---------------------------------------------------------------------------
# Grilla de hiperparametros para la busqueda interna
# ---------------------------------------------------------------------------
HYPERPARAM_GRID = [
    {"hidden_dim": 32,  "dropout": 0.2, "learning_rate": 1e-3, "weight_decay": 0.0},
    {"hidden_dim": 64,  "dropout": 0.3, "learning_rate": 1e-3, "weight_decay": 1e-4},
    {"hidden_dim": 128, "dropout": 0.4, "learning_rate": 5e-4, "weight_decay": 1e-4},
    {"hidden_dim": 32,  "dropout": 0.1, "learning_rate": 5e-4, "weight_decay": 0.0},
    {"hidden_dim": 64,  "dropout": 0.2, "learning_rate": 2e-3, "weight_decay": 0.0},
]


# ---------------------------------------------------------------------------
# Utilidades base
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("Se solicito CUDA, pero no hay GPU disponible.")
    return device


def build_loader(X, Y, batch_size, shuffle, seed):
    ds = CognitiveMultiLabelDataset(X, Y)
    gen = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=gen)


# ---------------------------------------------------------------------------
# Entrenamiento / evaluacion de una epoca
# ---------------------------------------------------------------------------

def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total = 0.0
    for X_b, Y_b in loader:
        X_b, Y_b = X_b.to(device), Y_b.to(device)
        optimizer.zero_grad()
        loss = criterion(model(X_b), Y_b)
        loss.backward()
        optimizer.step()
        total += loss.item() * X_b.size(0)
    return total / len(loader.dataset)


def evaluate(model, loader, threshold, device):
    """Evalua el modelo y retorna todas las metricas."""
    model.eval()
    probs_list, targets_list = [], []
    with torch.no_grad():
        for X_b, Y_b in loader:
            logits = model(X_b.to(device))
            probs_list.append(torch.sigmoid(logits).cpu().numpy())
            targets_list.append(Y_b.numpy())
    probs_np   = np.vstack(probs_list)
    targets_np = np.vstack(targets_list)
    preds_np   = apply_threshold(probs_np, threshold)
    return compute_all_metrics(targets_np, preds_np), probs_np, targets_np


# ---------------------------------------------------------------------------
# Ciclo de entrenamiento completo para una configuracion
# ---------------------------------------------------------------------------

def run_training_cycle(
    X_train, Y_train, X_eval, Y_eval,
    hidden_dim, dropout, learning_rate, weight_decay,
    batch_size, epochs, threshold, seed, device,
):
    set_seed(seed)
    train_loader = build_loader(X_train, Y_train, batch_size, True,  seed)
    eval_loader  = build_loader(X_eval,  Y_eval,  batch_size, False, seed)

    model = ShallowMultiLabelNet(
        input_dim=X_train.shape[1],
        hidden_dim=hidden_dim,
        dropout=dropout,
        output_dim=Y_train.shape[1],
    ).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    losses = []
    for _ in range(epochs):
        losses.append(train_epoch(model, train_loader, optimizer, criterion, device))

    metrics, probs, targets = evaluate(model, eval_loader, threshold, device)

    return {
        "model":        model,
        "train_losses": losses,
        "metrics":      metrics,
        "final_loss":   losses[-1],
        "probs":        probs,
        "targets":      targets,
    }


# ---------------------------------------------------------------------------
# Busqueda de hiperparametros en la validacion interna
# ---------------------------------------------------------------------------

def hyperparameter_search(
    X_outer_train, Y_outer_train, inner_splits,
    batch_size, epochs, threshold, seed, device,
):
    """
    Para cada configuracion de la grilla, promedia el Hamming Loss
    sobre todos los folds internos y retorna la mejor configuracion.
    """
    best_config = None
    best_score  = float("inf")
    grid_results = []

    for cfg_idx, cfg in enumerate(HYPERPARAM_GRID):
        fold_scores = []
        for fold_idx, (tr_idx, val_idx) in enumerate(inner_splits):
            result = run_training_cycle(
                X_train=X_outer_train[tr_idx],
                Y_train=Y_outer_train[tr_idx],
                X_eval =X_outer_train[val_idx],
                Y_eval =Y_outer_train[val_idx],
                hidden_dim=cfg["hidden_dim"],
                dropout=cfg["dropout"],
                learning_rate=cfg["learning_rate"],
                weight_decay=cfg["weight_decay"],
                batch_size=batch_size,
                epochs=epochs,
                threshold=threshold,
                seed=seed + cfg_idx * 1000 + fold_idx,
                device=device,
            )
            fold_scores.append(result["metrics"]["hamming_loss"])

        mean_score = float(np.mean(fold_scores))
        std_score  = float(np.std(fold_scores))
        grid_results.append({**cfg, "mean_hamming": mean_score, "std_hamming": std_score})

        if mean_score < best_score:
            best_score  = mean_score
            best_config = cfg

    return best_config, grid_results


# ---------------------------------------------------------------------------
# Experimento completo (un target)
# ---------------------------------------------------------------------------

def train_one_experiment(
    data_path,
    target_name=DEFAULT_TARGET,
    batch_size=DEFAULT_BATCH_SIZE,
    epochs=DEFAULT_EPOCHS,
    threshold=DEFAULT_THRESHOLD,
    outer_folds=DEFAULT_OUTER_FOLDS,
    inner_folds=DEFAULT_INNER_FOLDS,
    seed=DEFAULT_RANDOM_SEED,
    device_name="cpu",
    run_uncertainty=True,
    n_mc_samples=30,
):
    df = load_dataframe(data_path)
    X, Y, classes, class_to_idx = prepare_experiment_data(df, target_name)
    device = resolve_device(device_name)

    outer_splits = split_for_validation(Y, n_splits=outer_folds, random_state=seed)
    outer_results = []

    for outer_idx, (outer_tr, outer_te) in enumerate(outer_splits, start=1):
        X_otr, Y_otr = X[outer_tr], Y[outer_tr]
        X_ote, Y_ote = X[outer_te], Y[outer_te]

        inner_splits = split_for_validation(
            Y_otr, n_splits=inner_folds,
            random_state=seed + outer_idx,
        )

        # --- Busqueda de hiperparametros ---
        best_cfg, grid_log = hyperparameter_search(
            X_otr, Y_otr, inner_splits,
            batch_size=batch_size, epochs=epochs,
            threshold=threshold, seed=seed + outer_idx * 100,
            device=device,
        )

        # --- Reentrenamiento con mejor config en fold externo completo ---
        final = run_training_cycle(
            X_train=X_otr, Y_train=Y_otr,
            X_eval =X_ote, Y_eval =Y_ote,
            hidden_dim=best_cfg["hidden_dim"],
            dropout=best_cfg["dropout"],
            learning_rate=best_cfg["learning_rate"],
            weight_decay=best_cfg["weight_decay"],
            batch_size=batch_size, epochs=epochs,
            threshold=threshold,
            seed=seed + outer_idx * 10000,
            device=device,
        )

        # --- Monte Carlo Dropout ---
        mc_results = None
        if run_uncertainty:
            test_tensor = torch.tensor(X_ote, dtype=torch.float32).to(device)
            mc_results = mc_dropout_summary(
                final["model"], test_tensor,
                threshold=threshold, n_samples=n_mc_samples,
            )
            mc_results = {
                "mean_uncertainty": float(mc_results["mean_uncertainty_per_sample"].mean().item()),
                "std_uncertainty":  float(mc_results["mean_uncertainty_per_sample"].std().item()),
            }

        outer_results.append({
            "outer_fold":  outer_idx,
            "best_config": best_cfg,
            "grid_log":    grid_log,
            "metrics":     final["metrics"],
            "final_loss":  final["final_loss"],
            "mc_dropout":  mc_results,
        })

    # --- Resumen final ---
    all_metrics = [r["metrics"] for r in outer_results]
    summary = {}
    for key in all_metrics[0]:
        vals = [m[key] for m in all_metrics]
        summary[f"{key}_mean"] = float(np.mean(vals))
        summary[f"{key}_std"]  = float(np.std(vals))

    return {
        "target_name":  target_name,
        "classes":      classes,
        "X_shape":      X.shape,
        "Y_shape":      Y.shape,
        "device":       str(device),
        "outer_folds":  outer_results,
        "summary":      summary,
    }


# ---------------------------------------------------------------------------
# Comparacion de los 6 experimentos
# ---------------------------------------------------------------------------

def run_all_experiments(data_path, **kwargs):
    """Corre los 6 experimentos y devuelve tabla comparativa."""
    comparison = []
    for target in TARGET_COLUMNS:
        print(f"\n{'='*60}")
        print(f"  Experimento: {target}")
        print(f"{'='*60}")
        result = train_one_experiment(data_path, target_name=target, **kwargs)
        row = {"target": target}
        row.update(result["summary"])
        comparison.append(row)
        _print_experiment_summary(result)
    return comparison


# ---------------------------------------------------------------------------
# Impresion de resultados
# ---------------------------------------------------------------------------

def _print_experiment_summary(result):
    s = result["summary"]
    print(f"\n  Target : {result['target_name']}")
    print(f"  Clases : {result['classes']}")
    print(f"  Hamming Loss     : {s['hamming_loss_mean']:.4f} +/- {s['hamming_loss_std']:.4f}")
    print(f"  Exact Match Acc  : {s['exact_match_mean']:.4f} +/- {s['exact_match_std']:.4f}")
    print(f"  F1 Macro         : {s['f1_macro_mean']:.4f} +/- {s['f1_macro_std']:.4f}")
    print(f"  F1 Micro         : {s['f1_micro_mean']:.4f} +/- {s['f1_micro_std']:.4f}")
    print(f"  Precision Macro  : {s['precision_macro_mean']:.4f} +/- {s['precision_macro_std']:.4f}")
    print(f"  Recall Macro     : {s['recall_macro_mean']:.4f} +/- {s['recall_macro_std']:.4f}")
    print()
    for fold in result["outer_folds"]:
        cfg = fold["best_config"]
        mc  = fold["mc_dropout"] or {}
        print(
            f"  Fold {fold['outer_fold']}: "
            f"HL={fold['metrics']['hamming_loss']:.4f}  "
            f"F1={fold['metrics']['f1_macro']:.4f}  "
            f"EM={fold['metrics']['exact_match']:.4f}  "
            f"| best_hidden={cfg['hidden_dim']} lr={cfg['learning_rate']} "
            f"drop={cfg['dropout']}  "
            f"| MC_uncert={mc.get('mean_uncertainty', float('nan')):.4f}"
        )


def _print_comparison_table(comparison):
    print("\n" + "="*80)
    print("TABLA COMPARATIVA — 6 EXPERIMENTOS")
    print("="*80)
    header = f"{'Target':<10} {'HL_mean':>9} {'HL_std':>8} {'F1_macro':>9} {'ExactMatch':>11} {'Precision':>10} {'Recall':>8}"
    print(header)
    print("-"*80)
    for row in comparison:
        print(
            f"{row['target']:<10} "
            f"{row['hamming_loss_mean']:>9.4f} "
            f"{row['hamming_loss_std']:>8.4f} "
            f"{row['f1_macro_mean']:>9.4f} "
            f"{row['exact_match_mean']:>11.4f} "
            f"{row['precision_macro_mean']:>10.4f} "
            f"{row['recall_macro_mean']:>8.4f}"
        )
    print("="*80)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser():
    p = argparse.ArgumentParser(
        description="Lab02 Deep Learning — version completa con hiperparametros, metricas e incertidumbre."
    )
    p.add_argument("--data-path",    required=True)
    p.add_argument("--target-name",  default=DEFAULT_TARGET,
                   help=f"Experimento a correr. 'all' para los 6. Default: {DEFAULT_TARGET}")
    p.add_argument("--batch-size",   type=int,   default=DEFAULT_BATCH_SIZE)
    p.add_argument("--epochs",       type=int,   default=DEFAULT_EPOCHS)
    p.add_argument("--threshold",    type=float, default=DEFAULT_THRESHOLD)
    p.add_argument("--outer-folds",  type=int,   default=DEFAULT_OUTER_FOLDS)
    p.add_argument("--inner-folds",  type=int,   default=DEFAULT_INNER_FOLDS)
    p.add_argument("--seed",         type=int,   default=DEFAULT_RANDOM_SEED)
    p.add_argument("--device",       choices=["auto","cpu","cuda"], default="cpu")
    p.add_argument("--mc-samples",   type=int,   default=30,
                   help="Numero de muestras para Monte Carlo Dropout.")
    p.add_argument("--no-uncertainty", action="store_true",
                   help="Desactiva Monte Carlo Dropout (mas rapido).")
    return p


def main():
    args = build_parser().parse_args()

    shared_kwargs = dict(
        batch_size=args.batch_size,
        epochs=args.epochs,
        threshold=args.threshold,
        outer_folds=args.outer_folds,
        inner_folds=args.inner_folds,
        seed=args.seed,
        device_name=args.device,
        run_uncertainty=not args.no_uncertainty,
        n_mc_samples=args.mc_samples,
    )

    if args.target_name == "all":
        comparison = run_all_experiments(args.data_path, **shared_kwargs)
        _print_comparison_table(comparison)
    else:
        result = train_one_experiment(
            data_path=args.data_path,
            target_name=args.target_name,
            **shared_kwargs,
        )
        _print_experiment_summary(result)


if __name__ == "__main__":
    main()
