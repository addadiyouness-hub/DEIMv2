"""
train_deimv2_azure.py — MLflow logging wrapper pour DEIMv2 sur Azure ML
Appelé APRÈS le training DEIMv2 pour :
  1. Lire log.txt généré par DEIMv2
  2. Logger toutes les métriques dans MLflow (Jobs/Metrics AzureML)
  3. Générer training_curves.png (2x4)

Format log.txt DEIMv2 : identique à D-FINE
  - Une ligne JSON par epoch
  - test_coco_eval_bbox : [mAP50_95, mAP50, mAP75, mAP_s, mAP_m, mAP_l,
                           mAR1, mAR10, mAR100, mAR_s, mAR_m, mAR_l]

Usage :
  python train_deimv2_azure.py --output_dir <chemin_output>
"""

import argparse
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow


# ─────────────────────────────────────────────────────────────
# ARGS
# ─────────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(
        description="DEIMv2 MLflow logging wrapper"
    )
    parser.add_argument(
        "--output_dir", type=str, required=True,
        help="Dossier output DEIMv2 contenant log.txt"
    )
    return parser.parse_args()


# ─────────────────────────────────────────────────────────────
# LECTURE LOG.TXT
# ─────────────────────────────────────────────────────────────
def read_log(log_path: Path) -> list:
    """
    Lit log.txt de DEIMv2 — une ligne JSON par epoch.
    Retourne une liste de dicts triée par epoch.
    """
    rows = []
    with open(log_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    rows.sort(key=lambda x: x.get("epoch", 0))
    print(f"  {len(rows)} epochs lues depuis log.txt")
    return rows


# ─────────────────────────────────────────────────────────────
# EXTRACTION MÉTRIQUES
# ─────────────────────────────────────────────────────────────
def extract_metrics(row: dict) -> dict:
    """
    Extrait les métriques utiles depuis une ligne de log.txt.
    test_coco_eval_bbox : [mAP50_95, mAP50, mAP75, mAP_s, mAP_m, mAP_l,
                           mAR1, mAR10, mAR100, mAR_s, mAR_m, mAR_l]
    """
    metrics = {}

    if "train_loss" in row:
        metrics["train_loss"] = float(row["train_loss"])

    if "train_lr" in row:
        metrics["train_lr"] = float(row["train_lr"])

    coco = row.get("test_coco_eval_bbox", [])
    if len(coco) >= 9:
        metrics["mAP50_95"] = float(coco[0])
        metrics["mAP50"]    = float(coco[1])
        metrics["mAP75"]    = float(coco[2])
        metrics["mAR1"]     = float(coco[6])
        metrics["mAR10"]    = float(coco[7])
        metrics["mAR100"]   = float(coco[8])

    return metrics


# ─────────────────────────────────────────────────────────────
# LOGGING MLFLOW
# ─────────────────────────────────────────────────────────────
def log_to_mlflow(rows: list, use_mlflow: bool):
    for row in rows:
        step = int(row.get("epoch", 0)) + 1
        metrics = extract_metrics(row)
        if use_mlflow:
            try:
                for key, val in metrics.items():
                    mlflow.log_metric(key, val, step=step)
            except Exception as e:
                print(f"  MLflow log_metric erreur epoch {step}: {e}")

    print(f"  {len(rows)} epochs loggees dans MLflow")


# ─────────────────────────────────────────────────────────────
# TRAINING CURVES — 2×4
# ─────────────────────────────────────────────────────────────
def plot_training_curves(rows: list, output_dir: Path) -> Path:
    """
    Graphe 2x4 depuis log.txt DEIMv2.
    Layout :
      [train_loss] [mAP50] [mAP50:95] [mAP75]
      [Recall(mAR100)] [mAR1] [mAR10] [train_lr]
    """
    if not rows:
        print("  Aucune donnee — graphe ignore")
        return None

    epochs = [r.get("epoch", i) for i, r in enumerate(rows)]

    def get_series(key):
        vals = []
        for r in rows:
            metrics = extract_metrics(r)
            vals.append(metrics.get(key, None))
        return vals

    fig, axes = plt.subplots(2, 4, figsize=(24, 10))
    fig.suptitle("DEIMv2-L — Michelin Tire Defect", fontsize=13)

    plots = [
        # Row 1
        ("Train Loss",      get_series("train_loss"), axes[0][0], "brown",  False),
        ("mAP50",           get_series("mAP50"),      axes[0][1], "blue",   True),
        ("mAP50:95",        get_series("mAP50_95"),   axes[0][2], "green",  True),
        ("mAP75",           get_series("mAP75"),      axes[0][3], "teal",   True),
        # Row 2
        ("Recall (mAR100)", get_series("mAR100"),     axes[1][0], "red",    True),
        ("mAR1",            get_series("mAR1"),        axes[1][1], "orange", True),
        ("mAR10",           get_series("mAR10"),       axes[1][2], "purple", True),
        ("Train LR",        get_series("train_lr"),    axes[1][3], "gray",   False),
    ]

    for title, values, ax, color, higher_is_better in plots:
        clean_e = [e for e, v in zip(epochs, values) if v is not None]
        clean_v = [v for v in values if v is not None]

        if clean_v:
            ax.plot(clean_e, clean_v, color=color, linewidth=2)
            ax.set_title(title, fontsize=11)
            ax.set_xlabel("Epoch")
            ax.set_ylabel(title)
            ax.grid(True, alpha=0.3)
            best = max(clean_v) if higher_is_better else min(clean_v)
            ax.axhline(best, color=color, linestyle="--",
                       alpha=0.5, label=f"Best: {best:.4f}")
            ax.legend(fontsize=9)
        else:
            ax.set_title(title, fontsize=11)
            ax.text(0.5, 0.5, "N/A",
                    ha="center", va="center",
                    transform=ax.transAxes,
                    fontsize=9, color="gray", style="italic")
            ax.set_facecolor("#f8f8f8")

    plt.tight_layout()
    path = output_dir / "training_curves.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print("  training_curves.png sauvegarde (2x4)")
    return path


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    output_dir = Path(args.output_dir)

    print(f"\n{'='*55}")
    print(f"  DEIMv2 MLflow Logging Wrapper")
    print(f"  Output dir : {output_dir}")
    print(f"{'='*55}\n")

    log_path = output_dir / "log.txt"
    if not log_path.exists():
        print(f"  log.txt introuvable dans {output_dir}")
        print("  Verifiez que le training DEIMv2 s'est bien termine")
        return

    rows = read_log(log_path)
    if not rows:
        print("  log.txt vide ou illisible")
        return

    # Resume metriques finales
    last = rows[-1]
    last_metrics = extract_metrics(last)
    print(f"\n  === Metriques derniere epoch (epoch {last.get('epoch', '?')}) ===")
    for k, v in last_metrics.items():
        print(f"    {k:20s} : {v:.4f}")

    # Meilleure epoch selon mAP50
    best_row = max(rows, key=lambda r: extract_metrics(r).get("mAP50", 0))
    best_metrics = extract_metrics(best_row)
    print(f"\n  === Meilleure epoch selon mAP50 (epoch {best_row.get('epoch', '?')}) ===")
    for k, v in best_metrics.items():
        print(f"    {k:20s} : {v:.4f}")

    # MLflow
    use_mlflow = False
    try:
        mlflow.start_run()
        use_mlflow = True
        print("\n  OK MLflow run actif")
    except Exception as e:
        print(f"\n  MLflow non disponible : {e}")

    if use_mlflow:
        try:
            mlflow.log_params({
                "model":       "DEIMv2-L",
                "n_epochs":    len(rows),
                "output_dir":  str(output_dir),
            })
        except Exception as e:
            print(f"  MLflow log_params erreur : {e}")

    # Logger metriques par epoch
    print("\n=== Logging metriques MLflow ===")
    log_to_mlflow(rows, use_mlflow)

    # Logger metriques best scalaires
    if use_mlflow:
        try:
            for k, v in best_metrics.items():
                mlflow.log_metric(f"best_{k}", v)
        except Exception as e:
            print(f"  MLflow best metrics erreur : {e}")

    # Graphe training curves
    print("\n=== Generation training_curves.png ===")
    curve_path = plot_training_curves(rows, output_dir)

    # Logger artifacts MLflow
    if use_mlflow:
        try:
            if curve_path and curve_path.exists():
                mlflow.log_artifact(str(curve_path), artifact_path="plots")

            for ckpt in sorted(output_dir.glob("*.pth")):
                mlflow.log_artifact(str(ckpt), artifact_path="checkpoints")
                print(f"  Checkpoint : {ckpt.name}")

            mlflow.end_run()
        except Exception as e:
            print(f"  MLflow artifacts erreur : {e}")

    print("\nOK DEIMv2 MLflow logging termine")
    print(f"   Resultats → {output_dir}")


if __name__ == "__main__":
    main()