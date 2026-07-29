"""
eval_deimv2_confusion.py — Matrice de confusion + Visualisations (NIVEAU ANNOTATION avec NMS)
Calcul P / R / F1 au niveau des boîtes englobantes par matching IoU Greedy (1-to-1).

Ajout clé :
  - Non-Maximum Suppression (NMS) dynamique via torchvision.ops.nms
  - Élimine les boîtes secondaires superposées sur un même défaut (boost de Précision)

Outputs générés :
  - confusion_matrix_val.png / confusion_matrix_test.png
  - confusion_results.json
  - viz_val_thresh50.png / viz_val_thresh30.png
  - viz_test_thresh50.png / viz_test_thresh30.png
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
import torchvision.transforms as T
from torchvision.ops import nms
from PIL import Image

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../")))
from engine.core import YAMLConfig


# ─────────────────────────────────────────────────────────────
# FONCTION NON-MAXIMUM SUPPRESSION (NMS)
# ─────────────────────────────────────────────────────────────
def apply_nms(boxes_np: np.ndarray, scores_np: np.ndarray, nms_thresh: float):
    """
    Applique le NMS PyTorch sur un jeu de boîtes (format xyxy) et scores.
    Supprime les boîtes superposées avec un IoU >= nms_thresh.
    """
    if len(boxes_np) == 0:
        return boxes_np, scores_np

    boxes_tensor = torch.from_numpy(boxes_np).float()
    scores_tensor = torch.from_numpy(scores_np).float()

    keep_indices = nms(boxes_tensor, scores_tensor, nms_thresh)
    keep_indices = keep_indices.cpu().numpy()

    return boxes_np[keep_indices], scores_np[keep_indices]


# ─────────────────────────────────────────────────────────────
# CHARGER LE MODELE DEIMv2
# ─────────────────────────────────────────────────────────────
def load_model(config_path: str, checkpoint_path: str, device: str):
    cfg = YAMLConfig(config_path, resume=checkpoint_path)

    if "HGNetv2" in cfg.yaml_cfg:
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if "ema" in checkpoint:
        state = checkpoint["ema"]["module"]
    else:
        state = checkpoint["model"]

    cfg.model.load_state_dict(state)

    img_size     = cfg.yaml_cfg.get("eval_spatial_size", [800, 800])
    vit_backbone = cfg.yaml_cfg.get("DINOv3STAs", False)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = cfg.model.deploy()
            self.postprocessor = cfg.postprocessor.deploy()

        def forward(self, images, orig_target_sizes):
            outputs = self.model(images)
            outputs = self.postprocessor(outputs, orig_target_sizes)
            return outputs

    model = Model().to(device)
    model.eval()
    print(f"  Modèle chargé depuis : {Path(checkpoint_path).name}")
    print(f"  Image size : {img_size} | ViT backbone : {vit_backbone}")
    return model, img_size, vit_backbone


# ─────────────────────────────────────────────────────────────
# CALCUL IoU
# ─────────────────────────────────────────────────────────────
def compute_iou(box_gt, box_pred):
    """
    box_gt   : [x, y, w, h] format COCO
    box_pred : [x1, y1, x2, y2] format xyxy
    """
    gx1, gy1 = box_gt[0], box_gt[1]
    gx2, gy2 = box_gt[0] + box_gt[2], box_gt[1] + box_gt[3]
    px1, py1, px2, py2 = box_pred

    inter_x1 = max(gx1, px1)
    inter_y1 = max(gy1, py1)
    inter_x2 = min(gx2, px2)
    inter_y2 = min(gy2, py2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    gt_area   = (gx2 - gx1) * (gy2 - gy1)
    pred_area = (px2 - px1) * (py2 - py1)
    union_area = gt_area + pred_area - inter_area

    if union_area <= 0:
        return 0.0
    return inter_area / union_area


# ─────────────────────────────────────────────────────────────
# INFÉRENCE SUR UNE IMAGE
# ─────────────────────────────────────────────────────────────
def run_inference(model, img_size, vit_backbone, img_path, device):
    """Retourne (boxes_np, scores_np, im_pil) pour une image."""
    transforms = T.Compose([
        T.Resize(img_size),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        if vit_backbone else T.Lambda(lambda x: x)
    ])

    im_pil = Image.open(img_path).convert("RGB")
    w, h = im_pil.size
    orig_size = torch.tensor([[w, h]]).to(device)
    im_data = transforms(im_pil).unsqueeze(0).to(device)

    with torch.no_grad():
        labels, boxes, scores = model(im_data, orig_size)

    boxes_np  = boxes[0].cpu().numpy()
    scores_np = scores[0].cpu().numpy()
    return boxes_np, scores_np, im_pil


# ─────────────────────────────────────────────────────────────
# VISUALISATIONS GT vs PRÉDICTIONS (AVEC NMS)
# ─────────────────────────────────────────────────────────────
def visualize_predictions(model, img_size, vit_backbone,
                          coco: dict, img_dir: str,
                          device: str, conf_thresh: float, nms_thresh: float,
                          split_name: str, output_dir: Path,
                          n_samples: int = 10):
    print(f"\n  Visualisations {split_name} — seuil={conf_thresh} (NMS={nms_thresh}) | {n_samples} images")

    gt_by_image = {}
    for ann in coco["annotations"]:
        gt_by_image.setdefault(ann["image_id"], []).append(ann["bbox"])

    images = coco["images"].copy()
    random.seed(42)
    random.shuffle(images)

    images_with_gt  = [i for i in images if i["id"] in gt_by_image]
    images_without  = [i for i in images if i["id"] not in gt_by_image]
    selected = (images_with_gt + images_without)[:n_samples]

    n_cols = 2
    n_rows = len(selected)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 5 * n_rows))
    if n_rows == 1:
        axes = [axes]

    fig.suptitle(
        f"DEIMv2-L — GT vs Prédictions [{split_name}] — seuil={conf_thresh} (NMS={nms_thresh})",
        fontsize=13, fontweight="bold"
    )

    for row_idx, img_info in enumerate(selected):
        img_path = Path(img_dir) / Path(img_info["file_name"]).name
        if not img_path.exists():
            img_path = Path(img_dir) / img_info["file_name"]
        if not img_path.exists():
            print(f"  [WARN] Image introuvable : {img_info['file_name']}")
            continue

        try:
            boxes_np, scores_np, im_pil = run_inference(
                model, img_size, vit_backbone, img_path, device
            )
            # Application NMS pour la visu
            boxes_np, scores_np = apply_nms(boxes_np, scores_np, nms_thresh)
        except Exception as e:
            print(f"  [WARN] Inférence échouée {img_path.name}: {e}")
            continue

        img_rgb  = np.array(im_pil)
        gt_boxes = gt_by_image.get(img_info["id"], [])

        # Colonne gauche : Ground Truth
        ax_gt = axes[row_idx][0]
        ax_gt.imshow(img_rgb)
        ax_gt.set_title(
            f"GT — {Path(img_info['file_name']).name}\n{len(gt_boxes)} défaut(s)",
            fontsize=8
        )
        ax_gt.axis("off")
        for bbox in gt_boxes:
            x, y, w, h = bbox
            ax_gt.add_patch(mpatches.Rectangle(
                (x, y), w, h,
                linewidth=2, edgecolor="lime", facecolor="none"
            ))

        # Colonne droite : Prédictions
        ax_pred = axes[row_idx][1]
        ax_pred.imshow(img_rgb)

        valid_mask  = scores_np >= conf_thresh
        valid_boxes = boxes_np[valid_mask]
        valid_scores = scores_np[valid_mask]

        ax_pred.set_title(
            f"Prédictions — seuil={conf_thresh}\n{len(valid_boxes)} détection(s)",
            fontsize=8
        )
        ax_pred.axis("off")

        for bbox, score in zip(valid_boxes, valid_scores):
            x1, y1, x2, y2 = bbox
            ax_pred.add_patch(mpatches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1,
                linewidth=2, edgecolor="deepskyblue", facecolor="none"
            ))
            ax_pred.text(
                x1, max(y1 - 4, 0), f"{score:.2f}",
                color="deepskyblue", fontsize=7,
                bbox=dict(boxstyle="round,pad=0.1", fc="white", alpha=0.6)
            )

    plt.tight_layout()
    thresh_tag = f"thresh{int(conf_thresh * 100):02d}"
    out_path = output_dir / f"viz_{split_name}_{thresh_tag}.png"
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  Sauvegardé : {out_path.name}")
    return out_path


# ─────────────────────────────────────────────────────────────
# ÉVALUATION NIVEAU ANNOTATION (AVEC INTEGRATION NMS)
# ─────────────────────────────────────────────────────────────
def evaluate_split(model, img_size, vit_backbone,
                   ann_path: str, img_dir: str,
                   device: str, conf_thresh: float, iou_thresh: float, nms_thresh: float,
                   split_name: str):
    """
    Évalue DEIMv2 au niveau ANNOTATION avec filtrage NMS.
    """
    print(f"\n  === Évaluation NIVEAU ANNOTATION sur {split_name} ===")
    print(f"  Annotations : {ann_path}")
    print(f"  Images      : {img_dir}")
    print(f"  Seuil conf  : {conf_thresh} | Seuil IoU : {iou_thresh} | Seuil NMS : {nms_thresh}")

    with open(ann_path) as f:
        coco = json.load(f)

    gt_by_image = {}
    total_gt_boxes = 0
    for ann in coco["annotations"]:
        gt_by_image.setdefault(ann["image_id"], []).append(ann["bbox"])
        total_gt_boxes += 1

    transforms = T.Compose([
        T.Resize(img_size),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        if vit_backbone else T.Lambda(lambda x: x)
    ])

    total_TP = 0
    total_FP = 0
    total_FN = 0
    errors = 0

    for img_info in coco["images"]:
        img_path = Path(img_dir) / Path(img_info["file_name"]).name
        if not img_path.exists():
            img_path = Path(img_dir) / img_info["file_name"]
        if not img_path.exists():
            errors += 1
            continue

        try:
            im_pil = Image.open(img_path).convert("RGB")
            w, h = im_pil.size
            orig_size = torch.tensor([[w, h]]).to(device)
            im_data = transforms(im_pil).unsqueeze(0).to(device)

            with torch.no_grad():
                labels, boxes, scores = model(im_data, orig_size)

            scores_np = scores[0].cpu().numpy()
            boxes_np  = boxes[0].cpu().numpy()

            # ─────────────────────────────────────────────────────────
            # 1. APPLICATION DU NMS (Filtrage des doublons superposés)
            # ─────────────────────────────────────────────────────────
            boxes_np, scores_np = apply_nms(boxes_np, scores_np, nms_thresh)

            # 2. Filtrage par score de confiance
            valid_mask = scores_np >= conf_thresh
            valid_boxes = boxes_np[valid_mask]
            valid_scores = scores_np[valid_mask]

            # 3. Tri par score décroissant (Greedy IoU Matching)
            sort_indices = np.argsort(-valid_scores)
            valid_boxes = valid_boxes[sort_indices]

            gt_boxes = gt_by_image.get(img_info["id"], [])
            gt_matched = [False] * len(gt_boxes)

            img_tp = 0
            img_fp = 0

            # 4. Matching 1-to-1 avec le Ground Truth
            for pred_box in valid_boxes:
                best_iou = 0.0
                best_gt_idx = -1

                for gt_idx, gt_box in enumerate(gt_boxes):
                    if gt_matched[gt_idx]:
                        continue

                    iou = compute_iou(gt_box, pred_box)
                    if iou > best_iou:
                        best_iou = iou
                        best_gt_idx = gt_idx

                if best_iou >= iou_thresh and best_gt_idx >= 0:
                    img_tp += 1
                    gt_matched[best_gt_idx] = True
                else:
                    img_fp += 1  # Fausse alarme

            img_fn = gt_matched.count(False)

            total_TP += img_tp
            total_FP += img_fp
            total_FN += img_fn

        except Exception as e:
            errors += 1
            if errors <= 5:
                print(f"  [WARN] {img_path.name}: {e}")

    precision = total_TP / (total_TP + total_FP) if (total_TP + total_FP) > 0 else 0
    recall    = total_TP / (total_TP + total_FN) if (total_TP + total_FN) > 0 else 0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    print(f"\n  Résultats ANNOTATION {split_name} (avec NMS={nms_thresh}) :")
    print(f"    GT Total = {total_gt_boxes}")
    print(f"    TP={total_TP}  FP={total_FP}  FN={total_FN}  TN=0  (Erreurs images={errors})")
    print(f"    Precision : {precision:.4f}")
    print(f"    Recall    : {recall:.4f}")
    print(f"    F1        : {f1:.4f}")

    return {
        "TP": total_TP, "FP": total_FP, "FN": total_FN, "TN": 0,
        "precision": precision, "recall": recall,
        "f1": f1, "accuracy": None,
        "total_gt_boxes": total_gt_boxes, "errors": errors
    }


# ─────────────────────────────────────────────────────────────
# MATRICE DE CONFUSION (ANNOTATION)
# ─────────────────────────────────────────────────────────────
def plot_confusion_matrix(results: dict, split_name: str,
                          output_dir: Path, conf_thresh: float) -> Path:
    TP = results["TP"]
    FP = results["FP"]
    FN = results["FN"]

    cm = np.array([[0, FP],
                    [FN, TP]])

    fig, ax = plt.subplots(figsize=(6, 5))
    annot_matrix = np.array([["N/A", f"{FP}"],
                             [f"{FN}", f"{TP}"]])

    sns.heatmap(
        cm, annot=annot_matrix, fmt="", cmap="Blues",
        xticklabels=["Pred: Background", "Pred: Defect Box"],
        yticklabels=["GT: Background",   "GT: Defect Box"],
        ax=ax, cbar=False
    )
    ax.set_xlabel("Prédiction", fontsize=12)
    ax.set_ylabel("Ground Truth", fontsize=12)
    ax.set_title(
        f"DEIMv2-L — Confusion Matrix (ANNOTATION + NMS) [{split_name}]\n"
        f"thresh={conf_thresh} | "
        f"P={results['precision']:.3f} | "
        f"R={results['recall']:.3f} | "
        f"F1={results['f1']:.3f}",
        fontsize=10
    )
    plt.tight_layout()

    out_path = output_dir / f"confusion_matrix_{split_name}.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  confusion_matrix_{split_name}.png sauvegardée")
    return out_path


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="DEIMv2 — Matrice de confusion ANNOTATION (NMS inclus)"
    )
    parser.add_argument("-c", "--config",     type=str, required=True)
    parser.add_argument("-r", "--resume",     type=str, required=True)
    parser.add_argument("--ann-val",          type=str, required=True)
    parser.add_argument("--ann-test",         type=str, required=True)
    parser.add_argument("--img-val",          type=str, required=True)
    parser.add_argument("--img-test",         type=str, required=True)
    parser.add_argument("--output-dir",       type=str, required=True)
    parser.add_argument("--conf-thresh",      type=float, default=0.4)
    parser.add_argument("--iou-thresh",       type=float, default=0.5)
    parser.add_argument("--nms-thresh",       type=float, default=0.45, help="Seuil IoU pour le NMS")
    parser.add_argument("--n-samples",        type=int,   default=10)
    parser.add_argument("--device",           type=str, default="cuda")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*55}")
    print(f"  DEIMv2 Confusion Matrix ANNOTATION + NMS")
    print(f"  Checkpoint  : {Path(args.resume).name}")
    print(f"  Conf thresh : {args.conf_thresh}")
    print(f"  IoU thresh  : {args.iou_thresh}")
    print(f"  NMS thresh  : {args.nms_thresh}")
    print(f"  N samples   : {args.n_samples}")
    print(f"{'='*55}")

    model, img_size, vit_backbone = load_model(
        args.config, args.resume, args.device
    )

    with open(args.ann_val) as f:
        coco_val = json.load(f)
    with open(args.ann_test) as f:
        coco_test = json.load(f)

    # MATRICES DE CONFUSION ANNOTATION (AVEC NMS)
    print(f"\n{'─'*55}")
    print("  MATRICES DE CONFUSION (LEVEL ANNOTATION + NMS)")
    print(f"{'─'*55}")

    val_results = evaluate_split(
        model, img_size, vit_backbone,
        args.ann_val, args.img_val,
        args.device, args.conf_thresh, args.iou_thresh, args.nms_thresh, "val"
    )
    plot_confusion_matrix(val_results, "val", output_dir, args.conf_thresh)

    test_results = evaluate_split(
        model, img_size, vit_backbone,
        args.ann_test, args.img_test,
        args.device, args.conf_thresh, args.iou_thresh, args.nms_thresh, "test"
    )
    plot_confusion_matrix(test_results, "test", output_dir, args.conf_thresh)

    # VISUALISATIONS GT vs PRÉDICTIONS
    print(f"\n{'─'*55}")
    print("  VISUALISATIONS GT vs PRÉDICTIONS")
    print(f"{'─'*55}")

    for split_name, coco_data, img_dir in [
        ("val",  coco_val,  args.img_val),
        ("test", coco_test, args.img_test),
    ]:
        for thresh in [args.conf_thresh, 0.3]:
            visualize_predictions(
                model, img_size, vit_backbone,
                coco_data, img_dir,
                args.device, thresh, args.nms_thresh,
                split_name, output_dir,
                n_samples=args.n_samples
            )

    # SAUVEGARDE JSON
    results = {
        "evaluation_level": "annotation_with_nms",
        "conf_thresh": args.conf_thresh,
        "iou_thresh":  args.iou_thresh,
        "nms_thresh":  args.nms_thresh,
        "n_samples":   args.n_samples,
        "val":  val_results,
        "test": test_results,
    }
    out_json = output_dir / "confusion_results.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Résultats JSON Annotation : {out_json}")

    print(f"\n{'='*55}")
    print("  OUTPUTS GÉNÉRÉS")
    print(f"{'='*55}")
    print("  confusion_matrix_val.png")
    print("  confusion_matrix_test.png")
    print("  confusion_results.json")
    print("\nOK Evaluation terminée")


if __name__ == "__main__":
    main()