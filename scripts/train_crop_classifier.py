"""Train TinyInsectCropNet on OpenCV candidate crops extracted from labeled sheets."""

from __future__ import annotations

import csv
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from image_preprocessing import crop_yellow_sheet
from insect_crop_classifier import (
    DEFAULT_MODEL_PATH,
    TinyInsectCropNet,
    extract_candidate_crop_and_features,
)
from opencv_candidate_detection import _CLASSICAL_CONFIG, detect_candidates

DATASET_ROOT = Path(r"C:\SmartInsectDetector\dataset")


def _load_yolo_boxes(lbl_path: Path, width: int, height: int) -> list[tuple[float, float, float, float]]:
    boxes = []
    if not lbl_path.is_file():
        return boxes
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) >= 5:
            cx, cy, bw, bh = map(float, parts[1:5])
            boxes.append(
                (
                    (cx - bw / 2.0) * width,
                    (cy - bh / 2.0) * height,
                    (cx + bw / 2.0) * width,
                    (cy + bh / 2.0) * height,
                )
            )
    return boxes


def _collect_split_samples(split: str, max_images: int | None = None) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[tuple[np.ndarray, np.ndarray]]]:
    img_dir = DATASET_ROOT / "images" / split
    lbl_dir = DATASET_ROOT / "labels" / split
    pos_samples: list[tuple[np.ndarray, np.ndarray]] = []
    neg_samples: list[tuple[np.ndarray, np.ndarray]] = []

    img_paths = sorted(img_dir.glob("*.jpg"))
    if max_images is not None:
        img_paths = img_paths[:max_images]

    for idx, p in enumerate(img_paths, 1):
        img = cv2.imread(str(p))
        if img is None:
            continue
        h, w = img.shape[:2]
        gt_boxes = _load_yolo_boxes(lbl_dir / f"{p.stem}.txt", w, h)
        sheet = crop_yellow_sheet(img)
        res = cv2.matchTemplate(img[::8, ::8], sheet[::8, ::8], cv2.TM_CCOEFF_NORMED)
        _, _, _, max_loc = cv2.minMaxLoc(res)
        ox, oy = max_loc[0] * 8, max_loc[1] * 8

        gray = cv2.cvtColor(sheet, cv2.COLOR_BGR2GRAY)
        bg = cv2.medianBlur(gray, _CLASSICAL_CONFIG["median_blur_kernel"])
        diff = cv2.subtract(bg, gray)
        dets, mask = detect_candidates(sheet, _CLASSICAL_CONFIG)

        for d in dets:
            if d["area_px"] < _CLASSICAL_CONFIG["small_area_px"]:
                continue
            dx0, dy0, dx1, dy1 = d["x0"] + ox, d["y0"] + oy, d["x1"] + ox, d["y1"] + oy
            is_pos = any(
                not (dx1 + 10 < gx1 or dx0 - 10 > gx2 or dy1 + 10 < gy1 or dy0 - 10 > gy2)
                for (gx1, gy1, gx2, gy2) in gt_boxes
            )
            crop, geo = extract_candidate_crop_and_features(sheet, diff, mask, d)
            if is_pos:
                pos_samples.append((crop, geo))
            else:
                neg_samples.append((crop, geo))

        if idx % 40 == 0:
            print(f"[{split}] processed {idx}/{len(img_paths)} images -> pos={len(pos_samples)}, neg={len(neg_samples)}", flush=True)

    return pos_samples, neg_samples


class CropDataset(Dataset):
    def __init__(self, samples: list[tuple[np.ndarray, np.ndarray, float]], augment: bool = False) -> None:
        self.samples = samples
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img, geo, label = self.samples[idx]
        patch = img.copy()
        geo_aug = geo.copy()
        if self.augment:
            if random.random() < 0.5:
                patch = cv2.flip(patch, 1)
            if random.random() < 0.5:
                patch = cv2.flip(patch, 0)
            k = random.randint(0, 3)
            if k:
                patch = np.rot90(patch, k).copy()

            # Cabinet lighting, glare/haze, and soft-focus invariance
            alpha = random.uniform(0.55, 1.18)
            beta = random.uniform(-20.0, 20.0)
            patch_f = patch.astype(np.float32) * alpha + beta
            contrast_scale = alpha

            if random.random() < 0.30:
                glare = random.uniform(0.10, 0.35)
                veil = np.array(
                    [
                        random.uniform(135.0, 185.0),
                        random.uniform(160.0, 195.0),
                        random.uniform(160.0, 195.0),
                    ],
                    dtype=np.float32,
                )
                patch_f = patch_f * (1.0 - glare) + veil * glare
                contrast_scale *= (1.0 - glare)

            patch = np.clip(patch_f, 0, 255).astype(np.uint8)
            if random.random() < 0.25:
                patch = cv2.GaussianBlur(patch, (3, 3), sigmaX=random.uniform(0.4, 0.9))
                contrast_scale *= 0.85

            # Keep contrast-sensitive geo features [peak_diff, b_drop, edge_grad] consistent
            geo_aug[3] = float(np.clip(geo_aug[3] * contrast_scale, 0.0, 1.0))
            geo_aug[4] = float(np.clip(geo_aug[4] * contrast_scale, -1.0, 1.0))
            geo_aug[5] = float(np.clip(geo_aug[5] * contrast_scale, 0.0, 1.0))

        tensor_img = np.transpose((patch.astype(np.float32) / 127.5) - 1.0, (2, 0, 1))
        return (
            torch.from_numpy(tensor_img),
            torch.from_numpy(geo_aug),
            torch.tensor(label, dtype=torch.float32),
        )


def _collect_pi_cabinet_samples() -> tuple[
    list[tuple[np.ndarray, np.ndarray]],
    list[tuple[np.ndarray, np.ndarray]],
    list[tuple[np.ndarray, np.ndarray]],
    list[tuple[np.ndarray, np.ndarray]],
]:
    """
    Collect Pi cabinet domain samples:
    - Even GT boxes (16 insects) + glue creases from 04-05-00 + blank wrinkles from 02-02-12 -> train
    - Odd GT boxes (16 unseen insects) + non-GT artifacts from 04-05-00 -> held-out Pi val
    """
    pi_img_path = Path(r"C:\SmartInsectDetector\backend\uploads\PI5-001\2026-12-04\04-05-00-716441-PM_ATTEMPT-1.jpg")
    pi_csv_path = Path(r"C:\SmartInsectDetector\focustest\04-05-00-716441-PM_ATTEMPT-1_insect_sizes.csv")
    blank_path = Path(r"C:\SmartInsectDetector\focustest\sample_images\02-02-12-174797-AM_ATTEMPT-1.jpg")

    pi_tr_pos, pi_tr_neg, pi_va_pos, pi_va_neg = [], [], [], []
    if pi_img_path.is_file() and pi_csv_path.is_file():
        img = cv2.imread(str(pi_img_path))
        sheet = crop_yellow_sheet(img)
        res = cv2.matchTemplate(img[::4, ::4], sheet[::4, ::4], cv2.TM_CCOEFF_NORMED)
        _, _, _, max_loc = cv2.minMaxLoc(res)
        ox, oy = max_loc[0] * 4, max_loc[1] * 4

        gt_even, gt_odd = [], []
        with pi_csv_path.open(newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                bid = int(r["box_id"])
                box = (
                    int(r["x_px"]) - ox,
                    int(r["y_px"]) - oy,
                    int(r["x_px"]) + int(r["width_px"]) - ox,
                    int(r["y_px"]) + int(r["height_px"]) - oy,
                )
                (gt_even if bid % 2 == 0 else gt_odd).append(box)

        gray = cv2.cvtColor(sheet, cv2.COLOR_BGR2GRAY)
        bg = cv2.medianBlur(gray, _CLASSICAL_CONFIG["median_blur_kernel"])
        diff = cv2.subtract(bg, gray)
        dets, mask = detect_candidates(sheet, _CLASSICAL_CONFIG)

        def _hits(d, boxes):
            return any(
                not (d["x1"] + 12 < x1 or d["x0"] - 12 > x2 or d["y1"] + 12 < y1 or d["y0"] - 12 > y2)
                for x1, y1, x2, y2 in boxes
            )

        for idx, d in enumerate(dets):
            if d["area_px"] < 24:
                continue
            crop, geo = extract_candidate_crop_and_features(sheet, diff, mask, d)
            if _hits(d, gt_even):
                pi_tr_pos.append((crop, geo))
            elif _hits(d, gt_odd):
                pi_va_pos.append((crop, geo))
            else:
                (pi_tr_neg if idx % 2 == 0 else pi_va_neg).append((crop, geo))

    if blank_path.is_file():
        b_img = cv2.imread(str(blank_path))
        b_sheet = crop_yellow_sheet(b_img)
        b_gray = cv2.cvtColor(b_sheet, cv2.COLOR_BGR2GRAY)
        b_bg = cv2.medianBlur(b_gray, _CLASSICAL_CONFIG["median_blur_kernel"])
        b_diff = cv2.subtract(b_bg, b_gray)
        low_cfg = dict(_CLASSICAL_CONFIG, min_peak_difference=0, minimum_area_px=20)
        b_dets, b_mask = detect_candidates(b_sheet, low_cfg)
        for d in b_dets:
            crop, geo = extract_candidate_crop_and_features(b_sheet, b_diff, b_mask, d)
            pi_tr_neg.append((crop, geo))

    return pi_tr_pos, pi_tr_neg, pi_va_pos, pi_va_neg


def train() -> None:
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    t0 = time.time()
    cache_path = Path(__file__).resolve().parent / ".crop_cache.npz"
    if cache_path.is_file():
        print(f"Loading cached crops from {cache_path}...", flush=True)
        data = np.load(str(cache_path))
        tr_pos = list(zip(data["tr_pos_img"], data["tr_pos_geo"]))
        tr_neg = list(zip(data["tr_neg_img"], data["tr_neg_geo"]))
        va_pos = list(zip(data["va_pos_img"], data["va_pos_geo"]))
        va_neg = list(zip(data["va_neg_img"], data["va_neg_geo"]))
    else:
        print("Collecting candidate crops from dataset/train and dataset/val...", flush=True)
        tr_pos, tr_neg = _collect_split_samples("train", max_images=160)
        va_pos, va_neg = _collect_split_samples("val", max_images=73)
        np.savez_compressed(
            str(cache_path),
            tr_pos_img=np.stack([c for c, _ in tr_pos]),
            tr_pos_geo=np.stack([g for _, g in tr_pos]),
            tr_neg_img=np.stack([c for c, _ in tr_neg]),
            tr_neg_geo=np.stack([g for _, g in tr_neg]),
            va_pos_img=np.stack([c for c, _ in va_pos]),
            va_pos_geo=np.stack([g for _, g in va_pos]),
            va_neg_img=np.stack([c for c, _ in va_neg]),
            va_neg_geo=np.stack([g for _, g in va_neg]),
        )
    pi_tr_pos, pi_tr_neg, pi_va_pos, pi_va_neg = _collect_pi_cabinet_samples()
    print(
        f"Collected in {time.time() - t0:.1f}s -> "
        f"Dataset Train(pos={len(tr_pos)}, neg={len(tr_neg)}) | "
        f"Dataset Val(pos={len(va_pos)}, neg={len(va_neg)}) | "
        f"Pi Train(pos={len(pi_tr_pos)}, neg={len(pi_tr_neg)}) | "
        f"Pi Held-Out(pos={len(pi_va_pos)}, neg={len(pi_va_neg)})",
        flush=True,
    )

    # Upsample Pi domain samples so the model adapts to both dataset and Pi cabinet lighting
    train_items = (
        [(c, g, 1.0) for c, g in tr_pos]
        + [(c, g, 0.0) for c, g in tr_neg]
        + [(c, g, 1.0) for c, g in pi_tr_pos] * 25
        + [(c, g, 0.0) for c, g in pi_tr_neg] * 25
    )
    ds_val_items = [(c, g, 1.0) for c, g in va_pos] + [(c, g, 0.0) for c, g in va_neg]
    pi_val_items = [(c, g, 1.0) for c, g in pi_va_pos] + [(c, g, 0.0) for c, g in pi_va_neg]

    train_loader = DataLoader(CropDataset(train_items, augment=True), batch_size=64, shuffle=True)
    ds_val_loader = DataLoader(CropDataset(ds_val_items, augment=False), batch_size=128, shuffle=False)
    pi_val_loader = DataLoader(CropDataset(pi_val_items, augment=False), batch_size=64, shuffle=False)

    model = TinyInsectCropNet()
    n_pos = sum(1 for _, _, y in train_items if y == 1.0)
    n_neg = len(train_items) - n_pos
    pos_weight = torch.tensor([max(0.5, n_neg / float(max(1, n_pos)))])
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=22)

    best_f1 = -1.0
    best_state = None
    best_metrics = {}

    for epoch in range(1, 23):
        model.train()
        for imgs, geos, labels in train_loader:
            optimizer.zero_grad()
            logits = model(imgs, geos)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        def _eval_loader(loader):
            probs_all, lbls_all = [], []
            with torch.no_grad():
                for imgs, geos, labels in loader:
                    probs_all.extend(torch.sigmoid(model(imgs, geos)).numpy().tolist())
                    lbls_all.extend(labels.numpy().tolist())
            preds = [1 if p >= 0.5 else 0 for p in probs_all]
            targets = [int(y) for y in lbls_all]
            tp = sum(1 for pr, y in zip(preds, targets) if pr == 1 and y == 1)
            fp = sum(1 for pr, y in zip(preds, targets) if pr == 1 and y == 0)
            fn = sum(1 for pr, y in zip(preds, targets) if pr == 0 and y == 1)
            tn = sum(1 for pr, y in zip(preds, targets) if pr == 0 and y == 0)
            acc = (tp + tn) / float(max(1, len(targets)))
            prec = tp / float(max(1, tp + fp))
            rec = tp / float(max(1, tp + fn))
            f1 = 2 * prec * rec / float(max(1e-9, prec + rec))
            return {"acc": acc, "prec": prec, "rec": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn, "tn": tn}

        ds_m = _eval_loader(ds_val_loader)
        pi_m = _eval_loader(pi_val_loader) if pi_val_items else ds_m
        combined_score = 0.55 * ds_m["f1"] + 0.45 * pi_m["f1"]

        if combined_score > best_f1:
            best_f1 = combined_score
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            best_metrics = {"epoch": epoch, "dataset_val": ds_m, "pi_held_out": pi_m}

    assert best_state is not None
    torch.save({"model_state": best_state, "val_metrics": best_metrics}, str(DEFAULT_MODEL_PATH))
    print(f"Saved best model to {DEFAULT_MODEL_PATH}", flush=True)
    print(f"Dataset Val: {best_metrics['dataset_val']}", flush=True)
    print(f"Pi Held-Out: {best_metrics['pi_held_out']}", flush=True)


if __name__ == "__main__":
    train()
