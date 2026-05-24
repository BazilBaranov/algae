import torch
from torchvision import transforms
from PIL import Image
from pathlib import Path
from typing import Union
from .config import config
from .yolo import get_yolo_model
from .resnet import get_resnet_model
from .transform import get_transform
import csv

import json

def prepare_crop_for_resnet(crop: Image.Image, resnet_inference_transform: transforms.Compose, device: torch.device) -> torch.Tensor:
    """
    crop: PIL.Image
    return: tensor shape [1, 3, 224, 224]
    """
    crop = crop.convert("RGB")

    x = resnet_inference_transform(crop)
    x = x.unsqueeze(0)
    x = x.to(device)

    return x


def prepare_crops_batch_for_resnet(
    crops: list[Image.Image],
    resnet_inference_transform: transforms.Compose,
    device: torch.device,
) -> torch.Tensor:
    """
    crops: list[PIL.Image]
    return: tensor shape [B, 3, 224, 224]
    """
    tensors = []

    for crop in crops:
        crop = crop.convert("RGB")
        x = resnet_inference_transform(crop)
        tensors.append(x)

    batch = torch.stack(tensors, dim=0)
    batch = batch.to(device)

    return batch


def infer_batch(
    image_paths: list[Union[str, Path]],
    yolo,
    resnet,
    resnet_inference_transform: transforms.Compose,
    class_names: list[str],
    device: torch.device,
    padding_ratio: float = 0.15,
    resnet_batch_size: int = 32,
    yolo_conf_threshold: float = 0.0,
):
    resnet.eval()

    image_paths = [Path(p) for p in image_paths]
    image_paths = [
        p for p in image_paths
        if p.suffix.lower() in config.IMAGE_EXTENSIONS
    ]

    results = []

    all_crops = []
    crop_meta = []

    num_classes = len(class_names)

    image_probs = {
        str(path): torch.zeros(num_classes, dtype=torch.float32)
        for path in image_paths
    }

    image_box_infos = {
        str(path): []
        for path in image_paths
    }

    for img_path in image_paths:
        img = Image.open(img_path).convert("RGB")
        img_w, img_h = img.size

        yolo_results = yolo(img, verbose=False)
        boxes = yolo_results[0].boxes

        if boxes is None or len(boxes) == 0:
            results.append(
                {
                    "image_path": str(img_path),
                    "pred_class": None,
                    "pred_class_id": None,
                    "pred_conf": None,
                    "num_boxes": 0,
                    "boxes": [],
                    "status": "no_objects_detected",
                }
            )
            continue

        xyxy = boxes.xyxy.cpu().numpy()
        confs_yolo = boxes.conf.cpu().numpy()

        filtered = [
            (box, conf_y)
            for box, conf_y in zip(xyxy, confs_yolo)
            if conf_y >= yolo_conf_threshold
        ]

        if len(filtered) == 0:
            results.append(
                {
                    "image_path": str(img_path),
                    "pred_class": None,
                    "pred_class_id": None,
                    "pred_conf": None,
                    "num_boxes": 0,
                    "boxes": [],
                    "status": "all_boxes_filtered_by_yolo_conf",
                }
            )
            continue

        maxS = 0

        for box, _ in filtered:
            x1, y1, x2, y2 = map(int, box)
            w = x2 - x1
            h = y2 - y1
            maxS = max(maxS, w * h)

        if maxS <= 0:
            results.append(
                {
                    "image_path": str(img_path),
                    "pred_class": None,
                    "pred_class_id": None,
                    "pred_conf": None,
                    "num_boxes": 0,
                    "boxes": [],
                    "status": "invalid_boxes",
                }
            )
            continue

        for box_id, (box, conf_y) in enumerate(filtered):
            x1, y1, x2, y2 = map(int, box)

            w = x2 - x1
            h = y2 - y1


            if w <= 0 or h <= 0:
                continue

            S = w * h
            coeff = (S / maxS) ** 2

            pad_x = int(w * padding_ratio)
            pad_y = int(h * padding_ratio)

            x1_pad = max(0, x1 - pad_x)
            y1_pad = max(0, y1 - pad_y)
            x2_pad = min(img_w, x2 + pad_x)
            y2_pad = min(img_h, y2 + pad_y)

            crop = img.crop((x1_pad, y1_pad, x2_pad, y2_pad))

            if crop.width < 10 or crop.height < 10:
                continue

            all_crops.append(crop)

            crop_meta.append(
                {
                    "image_path": str(img_path),
                    "box_id": box_id,
                    "bbox": [x1, y1, x2, y2],
                    "bbox_padded": [x1_pad, y1_pad, x2_pad, y2_pad],
                    "yolo_conf": float(conf_y),
                    "coeff": float(coeff),
                }
            )

    if len(all_crops) == 0:
        return results

    with torch.no_grad():
        for start in range(0, len(all_crops), resnet_batch_size):
            end = start + resnet_batch_size

            crops_batch = all_crops[start:end]
            meta_batch = crop_meta[start:end]

            input_batch = prepare_crops_batch_for_resnet(
                crops=crops_batch,
                device=device,
                resnet_inference_transform=resnet_inference_transform
            )

            output = resnet(input_batch)
            probs = torch.softmax(output, dim=1).cpu()

            for probs_i, meta in zip(probs, meta_batch):
                img_key = meta["image_path"]
                coeff = meta["coeff"]

                image_probs[img_key] += probs_i * coeff

                top_prob, top_idx = torch.max(probs_i, dim=0)

                box_info = {
                    "box_id": meta["box_id"],
                    "bbox": meta["bbox"],
                    "bbox_padded": meta["bbox_padded"],
                    "yolo_conf": meta["yolo_conf"],
                    "resnet_class_id": int(top_idx.item()),
                    "resnet_class": class_names[top_idx.item()],
                    "resnet_conf": float(top_prob.item()),
                    "coeff": coeff,
                    "resnet_probs": probs_i.tolist(),
                }

                image_box_infos[img_key].append(box_info)

    already_returned = {item["image_path"] for item in results}

    for img_path in image_paths:
        img_key = str(img_path)

        if img_key in already_returned:
            continue

        boxes_info = image_box_infos[img_key]

        if len(boxes_info) == 0:
            results.append(
                {
                    "image_path": img_key,
                    "pred_class": None,
                    "pred_class_id": None,
                    "pred_conf": None,
                    "num_boxes": 0,
                    "boxes": [],
                    "status": "no_valid_crops",
                }
            )
            continue

        probs_sum = image_probs[img_key]
        top_prob, top_idx = torch.max(probs_sum, dim=0)

        results.append(
            {
                "image_path": img_key,
                "pred_class": class_names[top_idx.item()],
                "pred_class_id": int(top_idx.item()),
                "pred_conf": float(top_prob.item()),
                "num_boxes": len(boxes_info),
                "boxes": boxes_info,
                "image_probs": probs_sum.tolist(),
                "status": "ok",
            }
        )

    return results


def build_summary(results: list[dict], class_names: list[str]) -> dict:
    """
    Builds dataset-level statistics from inference results.

    algae_count_by_species:
        how many individual algae boxes were classified as each species.

    photos_count_by_species:
        how many photos contain at least one algae box of each species.
        One photo is counted only once per species.
    """
    algae_count_by_species = {class_name: 0 for class_name in class_names}
    photos_count_by_species = {class_name: 0 for class_name in class_names}
    status_counts = {}

    total_boxes = 0
    photos_with_detected_algae = 0

    for item in results:
        status = item.get("status", "unknown")
        status_counts[status] = status_counts.get(status, 0) + 1

        boxes = item.get("boxes", []) or []
        total_boxes += len(boxes)

        species_on_image = set()

        for box in boxes:
            species = box.get("resnet_class")

            if species not in algae_count_by_species:
                # Defensive branch: keeps summary robust if class_names/config changes.
                algae_count_by_species[species] = 0
                photos_count_by_species[species] = 0

            algae_count_by_species[species] += 1
            species_on_image.add(species)

        if species_on_image:
            photos_with_detected_algae += 1

        for species in species_on_image:
            photos_count_by_species[species] += 1

    return {
        "total_images": len(results),
        "photos_with_detected_algae": photos_with_detected_algae,
        "photos_without_detected_algae": len(results) - photos_with_detected_algae,
        "total_detected_algae": total_boxes,
        "algae_count_by_species": algae_count_by_species,
        "photos_count_by_species": photos_count_by_species,
        "status_counts": status_counts,
    }

def run_inference_on_dataset(input_dir: Union[str, Path], output_dir: Union[str, Path]):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print('device', device)

    yolo_model = get_yolo_model(config)
    resnet_model = get_resnet_model(config)
    resnet_inference_transform = get_transform(config)

    yolo_model.to(device)
    resnet_model.to(device)

    image_paths = list(Path(input_dir).glob("*"))

    print('Length of dataset', len(image_paths))

    results = infer_batch(
        image_paths=image_paths,
        yolo=yolo_model,
        resnet=resnet_model,
        resnet_inference_transform=resnet_inference_transform,
        class_names=config.class_names,
        device=device,
        padding_ratio=0.15,
        resnet_batch_size=32,
        yolo_conf_threshold=0.0,
    )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_csv_path = output_dir / "results.csv"

    with results_csv_path.open("w", newline="", encoding="utf-8") as csvfile:
        fieldnames = ["image_path", "pred_class", "pred_class_id", "pred_conf", "num_boxes", "status"]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

        writer.writeheader()
        for item in results:
            writer.writerow(
                {
                    "image_path": item["image_path"],
                    "pred_class": item["pred_class"],
                    "pred_class_id": item["pred_class_id"],
                    "pred_conf": item["pred_conf"],
                    "num_boxes": item["num_boxes"],
                    "status": item["status"],
                }
            )

    summary = build_summary(
        results=results,
        class_names=config.class_names,
    )

    summary_json_path = output_dir / "summary.json"
    with summary_json_path.open("w", encoding="utf-8") as jsonfile:
        json.dump(summary, jsonfile, ensure_ascii=False, indent=2)

    return results

