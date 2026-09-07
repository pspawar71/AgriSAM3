# -*- coding: utf-8 -*-
"""
QGIS Processing: SAM3 Batch Instances from SAM3
- Writes PNG for non‑geospatial inputs
- Writes GeoTIFF for geospatial inputs
- Orientation preserved exactly as SAM sees it
"""

import os
import pickle
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageFile, ImageOps
ImageFile.LOAD_TRUNCATED_IMAGES = True

import torch
import torch.nn as nn
import sam3
from sam3.model.sam3_image_processor import Sam3Processor

from qgis.PyQt.QtCore import QCoreApplication
from qgis.PyQt.QtGui import QIcon
from qgis.core import (
    QgsProcessingAlgorithm,
    QgsProcessingParameterFile,
    QgsProcessingParameterString,
    QgsProcessingParameterNumber,
    QgsProcessingContext,
    QgsProcessingFeedback,
)

# ---- GPU optimizations ----
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


# --------------------------------------------------------------------
# Detect if input raster has CRS + transform (true GeoTIFF)
# --------------------------------------------------------------------
def is_geospatial_tiff(path: str) -> bool:
    import rasterio
    try:
        with rasterio.open(path) as src:
            return (src.crs is not None) and (src.transform is not None)
    except Exception:
        return False


# --------------------------------------------------------------------
#  TIFF writers 
# --------------------------------------------------------------------
def write_instances_tif_strict(input_path: str, output_path: str, labels_2d_int32: np.ndarray):
    """Write single‑band Int32 GeoTIFF with CRS/transform preserved."""
    import rasterio

    outp = Path(output_path)
    outp.parent.mkdir(parents=True, exist_ok=True)

    lab = np.asarray(labels_2d_int32)
    if lab.ndim == 3 and 1 in lab.shape:
        lab = np.squeeze(lab)
    if lab.ndim != 2:
        raise ValueError(f"Instance raster must be 2D, got {lab.shape}")
    lab = lab.astype(np.int32)

    src = None
    try:
        src = rasterio.open(input_path)
    except:
        pass

    profile = {}
    if src is not None:
        try:
            profile = src.profile.copy()
        except:
            pass

    safe = {}
    for k in ("transform", "crs"):
        if k in profile and profile[k] is not None:
            safe[k] = profile[k]

    H, W = lab.shape
    clean = {
        "driver": "GTiff",
        "height": H,
        "width": W,
        "count": 1,
        "dtype": "int32",
        "compress": "lzw",
        "interleave": "band",
        "tiled": True,
        "nodata": 0,
    }
    clean.update(safe)

    with rasterio.open(outp, "w", **clean) as dst:
        dst.write(lab, 1)


def write_mask_tif_strict(input_path: str, output_path: str, mask_2d_uint8: np.ndarray):
    """Write single‑band UInt8 GeoTIFF mask."""
    import rasterio

    outp = Path(output_path)
    outp.parent.mkdir(parents=True, exist_ok=True)

    m = np.asarray(mask_2d_uint8).astype(np.uint8)
    if m.ndim == 3 and 1 in m.shape:
        m = np.squeeze(m)
    if m.ndim != 2:
        raise ValueError(f"Mask must be 2D, got {m.shape}")

    src = None
    try:
        src = rasterio.open(input_path)
    except:
        pass

    profile = {}
    if src is not None:
        try:
            profile = src.profile.copy()
        except:
            pass

    safe = {}
    for k in ("transform", "crs"):
        if k in profile and profile[k] is not None:
            safe[k] = profile[k]

    H, W = m.shape
    clean = {
        "driver": "GTiff",
        "height": H,
        "width": W,
        "count": 1,
        "dtype": "uint8",
        "compress": "lzw",
        "interleave": "band",
        "tiled": True,
        "nodata": 0,
    }
    clean.update(safe)

    with rasterio.open(outp, "w", **clean) as dst:
        dst.write(m, 1)


def write_rgb_tif_strict(input_path: str, output_path: str, rgb_hwc_uint8: np.ndarray):
    """Write RGB GeoTIFF."""
    import rasterio

    outp = Path(output_path)
    outp.parent.mkdir(parents=True, exist_ok=True)

    arr = np.asarray(rgb_hwc_uint8).astype(np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"RGB must be H×W×3, got {arr.shape}")

    src = None
    try:
        src = rasterio.open(input_path)
    except:
        pass

    profile = {}
    if src is not None:
        try:
            profile = src.profile.copy()
        except:
            pass

    safe = {}
    for k in ("transform", "crs"):
        if k in profile and profile[k] is not None:
            safe[k] = profile[k]

    H, W, _ = arr.shape
    clean = {
        "driver": "GTiff",
        "height": H,
        "width": W,
        "count": 3,
        "dtype": "uint8",
        "compress": "lzw",
        "interleave": "band",
        "tiled": True,
    }
    clean.update(safe)

    chw = np.transpose(arr, (2, 0, 1))
    with rasterio.open(outp, "w", **clean) as dst:
        dst.write(chw)


# --------------------------------------------------------------------
# PNG writers (non‑geospatial)
# --------------------------------------------------------------------
def write_png_mask(output_path: str, mask_uint8_2d: np.ndarray):
    img = Image.fromarray(mask_uint8_2d.astype(np.uint8), mode="L")
    img.save(output_path, format="PNG")


def write_png_instances(output_path: str, label_map_int32_2d: np.ndarray):
    arr = np.clip(label_map_int32_2d, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="L")
    img.save(output_path, format="PNG")


def write_png_rgb(output_path: str, rgb_uint8_hwc: np.ndarray):
    img = Image.fromarray(rgb_uint8_hwc.astype(np.uint8), mode="RGB")
    img.save(output_path, format="PNG")


# --------------------------------------------------------------------
# Orientation logic
# --------------------------------------------------------------------
def load_image_preserve_orientation(path: str, geospatial: bool):
    """
    Loads image safely:
    - GeoTIFF → read raw pixels (no EXIF)
    - Non‑geo → EXIF transpose to match visual orientation
    """
    with Image.open(path) as im:
        if geospatial:
            image = im.convert("RGB")
        else:
            image = ImageOps.exif_transpose(im).convert("RGB")

        np_img = np.array(image)
        W, H = image.size

    return image, np_img, H, W


# --------------------------------------------------------------------
# Move objects to CUDA recursively
# --------------------------------------------------------------------
def _move_obj_to_device(obj, device):
    visited = set()

    def _move(value):
        if id(value) in visited:
            return value
        visited.add(id(value))

        if isinstance(value, nn.Module):
            value = value.to(device)
            for name, child in value.named_children():
                try:
                    setattr(value, name, child.to(device))
                except:
                    pass
            return value

        if isinstance(value, torch.Tensor):
            try:
                return value.to(device)
            except:
                return value

        if isinstance(value, (list, tuple)):
            return type(value)(_move(v) for v in value)

        if isinstance(value, dict):
            return {k: _move(v) for k, v in value.items()}

        return value

    for name, value in vars(obj).items():
        try:
            moved = _move(value)
            if moved is not value:
                setattr(obj, name, moved)
        except:
            pass


# --------------------------------------------------------------------
# Expand prompt list
# --------------------------------------------------------------------
def expand_prompt(prompt: str):
    if not prompt or not prompt.strip():
        return []
    p = prompt.strip().lower()
    terms = [t.strip() for t in p.split(",") if t.strip()]
    return list(dict.fromkeys(terms))[:8]


# --------------------------------------------------------------------
# QGIS Processing Algorithm
# --------------------------------------------------------------------
class SAM3BatchMasksPKL(QgsProcessingAlgorithm):

    INPUT_DIR = "INPUT_DIR"
    OUTPUT_DIR = "OUTPUT_DIR"
    MODEL_PKL = "MODEL_PKL"
    POSITIVE_PROMPT = "POSITIVE_PROMPT"
    THRESHOLD = "THRESHOLD"

    # --- UI metadata ---
    def tr(self, s):
        return QCoreApplication.translate("SAM3BatchMasksPKL", s)

    def icon(self):
        icon_path = os.path.join(os.path.dirname(__file__), "Logo_AgriSam3.jpg")
        if os.path.exists(icon_path):
            return QIcon(icon_path)
        return super().icon()

    def createInstance(self):
        return SAM3BatchMasksPKL()

    def name(self):
        return "sam3_batch_masks_pkl"

    def displayName(self):
        return self.tr("SAM3 (Batch) – Instances, Binary Mask, RGB Mask")

    def group(self):
        return "AgriSAM3"

    def shortHelpString(self):
        return self.tr(
            "Batch‑process images with a SAM3 model.\n"
            "Inputs:\n"
            "  • Input folder: Path to the folder containing RGB image clips for segmentation.\n"
            "  • Output folder: Path to the folder where the segmented output images will be saved.\n"
            "  • SAM3 Model:Pre-trained .pkl file \n"
            "  • Text Prompt: `plants`\n"
            "  • Threshold: 0.0-1.0 (default: 0.3)\n"
            "Outputs (per image):\n"
            "  • Instance labels (GeoTIFF or PNG)\n"
            "  • Binary union mask (GeoTIFF or PNG)\n"
            "  • RGB mask (GeoTIFF or PNG)\n"
            "Writes PNG only for NON‑geospatial images.\n"
            "Writes GeoTIFF when CRS+transform are detected.\n"
            "summary.csv produced in output folder."
        )

    # --- Parameters ---
    def initAlgorithm(self, config=None):
        self.addParameter(QgsProcessingParameterFile(
            self.INPUT_DIR, self.tr("Input folder"),
            behavior=QgsProcessingParameterFile.Folder))
        self.addParameter(QgsProcessingParameterFile(
            self.OUTPUT_DIR, self.tr("Output folder"),
            behavior=QgsProcessingParameterFile.Folder))
        self.addParameter(QgsProcessingParameterFile(
            self.MODEL_PKL, self.tr("Your SAM3 model (.pkl)"),
            behavior=QgsProcessingParameterFile.File))
        self.addParameter(QgsProcessingParameterString(
            self.POSITIVE_PROMPT, self.tr("Text prompt"),
            defaultValue="plants"))
        self.addParameter(QgsProcessingParameterNumber(
            self.THRESHOLD, self.tr("Mask threshold"),
            type=QgsProcessingParameterNumber.Double, defaultValue=0.5))

    # --------------------------------------------------------------------
    # Core Processing
    # --------------------------------------------------------------------
    def processAlgorithm(self, parameters, context, feedback):

        input_dir = self.parameterAsString(parameters, self.INPUT_DIR, context)
        output_dir = self.parameterAsString(parameters, self.OUTPUT_DIR, context)
        model_pkl = self.parameterAsString(parameters, self.MODEL_PKL, context)
        positive_prompt = self.parameterAsString(parameters, self.POSITIVE_PROMPT, context)
        threshold = self.parameterAsDouble(parameters, self.THRESHOLD, context)

        os.makedirs(output_dir, exist_ok=True)

        feedback.pushInfo(f"Loading SAM3 model: {model_pkl}")
        with open(model_pkl, "rb") as f:
            model = pickle.load(f)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        feedback.pushInfo(f"Device: {device}")

        model.to(device).eval()

        processor = Sam3Processor(model, confidence_threshold=threshold)
        _move_obj_to_device(processor, device)

        torch.backends.cudnn.benchmark = True
        use_fp16 = (device.type == "cuda")
        inference_dtype = torch.float16 if use_fp16 else torch.float32
        feedback.pushInfo(f"Precision: {'FP16' if use_fp16 else 'FP32'}")

        prompts = expand_prompt(positive_prompt)

        exts = (".jpg", ".jpeg", ".png", ".tif", ".tiff")
        images = [f for f in os.listdir(input_dir) if f.lower().endswith(exts)]
        images.sort()

        results = []
        saved_paths = []
        total = len(images)

        for idx, fname in enumerate(images):

            if feedback.isCanceled():
                break

            img_path = os.path.join(input_dir, fname)

            try:
                # Check if this file is geospatial
                geo = is_geospatial_tiff(img_path)

                # Load image with correct orientation rules
                image, image_np, Horig, Worig = load_image_preserve_orientation(img_path, geo)

                all_masks = []
                all_scores = []

                # --- SAM inference ---
                with torch.inference_mode():
                    state = processor.set_image(image)

                    for p in prompts:
                        if feedback.isCanceled():
                            raise KeyboardInterrupt

                        with torch.autocast(
                            device_type="cuda",
                            dtype=inference_dtype,
                            enabled=(device.type == "cuda"),
                        ):
                            out = processor.set_text_prompt(state=state, prompt=p)

                        masks = out.get("masks")
                        scores = out.get("scores")

                        if masks is not None:
                            if torch.is_tensor(masks):
                                masks = masks.detach().cpu().numpy()

                            if masks.ndim == 4 and masks.shape[1] == 1:
                                masks = np.squeeze(masks, axis=1)

                            if masks.ndim == 2:
                                masks = masks[None, ...]

                            if masks.ndim == 3:
                                all_masks.append(masks)

                        if scores is not None:
                            if torch.is_tensor(scores):
                                scores = scores.detach().cpu().numpy()
                            all_scores.extend(np.ravel(scores))

                # ==================================================================
                # NO DETECTIONS → write empty rasters
                # ==================================================================
                if not all_masks:
                    feedback.pushInfo(f"[{idx+1}/{total}] {fname}: 0 instances")

                    label_map = np.zeros((Horig, Worig), dtype=np.int32)
                    union_u8 = np.zeros((Horig, Worig), dtype=np.uint8)
                    veg_rgb = np.zeros_like(image_np, dtype=np.uint8)

                    base = os.path.splitext(fname)[0]

                    if geo:
                        inst_path = os.path.join(output_dir, f"{base}_instances.tif")
                        mask_path = os.path.join(output_dir, f"{base}_mask.tif")
                        veg_path = os.path.join(output_dir, f"{base}_veg_rgb.tif")

                        write_instances_tif_strict(img_path, inst_path, label_map)
                        write_mask_tif_strict(img_path, mask_path, union_u8)
                        write_rgb_tif_strict(img_path, veg_path, veg_rgb)
                    else:
                        inst_path = os.path.join(output_dir, f"{base}_instances.png")
                        mask_path = os.path.join(output_dir, f"{base}_mask.png")
                        veg_path = os.path.join(output_dir, f"{base}_veg_rgb.png")

                        write_png_instances(inst_path, label_map)
                        write_png_mask(mask_path, union_u8)
                        write_png_rgb(veg_path, veg_rgb)

                    saved_paths.extend([inst_path, mask_path, veg_path])
                    results.append({
                        "image": fname,
                        "mask_count": 0,
                        "mean_probability": "No detections"
                    })

                    feedback.setProgress(int(((idx + 1) / total) * 100))
                    continue

                # ==================================================================
                # DETECTIONS → build label map
                # ==================================================================
                masks = np.concatenate(all_masks, axis=0)
                N, Hm, Wm = masks.shape

                scores_np = np.array(all_scores, dtype=np.float32)
                mean_score = float(np.mean(scores_np)) if scores_np.size > 0 else float("nan")

                resize_needed = (Hm != Horig or Wm != Worig)

                if scores_np.size >= N:
                    order = np.argsort(scores_np[:N])[::-1]
                else:
                    order = np.arange(N)

                label_map = np.zeros((Horig, Worig), dtype=np.int32)
                union_mask01 = np.zeros((Horig, Worig), dtype=np.uint8)

                for inst_idx in order:
                    m = (masks[inst_idx] > threshold).astype(np.uint8)

                    if resize_needed:
                        m_img = Image.fromarray(m * 255, mode="L")
                        m_resized = np.array(
                            m_img.resize((Worig, Horig), resample=Image.NEAREST)
                        )
                        m_bin = (m_resized >= 128)
                    else:
                        m_bin = (m == 1)

                    union_mask01 |= m_bin.astype(np.uint8)

                    new_pixels = m_bin & (label_map == 0)
                    if np.any(new_pixels):
                        label_map[new_pixels] = inst_idx + 1

                union_u8 = (union_mask01 * 255).astype(np.uint8)
                veg_rgb = (image_np * union_mask01[..., None]).astype(np.uint8)

                base = os.path.splitext(fname)[0]

                # ==================================================================
                # OUTPUT WRITING (TIFF or PNG)
                # ==================================================================
                if geo:
                    inst_path = os.path.join(output_dir, f"{base}_instances.tif")
                    mask_path = os.path.join(output_dir, f"{base}_mask.tif")
                    veg_path = os.path.join(output_dir, f"{base}_veg_rgb.tif")

                    write_instances_tif_strict(img_path, inst_path, label_map)
                    write_mask_tif_strict(img_path, mask_path, union_u8)
                    write_rgb_tif_strict(img_path, veg_path, veg_rgb)
                else:
                    inst_path = os.path.join(output_dir, f"{base}_instances.png")
                    mask_path = os.path.join(output_dir, f"{base}_mask.png")
                    veg_path = os.path.join(output_dir, f"{base}_veg_rgb.png")

                    write_png_instances(inst_path, label_map)
                    write_png_mask(mask_path, union_u8)
                    write_png_rgb(veg_path, veg_rgb)

                saved_paths.extend([inst_path, mask_path, veg_path])

                feedback.pushInfo(
                    f"[{idx+1}/{total}] {fname}: instances={N}, "
                    f"mean_score={round(mean_score,4) if not np.isnan(mean_score) else 'nan'}"
                )

                results.append({
                    "image": fname,
                    "mask_count": int(N),
                    "mean_probability": (
                        round(mean_score, 4) if not np.isnan(mean_score) else "nan"
                    ),
                })

            except KeyboardInterrupt:
                break
            except Exception as e:
                feedback.pushInfo(f"❌ Failed {fname}: {str(e)[:200]}")

            if total > 0:
                feedback.setProgress(int(((idx + 1) / total) * 100))

        # ==================================================================
        # Write summary CSV
        # ==================================================================
        csv_path = os.path.join(output_dir, "summary.csv")
        try:
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f,
                    fieldnames=["image", "mask_count", "mean_probability"])
                writer.writeheader()
                writer.writerows(results)
        except Exception as e:
            feedback.pushInfo(f"⚠️ Failed to write CSV: {e}")

        feedback.pushInfo("Finished — outputs saved.")

        return {
            "SUCCESSFUL_COUNT": len([r for r in results if isinstance(r.get("mask_count"), int) and r["mask_count"] > 0]),
            "TOTAL_IMAGES": len(images),
            "OUTPUT_PATHS": saved_paths,
            "CSV": csv_path,
        }
