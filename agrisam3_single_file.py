# -*- coding: utf-8 -*-
"""
QGIS Processing: SAM3 Single Image from .pkl
- Writes PNG for non‑geospatial inputs
- Writes GeoTIFF for geospatial inputs
- Orientation preserved exactly as SAM sees it
"""

import os
import pickle
from pathlib import Path

import numpy as np
from PIL import Image, ImageFile, ImageOps
ImageFile.LOAD_TRUNCATED_IMAGES = True

import torch
import torch.nn as nn
from sam3.model.sam3_image_processor import Sam3Processor

# QGIS
from qgis.PyQt.QtCore import QCoreApplication
from qgis.PyQt.QtGui import QIcon
from qgis.core import (
    QgsProcessingAlgorithm,
    QgsProcessingParameterRasterLayer,
    QgsProcessingParameterFile,
    QgsProcessingParameterString,
    QgsProcessingParameterNumber,
    QgsProcessingParameterRasterDestination,
    QgsProcessingContext,
    QgsProcessingFeedback,
)

# ---- GPU optimizations ----
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


# --------------------------------------------------------------------
#  Detect if input raster has CRS + transform
# --------------------------------------------------------------------
def is_geospatial_tiff(path: str) -> bool:
    import rasterio
    try:
        with rasterio.open(path) as src:
            return (src.crs is not None) and (src.transform is not None)
    except Exception:
        return False


# --------------------------------------------------------------------
# SAFE TIFF writers 
#-----------------------------------------------------------------------
def _safe_profile_from_src(input_path, H, W, count, dtype):
    import rasterio
    try:
        src = rasterio.open(input_path)
        profile = src.profile.copy()
    except Exception:
        profile = {}

    # Remove problematic inherited tags (JPEG / tiling)
    for k in (
        "photometric", "compress", "interleave",
        "tiled", "blockxsize", "blockysize"
    ):
        profile.pop(k, None)

    safe = {}
    for k in ("transform", "crs"):
        if k in profile and profile[k] is not None:
            safe[k] = profile[k]

    clean = {
        "driver": "GTiff",
        "height": H,
        "width": W,
        "count": count,
        "dtype": dtype,
        "compress": "lzw",
        "nodata": 0 if count == 1 else None,
    }
    clean.update(safe)

    return clean


def write_instances_tif_strict(input_path, output_path, labels_2d_int32):
    import rasterio
    lab = np.asarray(labels_2d_int32, dtype=np.int32)
    H, W = lab.shape
    profile = _safe_profile_from_src(input_path, H, W, 1, "int32")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(lab, 1)


def write_mask_tif_strict(input_path, output_path, mask_2d_uint8):
    import rasterio
    m = np.asarray(mask_2d_uint8, dtype=np.uint8)
    H, W = m.shape
    profile = _safe_profile_from_src(input_path, H, W, 1, "uint8")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(m, 1)


def write_rgb_tif_strict(input_path, output_path, rgb_hwc_uint8):
    import rasterio
    arr = np.asarray(rgb_hwc_uint8, dtype=np.uint8)
    H, W, _ = arr.shape
    profile = _safe_profile_from_src(input_path, H, W, 3, "uint8")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(np.transpose(arr, (2, 0, 1)))


# --------------------------------------------------------------------
#  PNG writers 
# --------------------------------------------------------------------
def write_png_mask(path, arr):
    Image.fromarray(arr.astype(np.uint8), "L").save(path, "PNG")


def write_png_instances(path, arr):
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "L").save(path, "PNG")


def write_png_rgb(path, arr):
    Image.fromarray(arr.astype(np.uint8), "RGB").save(path, "PNG")


# --------------------------------------------------------------------
# Orientation logic 
# --------------------------------------------------------------------
def load_image_preserve_orientation(path, geospatial):
    with Image.open(path) as im:
        if geospatial:
            image = im.convert("RGB")
        else:
            image = ImageOps.exif_transpose(im).convert("RGB")
        np_img = np.array(image)
        W, H = image.size
    return image, np_img, H, W


# --------------------------------------------------------------------
#  Device mover 
# --------------------------------------------------------------------
def _move_obj_to_device(obj, device):
    visited = set()

    def _move(v):
        if id(v) in visited:
            return v
        visited.add(id(v))
        if isinstance(v, nn.Module):
            return v.to(device)
        if isinstance(v, torch.Tensor):
            return v.to(device)
        if isinstance(v, (list, tuple)):
            return type(v)(_move(x) for x in v)
        if isinstance(v, dict):
            return {k: _move(x) for k, x in v.items()}
        return v

    for k, v in vars(obj).items():
        try:
            setattr(obj, k, _move(v))
        except Exception:
            pass


# --------------------------------------------------------------------
#  Prompt expansion 
# --------------------------------------------------------------------
def expand_prompt(prompt: str):
    if not prompt or not prompt.strip():
        return []
    p = prompt.strip().lower()
    terms = [t.strip() for t in p.split(",") if t.strip()]
    return list(dict.fromkeys(terms))[:8]


# --------------------------------------------------------------------
#  SINGLE‑IMAGE QGIS PROCESSING ALGORITHM
# --------------------------------------------------------------------
class SAM3SingleImagePKL(QgsProcessingAlgorithm):

    INPUT_RASTER = "INPUT_RASTER"
    MODEL_PKL = "MODEL_PKL"
    POSITIVE_PROMPT = "POSITIVE_PROMPT"
    THRESHOLD = "THRESHOLD"

    OUTPUT_INSTANCES = "OUTPUT_INSTANCES"
    OUTPUT_MASK = "OUTPUT_MASK"
    OUTPUT_VEG_RGB = "OUTPUT_VEG_RGB"

    # --- metadata ---
    def tr(self, s):
        return QCoreApplication.translate("SAM3SingleImagePKL", s)

    def icon(self):
        icon_path = os.path.join(os.path.dirname(__file__), "Logo_AgriSam3.jpg")
        if os.path.exists(icon_path):
            return QIcon(icon_path)
        return super().icon()

    def createInstance(self):
        return SAM3SingleImagePKL()

    def name(self):
        return "sam3_single_image_pkl"

    def displayName(self):
        return self.tr("SAM3 (Single) – Instances, Binary Mask, RGB Mask")

    def group(self):
        return "AgriSAM3"

    # --- parameters ---
    def initAlgorithm(self, config=None):

        self.addParameter(QgsProcessingParameterRasterLayer(
            self.INPUT_RASTER, self.tr("Input raster layer")))

        self.addParameter(QgsProcessingParameterFile(
            self.MODEL_PKL, self.tr("Pickled SAM3 model (.pkl)"),
            behavior=QgsProcessingParameterFile.File))

        self.addParameter(QgsProcessingParameterString(
            self.POSITIVE_PROMPT, self.tr("Text prompt"),
            defaultValue="plants"))

        self.addParameter(QgsProcessingParameterNumber(
            self.THRESHOLD, self.tr("Mask threshold"),
            type=QgsProcessingParameterNumber.Double,
            defaultValue=0.5))

        self.addParameter(QgsProcessingParameterRasterDestination(
            self.OUTPUT_INSTANCES, self.tr("Output instances")))

        self.addParameter(QgsProcessingParameterRasterDestination(
            self.OUTPUT_MASK, self.tr("Output binary mask")))

        self.addParameter(QgsProcessingParameterRasterDestination(
            self.OUTPUT_VEG_RGB, self.tr("Output RGB Mask")))

    # ----------------------------------------------------------------
    # Core processing 
    # ----------------------------------------------------------------
    def processAlgorithm(self, parameters, context, feedback):

        layer = self.parameterAsRasterLayer(parameters, self.INPUT_RASTER, context)
        img_path = layer.source().split("|")[0]

        model_pkl = self.parameterAsString(parameters, self.MODEL_PKL, context)
        prompt = self.parameterAsString(parameters, self.POSITIVE_PROMPT, context)
        threshold = self.parameterAsDouble(parameters, self.THRESHOLD, context)

        geo = is_geospatial_tiff(img_path)

        image, image_np, Horig, Worig = load_image_preserve_orientation(img_path, geo)

        with open(model_pkl, "rb") as f:
            model = pickle.load(f)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # If model is a torch module this will move it; otherwise it will raise,
        # so guard with try/except to avoid crashing for non-module pickles.
        try:
            model.to(device).eval()
        except Exception:
            # Not a torch module; proceed as-is
            pass

        processor = Sam3Processor(model, confidence_threshold=threshold)
        _move_obj_to_device(processor, device)

        prompts = expand_prompt(prompt)

        all_masks = []
        all_scores = []

        with torch.inference_mode():
            state = processor.set_image(image)
            for p in prompts:
                out = processor.set_text_prompt(state=state, prompt=p)
                masks = out.get("masks")
                scores = out.get("scores")

                if torch.is_tensor(masks):
                    masks = masks.cpu().numpy()
                if masks is not None and getattr(masks, "ndim", None) == 4:
                    # convert (N,1,H,W) -> (N,H,W)
                    all_masks.append(masks[:, 0])

                if torch.is_tensor(scores):
                    scores = scores.cpu().numpy()
                if scores is not None:
                    all_scores.extend(np.ravel(scores))

        # prepare outputs
        label_map = np.zeros((Horig, Worig), dtype=np.int32)
        union01 = np.zeros((Horig, Worig), dtype=np.uint8)

        if all_masks:
            masks = np.concatenate(all_masks, axis=0)
            scores = np.asarray(all_scores, dtype=np.float32)

            # If the number of scores doesn't match masks, warn and use original order
            if scores.size != masks.shape[0]:
                feedback.pushWarning(
                    f"Found {masks.shape[0]} masks but {scores.size} scores. Using the original mask order."
                )
                order = np.arange(masks.shape[0])
            else:
                # Replace NaNs/Infs with very small values so sorting is safe
                safe_scores = np.nan_to_num(
                    scores,
                    nan=-np.inf,
                    posinf=-np.inf,
                    neginf=-np.inf,
                )
                # sort descending by score, stable sort
                order = np.argsort(-safe_scores, kind="stable")
        else:
            feedback.pushWarning("No masks were produced for the given prompt(s); outputs will be empty.")
            masks = np.zeros((0, Horig, Worig), dtype=bool)
            order = np.array([], dtype=int)

        next_instance_id = 1
        for mask_index in order:
            m = masks[mask_index]
            if m.dtype == np.bool_:
                mb = m
            else:
                mb = m > threshold

            union01 |= mb.astype(np.uint8)

            new_pixels = mb & (label_map == 0)

            if np.any(new_pixels):
                label_map[new_pixels] = next_instance_id
                next_instance_id += 1

        union_u8 = union01.astype(np.uint8) * 255
        veg_rgb = image_np * union01[..., None]

        # ---- OUTPUT (same rule as batch) ----
        out_inst = self.parameterAsOutputLayer(parameters, self.OUTPUT_INSTANCES, context)
        out_mask = self.parameterAsOutputLayer(parameters, self.OUTPUT_MASK, context)
        out_veg = self.parameterAsOutputLayer(parameters, self.OUTPUT_VEG_RGB, context)

        if geo:
            write_instances_tif_strict(img_path, out_inst, label_map)
            write_mask_tif_strict(img_path, out_mask, union_u8)
            write_rgb_tif_strict(img_path, out_veg, veg_rgb)
        else:
            write_png_instances(out_inst, label_map)
            write_png_mask(out_mask, union_u8)
            write_png_rgb(out_veg, veg_rgb)

        return {
            self.OUTPUT_INSTANCES: out_inst,
            self.OUTPUT_MASK: out_mask,
            self.OUTPUT_VEG_RGB: out_veg,
        }
