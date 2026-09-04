# -*- coding: utf-8 -*-
"""
QGIS Processing: SAM3 Single Image from .pkl

Outputs
-------
1. Instance raster:
   0 = background
   1...N = consecutive instance identifiers

2. Binary mask:
   0 = background
   255 = detected foreground

3. RGB mask:
   Original RGB values for detected foreground
   Black background

Processing logic
----------------
- Comma-separated prompt terms are evaluated individually by SAM3.
- Masks and scores from all prompt terms are collected.
- All collected masks are ranked together by confidence score.
- Higher-confidence masks receive overlapping pixels first.
- Consecutive instance IDs are assigned in ranked order.
- All masks contribute to the binary and RGB union outputs.

Output formats
--------------
- GeoTIFF for geospatial inputs.
- PNG for non-geospatial inputs.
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

# QGIS imports
from qgis.PyQt.QtCore import QCoreApplication
from qgis.PyQt.QtGui import QIcon
from qgis.core import (
    QgsProcessingAlgorithm,
    QgsProcessingFeedback,
    QgsProcessingParameterFile,
    QgsProcessingParameterNumber,
    QgsProcessingParameterRasterDestination,
    QgsProcessingParameterRasterLayer,
    QgsProcessingParameterString,
)


# ---------------------------------------------------------------------
# GPU optimizations
# ---------------------------------------------------------------------

if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


# ---------------------------------------------------------------------
# Detect geospatial TIFF
# ---------------------------------------------------------------------

def is_geospatial_tiff(path):
    """Return True if the input has both a CRS and transform."""

    import rasterio

    try:
        with rasterio.open(path) as src:
            return (
                src.crs is not None
                and src.transform is not None
            )
    except Exception:
        return False


# ---------------------------------------------------------------------
# Safe GeoTIFF profile
# ---------------------------------------------------------------------

def _safe_profile_from_src(
    input_path,
    height,
    width,
    count,
    dtype,
):
    """Create a clean GeoTIFF profile with CRS and transform."""

    import rasterio

    source_profile = {}

    try:
        with rasterio.open(input_path) as src:
            source_profile = src.profile.copy()
    except Exception:
        source_profile = {}

    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": count,
        "dtype": dtype,
        "compress": "lzw",
    }

    for key in ("transform", "crs"):
        value = source_profile.get(key)

        if value is not None:
            profile[key] = value

    if count == 1:
        profile["nodata"] = 0

    return profile


# ---------------------------------------------------------------------
# GeoTIFF writers
# ---------------------------------------------------------------------

def write_instances_tif_strict(
    input_path,
    output_path,
    labels_2d,
):
    """Write a single-band Int32 instance raster."""

    import rasterio

    labels = np.asarray(labels_2d)

    if labels.ndim == 3 and 1 in labels.shape:
        labels = np.squeeze(labels)

    if labels.ndim != 2:
        raise ValueError(
            f"Instance raster must be 2D, got {labels.shape}"
        )

    labels = labels.astype(np.int32)
    height, width = labels.shape

    profile = _safe_profile_from_src(
        input_path,
        height,
        width,
        1,
        "int32",
    )

    Path(output_path).parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with rasterio.open(
        output_path,
        "w",
        **profile,
    ) as dst:
        dst.write(labels, 1)


def write_mask_tif_strict(
    input_path,
    output_path,
    mask_2d,
):
    """Write a single-band UInt8 binary mask."""

    import rasterio

    mask = np.asarray(mask_2d)

    if mask.ndim == 3 and 1 in mask.shape:
        mask = np.squeeze(mask)

    if mask.ndim != 2:
        raise ValueError(
            f"Binary mask must be 2D, got {mask.shape}"
        )

    mask = mask.astype(np.uint8)
    height, width = mask.shape

    profile = _safe_profile_from_src(
        input_path,
        height,
        width,
        1,
        "uint8",
    )

    Path(output_path).parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with rasterio.open(
        output_path,
        "w",
        **profile,
    ) as dst:
        dst.write(mask, 1)


def write_rgb_tif_strict(
    input_path,
    output_path,
    rgb_hwc,
):
    """Write a three-band UInt8 RGB GeoTIFF."""

    import rasterio
    from rasterio.enums import ColorInterp

    rgb = np.asarray(rgb_hwc)

    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(
            f"RGB output must have shape H x W x 3, got {rgb.shape}"
        )

    rgb = rgb.astype(np.uint8)
    height, width, _ = rgb.shape

    profile = _safe_profile_from_src(
        input_path,
        height,
        width,
        3,
        "uint8",
    )

    # Black background remains a valid RGB value.
    profile.pop("nodata", None)

    profile.update(
        {
            "photometric": "RGB",
            "interleave": "pixel",
        }
    )

    Path(output_path).parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    rgb_chw = np.transpose(rgb, (2, 0, 1))

    with rasterio.open(
        output_path,
        "w",
        **profile,
    ) as dst:

        dst.write(rgb_chw)

        dst.colorinterp = (
            ColorInterp.red,
            ColorInterp.green,
            ColorInterp.blue,
        )


# ---------------------------------------------------------------------
# PNG writers
# ---------------------------------------------------------------------

def write_png_mask(output_path, mask_2d):
    """Write a binary mask as an 8-bit PNG."""

    mask = np.asarray(
        mask_2d,
        dtype=np.uint8,
    )

    Path(output_path).parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    Image.fromarray(
        mask,
        mode="L",
    ).save(
        output_path,
        format="PNG",
    )


def write_png_instances(output_path, labels_2d):
    """
    Write instance labels as a 16-bit PNG.

    This preserves up to 65,535 instance IDs.
    """

    labels = np.asarray(labels_2d)

    maximum_label = int(
        labels.max()
    ) if labels.size else 0

    if maximum_label > 65535:
        raise ValueError(
            "The instance map contains more than 65,535 labels. "
            "Use GeoTIFF output instead."
        )

    labels = labels.astype(np.uint16)

    Path(output_path).parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    Image.fromarray(
        labels,
        mode="I;16",
    ).save(
        output_path,
        format="PNG",
    )


def write_png_rgb(output_path, rgb_hwc):
    """Write an RGB image as a PNG."""

    rgb = np.asarray(
        rgb_hwc,
        dtype=np.uint8,
    )

    Path(output_path).parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    Image.fromarray(
        rgb,
        mode="RGB",
    ).save(
        output_path,
        format="PNG",
    )


# ---------------------------------------------------------------------
# Image loading and orientation
# ---------------------------------------------------------------------

def load_image_preserve_orientation(path, geospatial):
    """
    Load the input using the orientation supplied to SAM3.

    Geospatial rasters:
    - EXIF orientation is not applied.

    Non-geospatial images:
    - EXIF orientation is applied.
    """

    with Image.open(path) as src:

        if geospatial:
            image = src.convert("RGB")
        else:
            image = ImageOps.exif_transpose(
                src
            ).convert("RGB")

        image_array = np.asarray(
            image,
            dtype=np.uint8,
        )

        width, height = image.size

    return image, image_array, height, width


# ---------------------------------------------------------------------
# Device mover
# ---------------------------------------------------------------------

def _move_obj_to_device(obj, device):
    """Recursively move modules and tensors to the selected device."""

    visited = set()

    def _move(value):

        if id(value) in visited:
            return value

        visited.add(id(value))

        if isinstance(value, nn.Module):
            try:
                value = value.to(device)

                for name, child in value.named_children():
                    try:
                        setattr(
                            value,
                            name,
                            child.to(device),
                        )
                    except Exception:
                        pass

                return value

            except Exception:
                return value

        if isinstance(value, torch.Tensor):
            try:
                return value.to(device)
            except Exception:
                return value

        if isinstance(value, list):
            return [_move(item) for item in value]

        if isinstance(value, tuple):
            return tuple(_move(item) for item in value)

        if isinstance(value, dict):
            return {
                key: _move(item)
                for key, item in value.items()
            }

        return value

    for name, value in vars(obj).items():

        try:
            moved = _move(value)

            if moved is not value:
                setattr(obj, name, moved)

        except Exception:
            pass


# ---------------------------------------------------------------------
# Prompt expansion
# ---------------------------------------------------------------------

def expand_prompt(prompt):
    """
    Split comma-separated prompt terms.

    Duplicate terms are removed while preserving their input order.
    """

    if not prompt or not prompt.strip():
        return []

    terms = [
        term.strip().lower()
        for term in prompt.split(",")
        if term.strip()
    ]

    return list(dict.fromkeys(terms))[:8]


# ---------------------------------------------------------------------
# Prepare mask array
# ---------------------------------------------------------------------

def prepare_masks(masks):
    """Convert returned masks to shape [N, H, W]."""

    if masks is None:
        return None

    if torch.is_tensor(masks):
        masks = masks.detach().cpu().numpy()
    else:
        masks = np.asarray(masks)

    # [N, 1, H, W] -> [N, H, W]
    if (
        masks.ndim == 4
        and masks.shape[1] == 1
    ):
        masks = np.squeeze(masks, axis=1)

    # [H, W] -> [1, H, W]
    if masks.ndim == 2:
        masks = masks[None, ...]

    if masks.ndim != 3:
        return None

    return masks


# ---------------------------------------------------------------------
# Prepare score array
# ---------------------------------------------------------------------

def prepare_scores(scores):
    """Convert returned scores to a one-dimensional float32 array."""

    if scores is None:
        return np.array([], dtype=np.float32)

    if torch.is_tensor(scores):
        scores = scores.detach().cpu().numpy()

    return np.ravel(
        np.asarray(
            scores,
            dtype=np.float32,
        )
    )


# =====================================================================
# QGIS Processing Algorithm
# =====================================================================

class SAM3SingleImagePKL(QgsProcessingAlgorithm):

    INPUT_RASTER = "INPUT_RASTER"
    MODEL_PKL = "MODEL_PKL"
    POSITIVE_PROMPT = "POSITIVE_PROMPT"
    THRESHOLD = "THRESHOLD"

    OUTPUT_INSTANCES = "OUTPUT_INSTANCES"
    OUTPUT_MASK = "OUTPUT_MASK"
    OUTPUT_VEG_RGB = "OUTPUT_VEG_RGB"

    # -----------------------------------------------------------------
    # Metadata
    # -----------------------------------------------------------------

    def tr(self, text):
        return QCoreApplication.translate(
            "SAM3SingleImagePKL",
            text,
        )

    def icon(self):

        icon_path = os.path.join(
            os.path.dirname(__file__),
            "Logo_AgriSam3.jpg",
        )

        if os.path.exists(icon_path):
            return QIcon(icon_path)

        return super().icon()

    def createInstance(self):
        return SAM3SingleImagePKL()

    def name(self):
        return "sam3_single_image_pkl"

    def displayName(self):
        return self.tr(
            "SAM3 (Single) - Instances, Binary Mask, RGB Mask"
        )

    def group(self):
        return "AgriSAM3"


    def shortHelpString(self):
        return self.tr(
            """
            <h3>SAM3 Single-Image Segmentation</h3>

            
            <b>Outputs</b><br/>
            1. Consecutive instance labels<br/>
            2. Binary mask with values 0 and 255<br/>
            3. Original RGB values over detected foreground
            """
        )

    # -----------------------------------------------------------------
    # Parameters
    # -----------------------------------------------------------------

    def initAlgorithm(self, config=None):

        self.addParameter(
            QgsProcessingParameterRasterLayer(
                self.INPUT_RASTER,
                self.tr("Input raster layer"),
            )
        )

        self.addParameter(
            QgsProcessingParameterFile(
                self.MODEL_PKL,
                self.tr("Pickled SAM3 model (.pkl)"),
                behavior=QgsProcessingParameterFile.File,
            )
        )

        self.addParameter(
            QgsProcessingParameterString(
                self.POSITIVE_PROMPT,
                self.tr("Text prompt"),
                defaultValue="plants",
            )
        )

        self.addParameter(
            QgsProcessingParameterNumber(
                self.THRESHOLD,
                self.tr("Confidence and mask threshold"),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=0.5,
                minValue=0.0,
                maxValue=1.0,
            )
        )

        self.addParameter(
            QgsProcessingParameterRasterDestination(
                self.OUTPUT_INSTANCES,
                self.tr("Output instances"),
            )
        )

        self.addParameter(
            QgsProcessingParameterRasterDestination(
                self.OUTPUT_MASK,
                self.tr("Output binary mask"),
            )
        )

        self.addParameter(
            QgsProcessingParameterRasterDestination(
                self.OUTPUT_VEG_RGB,
                self.tr("Output RGB mask"),
            )
        )

    # -----------------------------------------------------------------
    # Core processing
    # -----------------------------------------------------------------

    def processAlgorithm(
        self,
        parameters,
        context,
        feedback: QgsProcessingFeedback,
    ):

        # -------------------------------------------------------------
        # Validate input layer
        # -------------------------------------------------------------

        layer = self.parameterAsRasterLayer(
            parameters,
            self.INPUT_RASTER,
            context,
        )

        if layer is None:

            feedback.reportError(
                "The input raster layer is missing.",
                fatalError=True,
            )

            return {}

        image_path = layer.source().split("|")[0]

        if not image_path or not os.path.exists(image_path):

            feedback.reportError(
                f"Input raster was not found: {image_path}",
                fatalError=True,
            )

            return {}

        model_path = self.parameterAsString(
            parameters,
            self.MODEL_PKL,
            context,
        )

        prompt_input = self.parameterAsString(
            parameters,
            self.POSITIVE_PROMPT,
            context,
        )

        threshold = self.parameterAsDouble(
            parameters,
            self.THRESHOLD,
            context,
        )

        if not model_path or not os.path.exists(model_path):

            feedback.reportError(
                f"SAM3 model was not found: {model_path}",
                fatalError=True,
            )

            return {}

        if threshold < 0.0 or threshold > 1.0:

            feedback.reportError(
                "The threshold must be between 0 and 1.",
                fatalError=True,
            )

            return {}

        prompts = expand_prompt(prompt_input)

        if not prompts:

            feedback.reportError(
                "At least one text prompt is required.",
                fatalError=True,
            )

            return {}

        feedback.pushInfo(
            f"Prompt terms: {prompts}"
        )

        # -------------------------------------------------------------
        # Load image
        # -------------------------------------------------------------

        geospatial = is_geospatial_tiff(image_path)

        (
            image,
            image_array,
            original_height,
            original_width,
        ) = load_image_preserve_orientation(
            image_path,
            geospatial,
        )

        feedback.pushInfo(
            f"Input size: {original_width} x {original_height}"
        )

        feedback.pushInfo(
            f"Geospatial input: {geospatial}"
        )

        # -------------------------------------------------------------
        # Load model
        # -------------------------------------------------------------

        feedback.pushInfo(
            f"Loading SAM3 model: {model_path}"
        )

        try:

            with open(model_path, "rb") as model_file:
                model = pickle.load(model_file)

        except Exception as error:

            feedback.reportError(
                f"Model loading failed: {str(error)[:300]}",
                fatalError=True,
            )

            return {}

        device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        feedback.pushInfo(
            f"Processing device: {device}"
        )

        model.to(device).eval()

        processor = Sam3Processor(
            model,
            confidence_threshold=threshold,
        )

        _move_obj_to_device(
            processor,
            device,
        )

        try:
            torch.backends.cudnn.benchmark = True
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass

        use_fp16 = device.type == "cuda"

        inference_dtype = (
            torch.float16
            if use_fp16
            else torch.float32
        )

        feedback.pushInfo(
            f"Precision: {'FP16' if use_fp16 else 'FP32'}"
        )

        # -------------------------------------------------------------
        # Collect masks and scores
        # -------------------------------------------------------------

        all_masks = []
        all_scores = []

        with torch.inference_mode():

            state = processor.set_image(image)

            for current_prompt in prompts:

                if feedback.isCanceled():

                    feedback.pushInfo(
                        "Processing cancelled."
                    )

                    return {}

                feedback.pushInfo(
                    f'Evaluating prompt: "{current_prompt}"'
                )

                with torch.autocast(
                    device_type="cuda",
                    dtype=inference_dtype,
                    enabled=use_fp16,
                ):

                    output = processor.set_text_prompt(
                        state=state,
                        prompt=current_prompt,
                    )

                masks = prepare_masks(
                    output.get("masks")
                )

                scores = prepare_scores(
                    output.get("scores")
                )

                if masks is None or masks.shape[0] == 0:

                    feedback.pushInfo(
                        f'Prompt "{current_prompt}": '
                        "no masks detected."
                    )

                    continue

                number_of_prompt_masks = masks.shape[0]

                all_masks.append(masks)

                # Preserve exact correspondence between masks and scores.
                if scores.size == number_of_prompt_masks:

                    all_scores.extend(
                        scores.tolist()
                    )

                else:

                    feedback.pushWarning(
                        f'Prompt "{current_prompt}" returned '
                        f"{number_of_prompt_masks} masks but "
                        f"{scores.size} scores. Missing scores will "
                        "receive the lowest ranking."
                    )

                    aligned_scores = np.full(
                        number_of_prompt_masks,
                        np.nan,
                        dtype=np.float32,
                    )

                    available_scores = min(
                        scores.size,
                        number_of_prompt_masks,
                    )

                    if available_scores > 0:

                        aligned_scores[:available_scores] = (
                            scores[:available_scores]
                        )

                    all_scores.extend(
                        aligned_scores.tolist()
                    )

                feedback.pushInfo(
                    f'Prompt "{current_prompt}": '
                    f"{number_of_prompt_masks} mask(s) detected."
                )

        # -------------------------------------------------------------
        # Initialize output arrays
        # -------------------------------------------------------------

        label_map = np.zeros(
            (original_height, original_width),
            dtype=np.int32,
        )

        union_mask01 = np.zeros(
            (original_height, original_width),
            dtype=np.uint8,
        )

        next_instance_id = 1
        total_masks = 0

        # -------------------------------------------------------------
        # Rank masks and construct outputs
        # -------------------------------------------------------------

        if all_masks:

            combined_masks = np.concatenate(
                all_masks,
                axis=0,
            )

            combined_scores = np.asarray(
                all_scores,
                dtype=np.float32,
            )

            total_masks = combined_masks.shape[0]

            if combined_scores.size == total_masks:

                safe_scores = np.nan_to_num(
                    combined_scores,
                    nan=-np.inf,
                    posinf=-np.inf,
                    neginf=-np.inf,
                )

                # Highest score first.
                ranking = np.argsort(
                    -safe_scores,
                    kind="stable",
                )

                feedback.pushInfo(
                    f"Ranked {total_masks} masks from highest "
                    "to lowest confidence."
                )

            else:

                ranking = np.arange(total_masks)

                feedback.pushWarning(
                    f"Found {total_masks} masks but "
                    f"{combined_scores.size} scores. "
                    "Using the original mask order."
                )

            # ---------------------------------------------------------
            # Process ranked masks
            # ---------------------------------------------------------

            for mask_index in ranking:

                source_mask = combined_masks[mask_index]

                if source_mask.dtype == np.bool_:
                    mask_binary = source_mask.copy()
                else:
                    mask_binary = source_mask > threshold

                # Resize each mask individually when needed.
                if mask_binary.shape != (
                    original_height,
                    original_width,
                ):

                    mask_image = Image.fromarray(
                        mask_binary.astype(np.uint8) * 255,
                        mode="L",
                    )

                    mask_image = mask_image.resize(
                        (
                            original_width,
                            original_height,
                        ),
                        resample=Image.NEAREST,
                    )

                    mask_binary = (
                        np.asarray(mask_image) >= 128
                    )

                mask_binary = mask_binary.astype(bool)

                # Every mask contributes to the binary union.
                union_mask01 |= (
                    mask_binary.astype(np.uint8)
                )

                # Higher-confidence masks have already claimed their
                # overlapping pixels.
                new_pixels = (
                    mask_binary
                    & (label_map == 0)
                )

                new_pixel_count = int(
                    np.count_nonzero(new_pixels)
                )

                if new_pixel_count == 0:

                    feedback.pushInfo(
                        f"Source mask {mask_index} was fully covered "
                        "by higher-ranked masks."
                    )

                    continue

                # Assign consecutive IDs in ranked order.
                label_map[new_pixels] = next_instance_id

                if mask_index < combined_scores.size:
                    score = combined_scores[mask_index]
                else:
                    score = np.nan

                score_text = (
                    f"{score:.4f}"
                    if np.isfinite(score)
                    else "unavailable"
                )

                feedback.pushInfo(
                    f"Instance {next_instance_id}: "
                    f"source mask={mask_index}, "
                    f"score={score_text}, "
                    f"pixels={new_pixel_count}"
                )

                next_instance_id += 1

        else:

            feedback.pushWarning(
                "No masks were detected. Empty outputs will be written."
            )

        # -------------------------------------------------------------
        # Generate final binary and RGB outputs
        # -------------------------------------------------------------

        binary_mask = (
            union_mask01 * 255
        ).astype(np.uint8)

        rgb_mask = (
            image_array
            * union_mask01[..., None]
        ).astype(np.uint8)

        assigned_instances = next_instance_id - 1

        foreground_pixels = int(
            np.count_nonzero(union_mask01)
        )

        feedback.pushInfo(
            f"Total detected masks: {total_masks}"
        )

        feedback.pushInfo(
            f"Assigned instance IDs: {assigned_instances}"
        )

        feedback.pushInfo(
            f"Foreground pixels: {foreground_pixels}"
        )

        # -------------------------------------------------------------
        # Obtain output paths
        # -------------------------------------------------------------

        output_instances = self.parameterAsOutputLayer(
            parameters,
            self.OUTPUT_INSTANCES,
            context,
        )

        output_mask = self.parameterAsOutputLayer(
            parameters,
            self.OUTPUT_MASK,
            context,
        )

        output_rgb = self.parameterAsOutputLayer(
            parameters,
            self.OUTPUT_VEG_RGB,
            context,
        )

        # -------------------------------------------------------------
        # Write outputs
        # -------------------------------------------------------------

        try:

            if geospatial:

                write_instances_tif_strict(
                    image_path,
                    output_instances,
                    label_map,
                )

                write_mask_tif_strict(
                    image_path,
                    output_mask,
                    binary_mask,
                )

                write_rgb_tif_strict(
                    image_path,
                    output_rgb,
                    rgb_mask,
                )

            else:

                write_png_instances(
                    output_instances,
                    label_map,
                )

                write_png_mask(
                    output_mask,
                    binary_mask,
                )

                write_png_rgb(
                    output_rgb,
                    rgb_mask,
                )

        except Exception as error:

            feedback.reportError(
                f"Output writing failed: {str(error)[:300]}",
                fatalError=True,
            )

            return {}

        feedback.pushInfo(
            f"Instance output: {output_instances}"
        )

        feedback.pushInfo(
            f"Binary-mask output: {output_mask}"
        )

        feedback.pushInfo(
            f"RGB-mask output: {output_rgb}"
        )

        feedback.setProgress(100)

        return {
            self.OUTPUT_INSTANCES: output_instances,
            self.OUTPUT_MASK: output_mask,
            self.OUTPUT_VEG_RGB: output_rgb,
        }
