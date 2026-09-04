# -*- coding: utf-8 -*-
"""
QGIS Processing: SAM3 Single Image from .pkl

Outputs
-------
1. Instance raster:
   - 0 = background
   - Positive integers = unique instance labels

2. Binary mask:
   - 0 = background
   - 255 = detected foreground

3. RGB mask:
   - Original RGB values for detected foreground
   - Black background

Processing logic
----------------
- Comma-separated prompt terms are submitted to SAM3 individually.
- Masks and confidence scores from all prompt terms are collected.
- All collected masks are ranked together by confidence score.
- Masks are processed from highest to lowest confidence.
- Overlapping pixels are assigned to the first ranked mask that claims them.
- The binary mask is the logical union of all retained masks.

Output formats
--------------
- GeoTIFF for geospatial inputs.
- PNG for non-geospatial inputs.
- Image orientation is preserved as SAM3 receives it.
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
# Detect whether the input raster has CRS and transform
# ---------------------------------------------------------------------

def is_geospatial_tiff(path):
    """
    Return True when the input raster has a CRS and affine transform.
    """

    import rasterio

    try:
        with rasterio.open(path) as source:
            return (
                source.crs is not None
                and source.transform is not None
            )
    except Exception:
        return False


# ---------------------------------------------------------------------
# Build safe GeoTIFF profile
# ---------------------------------------------------------------------

def _safe_profile_from_src(
    input_path,
    height,
    width,
    count,
    dtype,
):
    """
    Create a clean GeoTIFF profile while preserving CRS and transform.
    """

    import rasterio

    source_profile = {}

    try:
        with rasterio.open(input_path) as source:
            source_profile = source.profile.copy()
    except Exception:
        source_profile = {}

    safe_metadata = {}

    for key in ("transform", "crs"):
        value = source_profile.get(key)

        if value is not None:
            safe_metadata[key] = value

    output_profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": count,
        "dtype": dtype,
        "compress": "lzw",
    }

    if count == 1:
        output_profile["nodata"] = 0

    output_profile.update(safe_metadata)

    return output_profile


# ---------------------------------------------------------------------
# GeoTIFF writers
# ---------------------------------------------------------------------

def write_instances_tif_strict(
    input_path,
    output_path,
    labels_2d_int32,
):
    """Write a single-band Int32 instance-label GeoTIFF."""

    import rasterio

    labels = np.asarray(labels_2d_int32)

    if labels.ndim == 3 and 1 in labels.shape:
        labels = np.squeeze(labels)

    if labels.ndim != 2:
        raise ValueError(
            f"Instance raster must be 2D, received {labels.shape}."
        )

    labels = labels.astype(np.int32)

    height, width = labels.shape

    profile = _safe_profile_from_src(
        input_path=input_path,
        height=height,
        width=width,
        count=1,
        dtype="int32",
    )

    Path(output_path).parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with rasterio.open(
        output_path,
        "w",
        **profile,
    ) as destination:
        destination.write(labels, 1)


def write_mask_tif_strict(
    input_path,
    output_path,
    mask_2d_uint8,
):
    """Write a single-band UInt8 binary-mask GeoTIFF."""

    import rasterio

    mask = np.asarray(mask_2d_uint8)

    if mask.ndim == 3 and 1 in mask.shape:
        mask = np.squeeze(mask)

    if mask.ndim != 2:
        raise ValueError(
            f"Binary mask must be 2D, received {mask.shape}."
        )

    mask = mask.astype(np.uint8)

    height, width = mask.shape

    profile = _safe_profile_from_src(
        input_path=input_path,
        height=height,
        width=width,
        count=1,
        dtype="uint8",
    )

    Path(output_path).parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with rasterio.open(
        output_path,
        "w",
        **profile,
    ) as destination:
        destination.write(mask, 1)


def write_rgb_tif_strict(
    input_path,
    output_path,
    rgb_hwc_uint8,
):
    """
    Write a three-band UInt8 RGB GeoTIFF.

    Foreground pixels retain their original RGB values.
    Background pixels are black.
    """

    import rasterio
    from rasterio.enums import ColorInterp

    rgb_array = np.asarray(rgb_hwc_uint8)

    if (
        rgb_array.ndim != 3
        or rgb_array.shape[2] != 3
    ):
        raise ValueError(
            f"RGB output must have shape H x W x 3, "
            f"received {rgb_array.shape}."
        )

    rgb_array = rgb_array.astype(np.uint8)

    height, width, _ = rgb_array.shape

    profile = _safe_profile_from_src(
        input_path=input_path,
        height=height,
        width=width,
        count=3,
        dtype="uint8",
    )

    # Black is a valid RGB background, not NoData.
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

    rgb_chw = np.transpose(
        rgb_array,
        (2, 0, 1),
    )

    with rasterio.open(
        output_path,
        "w",
        **profile,
    ) as destination:

        destination.write(rgb_chw)

        destination.colorinterp = (
            ColorInterp.red,
            ColorInterp.green,
            ColorInterp.blue,
        )


# ---------------------------------------------------------------------
# PNG writers
# ---------------------------------------------------------------------

def write_png_mask(output_path, mask_uint8_2d):
    """Write the binary mask as an 8-bit PNG."""

    mask = np.asarray(
        mask_uint8_2d,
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


def write_png_instances(output_path, label_map_int32_2d):
    """
    Write instance labels as an 8-bit PNG.

    Values above 255 are clipped. Use GeoTIFF when more than 255
    instance IDs need to be preserved.
    """

    labels = np.asarray(label_map_int32_2d)

    labels_uint8 = np.clip(
        labels,
        0,
        255,
    ).astype(np.uint8)

    Path(output_path).parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    Image.fromarray(
        labels_uint8,
        mode="L",
    ).save(
        output_path,
        format="PNG",
    )


def write_png_rgb(output_path, rgb_uint8_hwc):
    """Write the RGB foreground mask as a PNG."""

    rgb_array = np.asarray(
        rgb_uint8_hwc,
        dtype=np.uint8,
    )

    Path(output_path).parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    Image.fromarray(
        rgb_array,
        mode="RGB",
    ).save(
        output_path,
        format="PNG",
    )


# ---------------------------------------------------------------------
# Load image while preserving the required orientation
# ---------------------------------------------------------------------

def load_image_preserve_orientation(path, geospatial):
    """
    Load image safely.

    Geospatial image:
    - Raw raster orientation is retained.
    - EXIF orientation is not applied.

    Non-geospatial image:
    - EXIF orientation is applied.
    """

    with Image.open(path) as source_image:

        if geospatial:
            image = source_image.convert("RGB")
        else:
            image = ImageOps.exif_transpose(
                source_image
            ).convert("RGB")

        image_array = np.asarray(
            image,
            dtype=np.uint8,
        )

        width, height = image.size

    return image, image_array, height, width


# ---------------------------------------------------------------------
# Move model and processor components to processing device
# ---------------------------------------------------------------------

def _move_obj_to_device(obj, device):
    """Recursively move PyTorch modules and tensors to a device."""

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

            return [
                _move(item)
                for item in value
            ]

        if isinstance(value, tuple):

            return tuple(
                _move(item)
                for item in value
            )

        if isinstance(value, dict):

            return {
                key: _move(item)
                for key, item in value.items()
            }

        return value

    for name, value in vars(obj).items():

        try:
            moved_value = _move(value)

            if moved_value is not value:
                setattr(
                    obj,
                    name,
                    moved_value,
                )

        except Exception:
            pass


# ---------------------------------------------------------------------
# Split comma-separated prompt input
# ---------------------------------------------------------------------

def expand_prompt(prompt):
    """
    Split comma-separated prompt input into individual terms.

    Duplicate terms are removed while preserving the input order.
    A maximum of eight prompt terms is retained.
    """

    if not prompt or not prompt.strip():
        return []

    normalized_prompt = prompt.strip().lower()

    terms = [
        term.strip()
        for term in normalized_prompt.split(",")
        if term.strip()
    ]

    return list(
        dict.fromkeys(terms)
    )[:8]


# ---------------------------------------------------------------------
# Prepare SAM masks
# ---------------------------------------------------------------------

def prepare_masks(masks):
    """
    Convert SAM mask output to a NumPy array with shape [N, H, W].
    """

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
        masks = np.squeeze(
            masks,
            axis=1,
        )

    # [H, W] -> [1, H, W]
    if masks.ndim == 2:
        masks = masks[None, ...]

    if masks.ndim != 3:
        return None

    return masks


# ---------------------------------------------------------------------
# Prepare SAM confidence scores
# ---------------------------------------------------------------------

def prepare_scores(scores):
    """Convert confidence scores to a one-dimensional float32 array."""

    if scores is None:
        return np.array(
            [],
            dtype=np.float32,
        )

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

    def groupId(self):

        return "AgriSAM3"

    def shortHelpString(self):

        return self.tr(
            """
            <h3>SAM3 Single-Image Segmentation</h3>

            <b>Prompt processing</b><br/>
            Comma-separated terms are submitted to SAM3 individually.
            Masks and scores from all terms are then combined.
            The combined masks are ranked from highest to lowest
            confidence before creating the instance map.<br/><br/>

            <b>Outputs</b><br/>
            1. Instance-label raster<br/>
            2. Binary semantic mask<br/>
            3. RGB foreground mask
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
        # Read and validate parameters
        # -------------------------------------------------------------

        input_layer = self.parameterAsRasterLayer(
            parameters,
            self.INPUT_RASTER,
            context,
        )

        if input_layer is None:

            feedback.reportError(
                "The input raster layer is missing.",
                fatalError=True,
            )

            return {}

        image_path = input_layer.source().split("|")[0]

        if not image_path or not os.path.exists(image_path):

            feedback.reportError(
                f"Input image was not found: {image_path}",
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

        feedback.pushInfo(
            "Prompt terms will be submitted to SAM3 individually."
        )

        feedback.pushInfo(
            "Masks from all prompt terms will be combined and "
            "ranked together by confidence."
        )

        # -------------------------------------------------------------
        # Determine input type and load image
        # -------------------------------------------------------------

        geospatial = is_geospatial_tiff(
            image_path
        )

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
            f"Input dimensions: "
            f"{original_width} x {original_height}"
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

            with open(
                model_path,
                "rb",
            ) as model_file:

                model = pickle.load(
                    model_file
                )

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
            f"Precision: "
            f"{'FP16' if use_fp16 else 'FP32'}"
        )

        # -------------------------------------------------------------
        # SAM3 inference
        # -------------------------------------------------------------

        all_masks = []
        all_scores = []

        with torch.inference_mode():

            state = processor.set_image(
                image
            )

            for current_prompt in prompts:

                if feedback.isCanceled():

                    feedback.pushInfo(
                        "Processing was cancelled."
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

                if (
                    masks is None
                    or masks.shape[0] == 0
                ):

                    feedback.pushInfo(
                        f'Prompt "{current_prompt}": '
                        "no masks detected."
                    )

                    continue

                all_masks.append(
                    masks
                )

                if scores.size > 0:

                    all_scores.extend(
                        scores.tolist()
                    )

                feedback.pushInfo(
                    f'Prompt "{current_prompt}": '
                    f"{masks.shape[0]} mask(s) detected "
                    f"and {scores.size} score(s) returned."
                )

        # -------------------------------------------------------------
        # Initialize output arrays
        # -------------------------------------------------------------

        label_map = np.zeros(
            (
                original_height,
                original_width,
            ),
            dtype=np.int32,
        )

        union_mask01 = np.zeros(
            (
                original_height,
                original_width,
            ),
            dtype=np.uint8,
        )

        total_masks = 0
        mean_score = float("nan")

        # -------------------------------------------------------------
        # Build confidence-ranked instance map
        # -------------------------------------------------------------

        if all_masks:

            masks = np.concatenate(
                all_masks,
                axis=0,
            )

            (
                total_masks,
                mask_height,
                mask_width,
            ) = masks.shape

            scores_array = np.asarray(
                all_scores,
                dtype=np.float32,
            )

            finite_scores = scores_array[
                np.isfinite(scores_array)
            ]

            if finite_scores.size > 0:

                mean_score = float(
                    np.mean(finite_scores)
                )

            resize_needed = (
                mask_height != original_height
                or mask_width != original_width
            )

            # Match the batch algorithm:
            # use the first N scores if at least N scores are available.
            if scores_array.size >= total_masks:

                order = np.argsort(
                    scores_array[:total_masks]
                )[::-1]

                feedback.pushInfo(
                    f"Ranked {total_masks} masks from highest "
                    "to lowest confidence."
                )

            else:

                order = np.arange(
                    total_masks
                )

                feedback.pushWarning(
                    f"Found {total_masks} masks but only "
                    f"{scores_array.size} scores. "
                    "The original mask order will be used."
                )

            # ---------------------------------------------------------
            # Process masks from highest to lowest confidence
            # ---------------------------------------------------------

            for instance_index in order:

                numeric_mask = (
                    masks[instance_index] > threshold
                ).astype(np.uint8)

                if resize_needed:

                    mask_image = Image.fromarray(
                        numeric_mask * 255,
                        mode="L",
                    )

                    resized_mask = np.asarray(
                        mask_image.resize(
                            (
                                original_width,
                                original_height,
                            ),
                            resample=Image.NEAREST,
                        )
                    )

                    binary_mask = (
                        resized_mask >= 128
                    )

                else:

                    binary_mask = (
                        numeric_mask == 1
                    )

                # Add all accepted mask pixels to the binary union.
                union_mask01 |= (
                    binary_mask.astype(np.uint8)
                )

                # Only assign previously unlabeled pixels.
                # Because masks are confidence-ranked, overlapping
                # pixels are retained by the higher-ranked mask.
                new_pixels = (
                    binary_mask
                    & (label_map == 0)
                )

                if np.any(new_pixels):

                    # This matches the batch code exactly.
                    # The instance ID corresponds to the original
                    # concatenated mask index plus one.
                    label_map[new_pixels] = (
                        int(instance_index) + 1
                    )

        else:

            feedback.pushWarning(
                "No masks were detected. Empty outputs will be written."
            )

        # -------------------------------------------------------------
        # Generate binary and RGB outputs
        # -------------------------------------------------------------

        union_uint8 = (
            union_mask01 * 255
        ).astype(np.uint8)

        rgb_mask = (
            image_array
            * union_mask01[..., None]
        ).astype(np.uint8)

        foreground_pixels = int(
            np.count_nonzero(
                union_mask01
            )
        )

        unique_instances = np.unique(
            label_map[label_map > 0]
        )

        feedback.pushInfo(
            f"Total masks: {total_masks}"
        )

        feedback.pushInfo(
            f"Instance labels containing pixels: "
            f"{unique_instances.size}"
        )

        feedback.pushInfo(
            f"Foreground pixels: {foreground_pixels}"
        )

        feedback.pushInfo(
            f"Mean confidence score: "
            f"{round(mean_score, 4) if np.isfinite(mean_score) else 'nan'}"
        )

        # -------------------------------------------------------------
        # Read output paths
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
        # Write output files
        # -------------------------------------------------------------

        try:

            if geospatial:

                write_instances_tif_strict(
                    input_path=image_path,
                    output_path=output_instances,
                    labels_2d_int32=label_map,
                )

                write_mask_tif_strict(
                    input_path=image_path,
                    output_path=output_mask,
                    mask_2d_uint8=union_uint8,
                )

                write_rgb_tif_strict(
                    input_path=image_path,
                    output_path=output_rgb,
                    rgb_hwc_uint8=rgb_mask,
                )

            else:

                write_png_instances(
                    output_path=output_instances,
                    label_map_int32_2d=label_map,
                )

                write_png_mask(
                    output_path=output_mask,
                    mask_uint8_2d=union_uint8,
                )

                write_png_rgb(
                    output_path=output_rgb,
                    rgb_uint8_hwc=rgb_mask,
                )

        except Exception as error:

            feedback.reportError(
                f"Output writing failed: {str(error)[:300]}",
                fatalError=True,
            )

            return {}

        feedback.pushInfo(
            f"Instance raster written: {output_instances}"
        )

        feedback.pushInfo(
            f"Binary mask written: {output_mask}"
        )

        feedback.pushInfo(
            f"RGB mask written: {output_rgb}"
        )

        feedback.setProgress(100)

        return {
            self.OUTPUT_INSTANCES: output_instances,
            self.OUTPUT_MASK: output_mask,
            self.OUTPUT_VEG_RGB: output_rgb,
        }
