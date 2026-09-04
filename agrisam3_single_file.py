# -*- coding: utf-8 -*-
"""
QGIS Processing: SAM3 Single Image from .pkl

Outputs
-------
1. Instance-label raster:
   - 0 = background
   - 1...N = unique instance identifiers

2. Binary semantic mask:
   - 0 = background
   - 255 = detected foreground

3. RGB masked image:
   - Original RGB values for detected foreground
   - Black background

Prompt processing
-----------------
- Comma-separated prompt terms are evaluated individually.
- Masks are ranked by confidence only within each prompt.
- Confidence scores are not compared across different prompts.
- Prompt groups are added to the instance map in the entered order.
- All predicted masks contribute to the binary semantic union.

Output formats
--------------
- GeoTIFF for geospatial input rasters.
- PNG for non-geospatial input images.
- Image orientation is preserved as SAM 3 receives it.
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
# Detect whether input has valid geospatial metadata
# ---------------------------------------------------------------------

def is_geospatial_tiff(path):
    """
    Return True when the raster has both a CRS and an affine transform.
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
# Build a safe GeoTIFF output profile
# ---------------------------------------------------------------------

def _safe_profile_from_src(
    input_path,
    height,
    width,
    count,
    dtype,
):
    """
    Construct a clean GeoTIFF profile while preserving CRS and transform.
    """

    import rasterio

    source_profile = {}

    try:
        with rasterio.open(input_path) as source:
            source_profile = source.profile.copy()
    except Exception:
        source_profile = {}

    safe_geospatial_properties = {}

    for key in ("transform", "crs"):
        value = source_profile.get(key)

        if value is not None:
            safe_geospatial_properties[key] = value

    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": count,
        "dtype": dtype,
        "compress": "lzw",
    }

    if count == 1:
        profile["nodata"] = 0

    profile.update(safe_geospatial_properties)

    return profile


# ---------------------------------------------------------------------
# GeoTIFF writers
# ---------------------------------------------------------------------

def write_instances_tif_strict(
    input_path,
    output_path,
    labels,
):
    """Write a single-band Int32 instance-label GeoTIFF."""

    import rasterio

    labels = np.asarray(
        labels,
        dtype=np.int32,
    )

    if labels.ndim != 2:
        raise ValueError(
            f"Instance raster must be two-dimensional; "
            f"received shape {labels.shape}."
        )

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
    mask,
):
    """Write a single-band UInt8 binary-mask GeoTIFF."""

    import rasterio

    mask = np.asarray(
        mask,
        dtype=np.uint8,
    )

    if mask.ndim != 2:
        raise ValueError(
            f"Binary mask must be two-dimensional; "
            f"received shape {mask.shape}."
        )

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
    rgb_array,
):
    """
    Write a three-band UInt8 RGB GeoTIFF.

    Foreground retains its original RGB values.
    Background is written as black.
    """

    import rasterio
    from rasterio.enums import ColorInterp

    rgb_array = np.asarray(
        rgb_array,
        dtype=np.uint8,
    )

    if (
        rgb_array.ndim != 3
        or rgb_array.shape[2] != 3
    ):
        raise ValueError(
            f"RGB raster must have shape H x W x 3; "
            f"received shape {rgb_array.shape}."
        )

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

def write_png_mask(output_path, mask):
    """Write an 8-bit binary PNG."""

    mask = np.asarray(
        mask,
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


def write_png_instances(output_path, labels):
    """
    Write an instance-label PNG.

    Important: PNG output is limited to labels 0-255.
    GeoTIFF should be used when more than 255 instances are expected.
    """

    labels = np.asarray(labels)

    if labels.max(initial=0) > 255:
        raise ValueError(
            "The instance map contains more than 255 labels. "
            "Use GeoTIFF output to preserve all instance IDs."
        )

    labels_uint8 = labels.astype(np.uint8)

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


def write_png_rgb(output_path, rgb_array):
    """Write an 8-bit RGB PNG."""

    rgb_array = np.asarray(
        rgb_array,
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
# Image loading and orientation
# ---------------------------------------------------------------------

def load_image_preserve_orientation(
    path,
    geospatial,
):
    """
    Load the image using the same orientation provided to SAM 3.

    Geospatial rasters:
    - Raw raster orientation is retained.
    - EXIF orientation is not applied.

    Non-geospatial images:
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
# Move processor objects to the processing device
# ---------------------------------------------------------------------

def _move_obj_to_device(obj, device):
    """Recursively move modules and tensors to a processing device."""

    visited = set()

    def _move(value):
        if id(value) in visited:
            return value

        visited.add(id(value))

        if isinstance(value, nn.Module):
            try:
                return value.to(device)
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
# Parse comma-separated prompts
# ---------------------------------------------------------------------

def expand_prompt(prompt):
    """
    Split comma-separated prompt input into individual terms.

    Duplicate terms are removed while preserving their entered order.
    A maximum of eight prompt terms is retained.
    """

    if not prompt or not prompt.strip():
        return []

    terms = [
        term.strip().lower()
        for term in prompt.split(",")
        if term.strip()
    ]

    return list(
        dict.fromkeys(terms)
    )[:8]


# ---------------------------------------------------------------------
# Normalize SAM 3 mask output
# ---------------------------------------------------------------------

def prepare_masks(masks):
    """
    Convert SAM 3 masks to a NumPy array with shape [N, H, W].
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
# Normalize confidence-score output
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


# ---------------------------------------------------------------------
# Convert one predicted mask to the original image dimensions
# ---------------------------------------------------------------------

def prepare_binary_mask(
    mask,
    threshold,
    target_height,
    target_width,
):
    """
    Convert a returned mask to a Boolean array.

    Boolean masks are used directly.
    Numeric masks are thresholded.
    """

    mask_array = np.asarray(mask)

    if mask_array.dtype == np.bool_:
        binary_mask = mask_array.copy()
    else:
        binary_mask = mask_array > threshold

    if binary_mask.shape != (
        target_height,
        target_width,
    ):
        mask_image = Image.fromarray(
            binary_mask.astype(np.uint8) * 255,
            mode="L",
        )

        resized_image = mask_image.resize(
            (target_width, target_height),
            resample=Image.NEAREST,
        )

        binary_mask = (
            np.asarray(resized_image) >= 128
        )

    return binary_mask.astype(bool)


# ---------------------------------------------------------------------
# Rank masks within one prompt
# ---------------------------------------------------------------------

def confidence_order(
    masks,
    scores,
    prompt,
    feedback,
):
    """
    Rank masks from highest to lowest confidence within one prompt.

    If the number of scores does not match the number of masks,
    the returned mask order is used.
    """

    number_of_masks = masks.shape[0]

    scores_array = np.asarray(
        scores,
        dtype=np.float32,
    )

    if scores_array.size == number_of_masks:
        safe_scores = np.nan_to_num(
            scores_array,
            nan=-np.inf,
            posinf=-np.inf,
            neginf=-np.inf,
        )

        order = np.argsort(
            -safe_scores,
            kind="stable",
        )

        feedback.pushInfo(
            f'Prompt "{prompt}": ranked '
            f"{number_of_masks} masks by confidence."
        )

        return order

    feedback.pushWarning(
        f'Prompt "{prompt}": received '
        f"{number_of_masks} masks but "
        f"{scores_array.size} scores. "
        "The original mask order will be used."
    )

    return np.arange(number_of_masks)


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
            <h3>SAM 3 Single-Image Segmentation</h3>

            <b>Prompt processing</b><br/>
            Comma-separated terms are evaluated individually.
            Candidate masks are ranked by confidence only within
            each prompt. Confidence scores are not compared across
            different prompt terms.<br/><br/>

            <b>Outputs</b><br/>
            1. Instance-label raster<br/>
            2. Binary semantic mask<br/>
            3. RGB foreground mask
            """
        )

    # -----------------------------------------------------------------
    # Processing parameters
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
                self.tr("Pickled SAM 3 model (.pkl)"),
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

        img_path = layer.source().split("|")[0]

        if not os.path.exists(img_path):
            feedback.reportError(
                f"Input image was not found: {img_path}",
                fatalError=True,
            )
            return {}

        model_pkl = self.parameterAsString(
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

        if not model_pkl or not os.path.exists(model_pkl):
            feedback.reportError(
                f"SAM 3 model was not found: {model_pkl}",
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
            "Prompts will be evaluated individually."
        )

        feedback.pushInfo(
            "Masks will be confidence-ranked within each prompt."
        )

        feedback.pushInfo(
            "Confidence scores will not be compared across prompts."
        )

        # -------------------------------------------------------------
        # Load image
        # -------------------------------------------------------------

        geospatial = is_geospatial_tiff(img_path)

        image, image_np, original_height, original_width = (
            load_image_preserve_orientation(
                img_path,
                geospatial,
            )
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
            f"Loading SAM 3 model: {model_pkl}"
        )

        try:
            with open(model_pkl, "rb") as model_file:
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

        # Store masks and scores separately for each prompt.
        prompt_results = []

        # -------------------------------------------------------------
        # SAM 3 inference
        # -------------------------------------------------------------

        with torch.inference_mode():

            state = processor.set_image(image)

            for current_prompt in prompts:

                if feedback.isCanceled():
                    feedback.pushInfo(
                        "Processing was cancelled."
                    )
                    return {}

                feedback.pushInfo(
                    f'Evaluating prompt: "{current_prompt}"'
                )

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
                        f'No masks were detected for '
                        f'"{current_prompt}".'
                    )
                    continue

                prompt_results.append(
                    {
                        "prompt": current_prompt,
                        "masks": masks,
                        "scores": scores,
                    }
                )

                feedback.pushInfo(
                    f'Prompt "{current_prompt}": '
                    f"{masks.shape[0]} mask(s) detected."
                )

        # -------------------------------------------------------------
        # Initialize output arrays
        # -------------------------------------------------------------

        label_map = np.zeros(
            (original_height, original_width),
            dtype=np.int32,
        )

        union_binary = np.zeros(
            (original_height, original_width),
            dtype=np.uint8,
        )

        next_instance_id = 1
        total_detected_masks = 0

        # -------------------------------------------------------------
        # Process prompt groups individually
        # -------------------------------------------------------------

        for prompt_result in prompt_results:

            current_prompt = prompt_result["prompt"]
            prompt_masks = prompt_result["masks"]
            prompt_scores = prompt_result["scores"]

            number_of_masks = prompt_masks.shape[0]

            total_detected_masks += number_of_masks

            # Rank masks only within the current prompt.
            order = confidence_order(
                masks=prompt_masks,
                scores=prompt_scores,
                prompt=current_prompt,
                feedback=feedback,
            )

            # Process masks from highest to lowest confidence.
            for mask_index in order:

                mask_binary = prepare_binary_mask(
                    mask=prompt_masks[mask_index],
                    threshold=threshold,
                    target_height=original_height,
                    target_width=original_width,
                )

                # All accepted masks contribute to the semantic union.
                union_binary |= mask_binary.astype(np.uint8)

                # Assign only currently unlabeled pixels.
                #
                # Within this prompt, the masks are processed from
                # highest to lowest confidence. Therefore, the
                # higher-confidence mask receives overlapping pixels.
                #
                # Across different prompts, groups are processed in
                # the order entered by the user. Existing labels are
                # not overwritten by subsequent prompts.
                new_pixels = (
                    mask_binary
                    & (label_map == 0)
                )

                if np.any(new_pixels):
                    label_map[new_pixels] = next_instance_id

                    feedback.pushInfo(
                        f'Prompt "{current_prompt}": '
                        f"assigned instance ID "
                        f"{next_instance_id}."
                    )

                    next_instance_id += 1

        # -------------------------------------------------------------
        # Create binary and RGB output arrays
        # -------------------------------------------------------------

        binary_mask_uint8 = (
            union_binary.astype(np.uint8) * 255
        )

        rgb_mask = (
            image_np
            * union_binary[..., None]
        ).astype(np.uint8)

        foreground_pixels = int(
            np.count_nonzero(union_binary)
        )

        assigned_instances = next_instance_id - 1

        feedback.pushInfo(
            f"Total returned masks: {total_detected_masks}"
        )

        feedback.pushInfo(
            f"Assigned instances: {assigned_instances}"
        )

        feedback.pushInfo(
            f"Foreground pixels: {foreground_pixels}"
        )

        if not prompt_results:
            feedback.pushWarning(
                "No detections were returned for any prompt. "
                "Empty outputs will be written."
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
        # Write outputs
        # -------------------------------------------------------------

        try:
            if geospatial:

                write_instances_tif_strict(
                    input_path=img_path,
                    output_path=output_instances,
                    labels=label_map,
                )

                write_mask_tif_strict(
                    input_path=img_path,
                    output_path=output_mask,
                    mask=binary_mask_uint8,
                )

                write_rgb_tif_strict(
                    input_path=img_path,
                    output_path=output_rgb,
                    rgb_array=rgb_mask,
                )

            else:

                write_png_instances(
                    output_path=output_instances,
                    labels=label_map,
                )

                write_png_mask(
                    output_path=output_mask,
                    mask=binary_mask_uint8,
                )

                write_png_rgb(
                    output_path=output_rgb,
                    rgb_array=rgb_mask,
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
