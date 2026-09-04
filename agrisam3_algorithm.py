# -*- coding: utf-8 -*-
"""
QGIS Processing: SAM 3 Polygon Segmentation

Outputs
-------
1. Binary mask:
   0 = background
   1 = detected foreground

2. Instance raster:
   0 = background
   1...N = unique instance identifiers

3. RGB masked raster:
   Original values from the first three raster bands where binary mask = 1
   NaN where binary mask = 0
   Output data type = float32

4. CSV summary:
   Per-polygon detection statistics

Prompt processing
-----------------
- Comma-separated prompt terms are evaluated individually.
- Masks are ranked by confidence only within the same prompt.
- Confidence scores are not compared across different prompts.
- All accepted masks contribute to the binary union.
- Prompt groups are added to the instance raster in the entered order.
"""

import csv
import os
import pickle

import numpy as np
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

import rasterio
from rasterio.enums import ColorInterp
from rasterio.windows import Window

import torch
import torch.nn as nn

from qgis.PyQt.QtCore import QCoreApplication
from qgis.PyQt.QtGui import QIcon
from qgis.core import (
    QgsFeatureRequest,
    QgsProcessingAlgorithm,
    QgsProcessingFeedback,
    QgsProcessingParameterBoolean,
    QgsProcessingParameterFile,
    QgsProcessingParameterFileDestination,
    QgsProcessingParameterNumber,
    QgsProcessingParameterRasterDestination,
    QgsProcessingParameterRasterLayer,
    QgsProcessingParameterString,
    QgsProcessingParameterVectorLayer,
)

try:
    import sam3
    from sam3.model.sam3_image_processor import Sam3Processor
except ImportError:
    sam3 = None
    Sam3Processor = None


# =====================================================================
# Helper functions
# =====================================================================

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
                        setattr(value, name, child.to(device))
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
            moved_value = _move(value)

            if moved_value is not value:
                setattr(obj, name, moved_value)

        except Exception:
            pass


def _prepare_masks(masks):
    """
    Convert SAM 3 mask output to a NumPy array with shape [N, H, W].
    """

    if masks is None:
        return None

    if torch.is_tensor(masks):
        masks = masks.detach().cpu().numpy()
    else:
        masks = np.asarray(masks)

    # [N, 1, H, W] -> [N, H, W]
    if masks.ndim == 4 and masks.shape[1] == 1:
        masks = np.squeeze(masks, axis=1)

    # [H, W] -> [1, H, W]
    if masks.ndim == 2:
        masks = masks[None, ...]

    if masks.ndim != 3:
        return None

    return masks


def _prepare_scores(scores):
    """Convert confidence scores to a one-dimensional float32 array."""

    if scores is None:
        return np.array([], dtype=np.float32)

    if torch.is_tensor(scores):
        scores = scores.detach().cpu().numpy()

    return np.ravel(
        np.asarray(scores, dtype=np.float32)
    )


def _make_binary_mask(mask, threshold, target_height, target_width):
    """
    Convert one predicted mask to a Boolean mask.

    Boolean masks are used directly. Numeric masks are thresholded.
    Masks are resized using nearest-neighbor interpolation if needed.
    """

    mask_array = np.asarray(mask)

    if mask_array.dtype == np.bool_:
        mask_binary = mask_array.copy()
    else:
        mask_binary = mask_array > threshold

    if mask_binary.shape != (target_height, target_width):
        mask_image = Image.fromarray(
            mask_binary.astype(np.uint8) * 255,
            mode="L",
        )

        mask_image = mask_image.resize(
            (target_width, target_height),
            resample=Image.NEAREST,
        )

        mask_binary = np.asarray(mask_image) >= 128

    return mask_binary.astype(bool)


def _confidence_order(
    masks,
    scores,
    prompt,
    polygon_id,
    feedback,
):
    """
    Rank masks from highest to lowest confidence within one prompt.

    If there is not exactly one score per mask, the original mask
    order is used.
    """

    mask_count = masks.shape[0]
    scores_array = np.asarray(scores, dtype=np.float32)

    if scores_array.size == mask_count:
        safe_scores = np.nan_to_num(
            scores_array,
            nan=-np.inf,
            posinf=-np.inf,
            neginf=-np.inf,
        )

        # Stable descending order
        return np.argsort(
            -safe_scores,
            kind="stable",
        )

    feedback.pushWarning(
        f'Polygon {polygon_id}, prompt "{prompt}": '
        f"{mask_count} masks and {scores_array.size} scores were returned. "
        "The original mask order will be used."
    )

    return np.arange(mask_count)


def _clean_profile(profile):
    """Remove inherited raster options that may conflict with outputs."""

    cleaned = profile.copy()

    for key in (
        "photometric",
        "compress",
        "interleave",
        "tiled",
        "blockxsize",
        "blockysize",
        "nodata",
        "count",
        "dtype",
    ):
        cleaned.pop(key, None)

    return cleaned


# =====================================================================
# QGIS Processing Algorithm
# =====================================================================

class SAM3PolygonPositiveOnly(QgsProcessingAlgorithm):

    INPUT_RASTER = "INPUT_RASTER"
    INPUT_POLY = "INPUT_POLY"
    ONLY_SELECTED = "ONLY_SELECTED"

    MODEL_PKL = "MODEL_PKL"
    POSITIVE_PROMPT = "POSITIVE_PROMPT"
    THRESHOLD = "THRESHOLD"

    OUTPUT_MASK = "OUTPUT_MASK"
    OUTPUT_INSTANCES = "OUTPUT_INSTANCES"
    OUTPUT_RGB_MASK = "OUTPUT_RGB_MASK"
    OUTPUT_CSV = "OUTPUT_CSV"

    def tr(self, text):
        return QCoreApplication.translate(
            "SAM3PolygonPositiveOnly",
            text,
        )

    def createInstance(self):
        return SAM3PolygonPositiveOnly()

    def name(self):
        return "sam3_polygon_positive_only"

    def displayName(self):
        return (
            "SAM3 (PlotSeg) - Instances, Binary Mask, "
            "RGB Mask and CSV"
        )

    def group(self):
        return "AgriSAM3"

    def groupId(self):
        return "AgriSAM3"

    def icon(self):
        icon_path = os.path.join(
            os.path.dirname(__file__),
            "Logo_AgriSam3.jpg",
        )

        if os.path.exists(icon_path):
            return QIcon(icon_path)

        return super().icon()

    def shortHelpString(self):
        return """
        <h3>AgriSAM3 Plot-Level Segmentation</h3>

        <b>Prompt processing</b><br/>
        Comma-separated terms are evaluated individually.
        Masks are ranked by confidence only within the same prompt.
        Scores are not compared across different prompts.<br/><br/>

        <b>Outputs</b><br/>
        1. Binary mask with values 0 and 1<br/>
        2. Int32 instance-label raster<br/>
        3. Float32 three-band RGB raster with NaN background<br/>
        4. Per-polygon CSV summary
        """

    def initAlgorithm(self, config=None):

        self.addParameter(
            QgsProcessingParameterRasterLayer(
                self.INPUT_RASTER,
                self.tr("Input RGB raster"),
            )
        )

        self.addParameter(
            QgsProcessingParameterVectorLayer(
                self.INPUT_POLY,
                self.tr("Plot polygons"),
            )
        )

        self.addParameter(
            QgsProcessingParameterBoolean(
                self.ONLY_SELECTED,
                self.tr("Use only selected polygons"),
                defaultValue=False,
            )
        )

        self.addParameter(
            QgsProcessingParameterFile(
                self.MODEL_PKL,
                self.tr("SAM 3 model (.pkl)"),
                behavior=QgsProcessingParameterFile.File,
            )
        )

        self.addParameter(
            QgsProcessingParameterString(
                self.POSITIVE_PROMPT,
                self.tr("Text prompts"),
                defaultValue="plants,leaves",
            )
        )

        self.addParameter(
            QgsProcessingParameterNumber(
                self.THRESHOLD,
                self.tr("Confidence and mask threshold"),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=0.3,
                minValue=0.0,
                maxValue=1.0,
            )
        )

        self.addParameter(
            QgsProcessingParameterRasterDestination(
                self.OUTPUT_MASK,
                self.tr("Binary mask raster (0/1)"),
            )
        )

        self.addParameter(
            QgsProcessingParameterRasterDestination(
                self.OUTPUT_INSTANCES,
                self.tr("Instance-label raster"),
            )
        )

        self.addParameter(
            QgsProcessingParameterRasterDestination(
                self.OUTPUT_RGB_MASK,
                self.tr("RGB masked raster"),
            )
        )

        self.addParameter(
            QgsProcessingParameterFileDestination(
                self.OUTPUT_CSV,
                self.tr("Summary CSV file"),
                fileFilter="CSV files (*.csv)",
            )
        )

    def processAlgorithm(
        self,
        parameters,
        context,
        feedback: QgsProcessingFeedback,
    ):

        if sam3 is None or Sam3Processor is None:
            feedback.reportError(
                "The sam3 package is unavailable in the QGIS "
                "Python environment.",
                fatalError=True,
            )
            return {}

        # -------------------------------------------------------------
        # Read processing parameters
        # -------------------------------------------------------------

        input_raster = self.parameterAsRasterLayer(
            parameters,
            self.INPUT_RASTER,
            context,
        )

        poly_layer = self.parameterAsVectorLayer(
            parameters,
            self.INPUT_POLY,
            context,
        )

        only_selected = self.parameterAsBool(
            parameters,
            self.ONLY_SELECTED,
            context,
        )

        model_pkl = self.parameterAsString(
            parameters,
            self.MODEL_PKL,
            context,
        )

        positive_prompt = self.parameterAsString(
            parameters,
            self.POSITIVE_PROMPT,
            context,
        )

        threshold = self.parameterAsDouble(
            parameters,
            self.THRESHOLD,
            context,
        )

        out_mask = self.parameterAsOutputLayer(
            parameters,
            self.OUTPUT_MASK,
            context,
        )

        out_instances = self.parameterAsOutputLayer(
            parameters,
            self.OUTPUT_INSTANCES,
            context,
        )

        out_rgb_mask = self.parameterAsOutputLayer(
            parameters,
            self.OUTPUT_RGB_MASK,
            context,
        )

        out_csv = self.parameterAsFileOutput(
            parameters,
            self.OUTPUT_CSV,
            context,
        )

        # -------------------------------------------------------------
        # Validate inputs
        # -------------------------------------------------------------

        if input_raster is None:
            feedback.reportError(
                "The input raster is missing.",
                fatalError=True,
            )
            return {}

        if poly_layer is None:
            feedback.reportError(
                "The polygon layer is missing.",
                fatalError=True,
            )
            return {}

        if not model_pkl or not os.path.exists(model_pkl):
            feedback.reportError(
                f"Model file was not found: {model_pkl}",
                fatalError=True,
            )
            return {}

        if threshold < 0.0 or threshold > 1.0:
            feedback.reportError(
                "The threshold must be between 0 and 1.",
                fatalError=True,
            )
            return {}

        # Split comma-separated input into individual prompt terms.
        positive_prompts = [
            prompt.strip()
            for prompt in positive_prompt.split(",")
            if prompt.strip()
        ]

        # Remove duplicates while preserving input order.
        positive_prompts = list(
            dict.fromkeys(positive_prompts)
        )

        if not positive_prompts:
            feedback.reportError(
                "At least one text prompt is required.",
                fatalError=True,
            )
            return {}

        feedback.pushInfo(
            f"Positive prompts: {positive_prompts}"
        )

        feedback.pushInfo(
            "Prompts will be submitted to SAM 3 individually."
        )

        feedback.pushInfo(
            "Masks will be ranked by confidence within each prompt."
        )

        feedback.pushInfo(
            "Confidence scores will not be compared across prompts."
        )

        if out_csv:
            csv_directory = os.path.dirname(out_csv)

            if csv_directory:
                os.makedirs(
                    csv_directory,
                    exist_ok=True,
                )

        # -------------------------------------------------------------
        # Load SAM 3 model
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
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        feedback.pushInfo(
            f"Using device: {device}"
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
        # Select polygons
        # -------------------------------------------------------------

        if only_selected:
            selected_ids = poly_layer.selectedFeatureIds()

            if not selected_ids:
                feedback.reportError(
                    "No polygons are selected.",
                    fatalError=True,
                )
                return {}

            request = QgsFeatureRequest().setFilterFids(
                selected_ids
            )

            feats_iter = poly_layer.getFeatures(
                request
            )

            total_feats = len(selected_ids)

            feedback.pushInfo(
                f"Processing {total_feats} selected polygons."
            )

        else:
            feats_iter = poly_layer.getFeatures()
            total_feats = poly_layer.featureCount()

            feedback.pushInfo(
                f"Processing {total_feats} polygons."
            )

        results = []

        stats = {
            "total": 0,
            "success": 0,
            "zero_masks": 0,
            "total_masks": 0,
        }

        raster_path = input_raster.source().split("|")[0]

        # -------------------------------------------------------------
        # Open source raster
        # -------------------------------------------------------------

        with rasterio.open(raster_path) as src:

            width = src.width
            height = src.height
            profile = src.profile.copy()
            transform = src.transform

            global_mask = np.zeros(
                (height, width),
                dtype=np.float32,
            )

            global_instances = np.zeros(
                (height, width),
                dtype=np.int32,
            )

            next_instance_id = 1

            # ---------------------------------------------------------
            # Process polygons
            # ---------------------------------------------------------

            for idx, feat in enumerate(feats_iter):

                if feedback.isCanceled():
                    feedback.pushInfo(
                        "Processing cancelled by the user."
                    )
                    break

                if total_feats > 0:
                    feedback.setProgress(
                        int((idx / total_feats) * 100)
                    )

                feat_id = feat.id()
                stats["total"] += 1

                try:
                    geom = feat.geometry()

                    if geom is None or geom.isEmpty():
                        feedback.pushWarning(
                            f"Skipped polygon {feat_id}: "
                            "empty geometry."
                        )
                        continue

                    bbox = geom.boundingBox()

                    col_min_f, row_min_f = (
                        ~transform
                        * (
                            bbox.xMinimum(),
                            bbox.yMaximum(),
                        )
                    )

                    col_max_f, row_max_f = (
                        ~transform
                        * (
                            bbox.xMaximum(),
                            bbox.yMinimum(),
                        )
                    )

                    col_min = max(
                        0,
                        int(np.floor(col_min_f)),
                    )

                    row_min = max(
                        0,
                        int(np.floor(row_min_f)),
                    )

                    col_max = min(
                        width,
                        int(np.ceil(col_max_f)),
                    )

                    row_max = min(
                        height,
                        int(np.ceil(row_max_f)),
                    )

                    tile_width = col_max - col_min
                    tile_height = row_max - row_min

                    if tile_width <= 0 or tile_height <= 0:
                        feedback.pushWarning(
                            f"Skipped polygon {feat_id}: "
                            "invalid bounding box."
                        )
                        continue

                    feedback.pushInfo(
                        f"Polygon {idx + 1}/{total_feats} "
                        f"(ID: {feat_id}), "
                        f"tile: {tile_width} x {tile_height}"
                    )

                    window = Window(
                        col_min,
                        row_min,
                        tile_width,
                        tile_height,
                    )

                    tile_data = src.read(
                        window=window,
                        boundless=True,
                        fill_value=0,
                    )

                    # -------------------------------------------------
                    # Convert tile to RGB for SAM 3
                    # -------------------------------------------------

                    if tile_data.shape[0] >= 3:
                        rgb = np.clip(
                            tile_data[:3],
                            0,
                            255,
                        ).astype(np.uint8)

                    elif tile_data.shape[0] == 1:
                        one_band = np.clip(
                            tile_data[0:1],
                            0,
                            255,
                        ).astype(np.uint8)

                        rgb = np.repeat(
                            one_band,
                            3,
                            axis=0,
                        )

                    else:
                        feedback.pushWarning(
                            f"Polygon {feat_id}: "
                            "no readable raster bands."
                        )
                        continue

                    rgb_tile = np.transpose(
                        rgb,
                        (1, 2, 0),
                    )

                    tile_image = Image.fromarray(
                        rgb_tile,
                        mode="RGB",
                    )

                    # Store masks and scores separately by prompt.
                    prompt_results = []

                    # -------------------------------------------------
                    # SAM 3 inference
                    # -------------------------------------------------

                    with torch.inference_mode():

                        state = processor.set_image(
                            tile_image
                        )

                        for prompt in positive_prompts:

                            if feedback.isCanceled():
                                raise KeyboardInterrupt

                            feedback.pushInfo(
                                f'  Prompt: "{prompt}"'
                            )

                            with torch.autocast(
                                device_type="cuda",
                                dtype=inference_dtype,
                                enabled=use_fp16,
                            ):
                                output = (
                                    processor.set_text_prompt(
                                        state=state,
                                        prompt=prompt,
                                    )
                                )

                            masks = _prepare_masks(
                                output.get("masks")
                            )

                            scores = _prepare_scores(
                                output.get("scores")
                            )

                            if (
                                masks is None
                                or masks.shape[0] == 0
                            ):
                                feedback.pushInfo(
                                    "    No masks detected."
                                )
                                continue

                            prompt_results.append(
                                {
                                    "prompt": prompt,
                                    "masks": masks,
                                    "scores": scores,
                                }
                            )

                            feedback.pushInfo(
                                f"    Detected "
                                f"{masks.shape[0]} mask(s)."
                            )

                    # -------------------------------------------------
                    # No detections for this polygon
                    # -------------------------------------------------

                    if not prompt_results:
                        stats["zero_masks"] += 1

                        results.append(
                            {
                                "polygon": feat_id,
                                "pos_masks": 0,
                                "score": "none",
                            }
                        )

                        continue

                    row_slice = slice(
                        row_min,
                        row_max,
                    )

                    col_slice = slice(
                        col_min,
                        col_max,
                    )

                    tile_instance_target = global_instances[
                        row_slice,
                        col_slice,
                    ]

                    tile_union = np.zeros(
                        (tile_height, tile_width),
                        dtype=np.uint8,
                    )

                    polygon_mask_count = 0
                    polygon_scores = []

                    # -------------------------------------------------
                    # Process each prompt independently
                    # -------------------------------------------------

                    for prompt_result in prompt_results:

                        prompt = prompt_result["prompt"]
                        prompt_masks = prompt_result["masks"]
                        prompt_scores = prompt_result["scores"]

                        number_of_masks = (
                            prompt_masks.shape[0]
                        )

                        polygon_mask_count += (
                            number_of_masks
                        )

                        if prompt_scores.size > 0:
                            finite_scores = prompt_scores[
                                np.isfinite(prompt_scores)
                            ]

                            if finite_scores.size > 0:
                                polygon_scores.extend(
                                    finite_scores.tolist()
                                )

                        # Rank masks only within the current prompt.
                        order = _confidence_order(
                            masks=prompt_masks,
                            scores=prompt_scores,
                            prompt=prompt,
                            polygon_id=feat_id,
                            feedback=feedback,
                        )

                        # ---------------------------------------------
                        # Process highest-confidence masks first
                        # ---------------------------------------------

                        for mask_index in order:

                            mask_binary = _make_binary_mask(
                                mask=prompt_masks[mask_index],
                                threshold=threshold,
                                target_height=tile_height,
                                target_width=tile_width,
                            )

                            # Add all foreground pixels to binary union.
                            tile_union |= (
                                mask_binary.astype(np.uint8)
                            )

                            # Assign only previously unlabeled pixels.
                            new_pixels = (
                                mask_binary
                                & (tile_instance_target == 0)
                            )

                            if np.any(new_pixels):
                                tile_instance_target[
                                    new_pixels
                                ] = next_instance_id

                                next_instance_id += 1

                    # -------------------------------------------------
                    # Add tile result to global binary mask
                    # -------------------------------------------------

                    global_mask[
                        row_slice,
                        col_slice,
                    ] = np.maximum(
                        global_mask[
                            row_slice,
                            col_slice,
                        ],
                        tile_union.astype(np.float32),
                    )

                    mean_score = (
                        float(np.mean(polygon_scores))
                        if polygon_scores
                        else float("nan")
                    )

                    stats["success"] += 1
                    stats["total_masks"] += (
                        polygon_mask_count
                    )

                    results.append(
                        {
                            "polygon": feat_id,
                            "pos_masks": polygon_mask_count,
                            "score": (
                                round(mean_score, 4)
                                if np.isfinite(mean_score)
                                else "nan"
                            ),
                        }
                    )

                except KeyboardInterrupt:
                    feedback.pushInfo(
                        "Processing cancelled safely."
                    )
                    break

                except Exception as error:
                    feedback.pushWarning(
                        f"Polygon {feat_id} failed: "
                        f"{str(error)[:300]}"
                    )

                    continue
                               # =========================================================
            # Processing summary before writing outputs
            # =========================================================

            feedback.pushInfo("=" * 60)
            feedback.pushInfo(
                "Processing Summary"
            )

            feedback.pushInfo(
                f'Total polygons: {stats["total"]}'
            )

            feedback.pushInfo(
                f'Successful polygons: {stats["success"]}'
            )

            feedback.pushInfo(
                f'Polygons without masks: '
                f'{stats["zero_masks"]}'
            )

            feedback.pushInfo(
                f'Total detected masks: '
                f'{stats["total_masks"]}'
            )

            feedback.pushInfo(
                f"Assigned instances: "
                f"{next_instance_id - 1}"
            )

            # =========================================================
            # Write binary mask
            # =========================================================

            binary_profile = _clean_profile(
                profile
            )

            binary_profile.update(
                {
                    "driver": "GTiff",
                    "height": height,
                    "width": width,
                    "count": 1,
                    "dtype": "float32",
                    "nodata": None,
                    "compress": "lzw",
                }
            )

            with rasterio.open(
                out_mask,
                "w",
                **binary_profile,
            ) as destination:

                destination.write(
                    global_mask.astype(np.float32),
                    1,
                )

            feedback.pushInfo(
                f"Binary mask written: {out_mask}"
            )

            # =========================================================
            # Write instance-label raster
            # =========================================================

            instance_profile = _clean_profile(
                profile
            )

            instance_profile.update(
                {
                    "driver": "GTiff",
                    "height": height,
                    "width": width,
                    "count": 1,
                    "dtype": "int32",
                    "nodata": 0,
                    "compress": "lzw",
                }
            )

            with rasterio.open(
                out_instances,
                "w",
                **instance_profile,
            ) as destination:

                destination.write(
                    global_instances.astype(np.int32),
                    1,
                )

            feedback.pushInfo(
                f"Instance raster written: "
                f"{out_instances}"
            )

            # =========================================================
            # Generate RGB masked raster
            # =========================================================

            feedback.pushInfo(
                "Generating RGB masked raster."
            )

            # Use the first three input bands as RGB.
            if src.count >= 3:
                original_rgb = src.read(
                    indexes=[1, 2, 3]
                ).astype(np.float32)

            elif src.count == 1:
                first_band = src.read(
                    1
                ).astype(np.float32)

                original_rgb = np.stack(
                    [
                        first_band,
                        first_band,
                        first_band,
                    ],
                    axis=0,
                )

            else:
                feedback.reportError(
                    "The source raster contains no "
                    "readable RGB bands.",
                    fatalError=True,
                )
                return {}

            inclusion_mask = global_mask == 1

            foreground_pixels = int(
                np.count_nonzero(inclusion_mask)
            )

            feedback.pushInfo(
                f"Foreground pixels in RGB mask: "
                f"{foreground_pixels}"
            )

            if foreground_pixels == 0:
                feedback.pushWarning(
                    "The binary mask contains no foreground pixels. "
                    "The RGB masked raster will contain only NoData."
                )

            # Keep original RGB values inside the mask.
            # Set pixels outside the mask to NaN.
            masked_rgb = np.where(
                inclusion_mask[np.newaxis, :, :],
                original_rgb,
                np.nan,
            ).astype(np.float32)

            for band_index in range(3):
                valid_count = int(
                    np.count_nonzero(
                        np.isfinite(
                            masked_rgb[band_index]
                        )
                    )
                )

                feedback.pushInfo(
                    f"RGB band {band_index + 1}: "
                    f"{valid_count} valid pixels"
                )

            rgb_profile = _clean_profile(
                profile
            )

            rgb_profile.update(
                {
                    "driver": "GTiff",
                    "height": height,
                    "width": width,
                    "count": 3,
                    "dtype": "float32",
                    "nodata": np.nan,
                    "compress": "lzw",
                    "interleave": "band",
                    "photometric": "RGB",
                }
            )

            # =========================================================
            # Write RGB masked raster with NaN background
            # =========================================================

            try:
                with rasterio.open(
                    out_rgb_mask,
                    "w",
                    **rgb_profile,
                ) as destination:

                    destination.write(
                        masked_rgb
                    )

                    destination.colorinterp = (
                        ColorInterp.red,
                        ColorInterp.green,
                        ColorInterp.blue,
                    )

            except Exception as error:
                feedback.pushWarning(
                    "NaN NoData could not be written. "
                    "Using -9999 instead. "
                    f"Reason: {str(error)[:150]}"
                )

                fallback_nodata = -9999.0

                masked_rgb_fallback = np.where(
                    np.isnan(masked_rgb),
                    fallback_nodata,
                    masked_rgb,
                ).astype(np.float32)

                rgb_profile["nodata"] = (
                    fallback_nodata
                )

                # Remove a partially written output before retrying.
                if os.path.exists(out_rgb_mask):
                    try:
                        os.remove(out_rgb_mask)
                    except Exception:
                        pass

                with rasterio.open(
                    out_rgb_mask,
                    "w",
                    **rgb_profile,
                ) as destination:

                    destination.write(
                        masked_rgb_fallback
                    )

                    destination.colorinterp = (
                        ColorInterp.red,
                        ColorInterp.green,
                        ColorInterp.blue,
                    )

            feedback.pushInfo(
                f"RGB masked raster written: "
                f"{out_rgb_mask}"
            )

        # =============================================================
        # Write CSV summary
        # =============================================================

        if out_csv:
            with open(
                out_csv,
                "w",
                newline="",
                encoding="utf-8",
            ) as csv_file:

                fieldnames = [
                    "polygon",
                    "pos_masks",
                    "score",
                ]

                writer = csv.DictWriter(
                    csv_file,
                    fieldnames=fieldnames,
                )

                writer.writeheader()
                writer.writerows(results)

            feedback.pushInfo(
                f"CSV summary written: {out_csv}"
            )

        else:
            feedback.pushWarning(
                "No CSV output path was provided."
            )

        feedback.pushInfo(
            "Processing completed successfully."
        )

        feedback.setProgress(100)

        return {
            self.OUTPUT_MASK: out_mask,
            self.OUTPUT_INSTANCES: out_instances,
            self.OUTPUT_RGB_MASK: out_rgb_mask,
            self.OUTPUT_CSV: out_csv,
        }
                   

   
