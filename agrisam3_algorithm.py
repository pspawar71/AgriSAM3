# -*- coding: utf-8 -*-
"""
AgriSAM3 QGIS Processing Algorithm

Outputs
-------
1. Binary mask:
   0 = background
   1 = detected foreground

2. Instance raster:
   0 = background
   1...N = unique instance identifiers

3. RGB masked raster:
   Original RGB values where binary mask = 1
   Black background where binary mask = 0

4. CSV summary:
   Per-polygon and per-prompt detection statistics

"""

import csv
import os
import pickle

import numpy as np
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

import rasterio
from rasterio.features import geometry_mask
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
    """Recursively move torch modules and tensors to a device."""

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
            setattr(obj, name, _move(value))
        except Exception:
            pass


def _prepare_masks(masks):
    """
    Convert SAM 3 mask output to an array with shape [N, H, W].
    """

    if masks is None:
        return None

    if torch.is_tensor(masks):
        masks = masks.detach().cpu().numpy()
    else:
        masks = np.asarray(masks)

    # [N, 1, H, W] to [N, H, W]
    if masks.ndim == 4 and masks.shape[1] == 1:
        masks = np.squeeze(masks, axis=1)

    # [H, W] to [1, H, W]
    if masks.ndim == 2:
        masks = masks[None, ...]

    if masks.ndim != 3:
        return None

    return masks


def _prepare_scores(scores):
    """Convert confidence scores to a one-dimensional float array."""

    if scores is None:
        return np.array([], dtype=np.float32)

    if torch.is_tensor(scores):
        scores = scores.detach().cpu().numpy()

    return np.ravel(
        np.asarray(scores, dtype=np.float32)
    )


def _binary_mask(mask, threshold, height, width):
    """
    Convert one predicted mask to a Boolean mask.

    Boolean outputs are used directly. Numeric outputs are thresholded.
    The mask is resized with nearest-neighbor interpolation when needed.
    """

    mask_array = np.asarray(mask)

    if mask_array.dtype == np.bool_:
        binary = mask_array
    else:
        binary = mask_array > threshold

    if binary.shape != (height, width):
        mask_image = Image.fromarray(
            binary.astype(np.uint8) * 255,
            mode="L",
        )

        mask_image = mask_image.resize(
            (width, height),
            resample=Image.NEAREST,
        )

        binary = np.asarray(mask_image) >= 128

    return binary


def _confidence_order(
    masks,
    scores,
    prompt,
    feature_id,
    feedback,
):
    """
    Rank masks from highest to lowest confidence within one prompt.

    If mask and score counts differ, retain the returned mask order.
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

        return np.argsort(
            -safe_scores,
            kind="stable",
        )

    feedback.pushWarning(
        f'Polygon {feature_id}, prompt "{prompt}": '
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
    INPUT_POLYGONS = "INPUT_POLYGONS"
    ONLY_SELECTED = "ONLY_SELECTED"

    MODEL_PKL = "MODEL_PKL"
    POSITIVE_PROMPT = "POSITIVE_PROMPT"
    THRESHOLD = "THRESHOLD"

    OUTPUT_MASK = "OUTPUT_MASK"
    OUTPUT_INSTANCES = "OUTPUT_INSTANCES"
    OUTPUT_RGB_MASK = "OUTPUT_RGB_MASK"
    OUTPUT_CSV = "OUTPUT_CSV"

    # -----------------------------------------------------------------
    # Metadata
    # -----------------------------------------------------------------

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
            "SAM3 PlotSeg - Binary, Instances, RGB Mask and CSV"
        )

    def group(self):
        return "AgriSAM3"


    def icon(self):
        icon_path = os.path.join(
            os.path.dirname(__file__),
            "Logo_AgriSam3.jpg",
        )

        if os.path.exists(icon_path):
            return QIcon(icon_path)

        return QgsProcessingAlgorithm.icon(self)

    def shortHelpString(self):
        return """
        <h3>AgriSAM3 Plot-level Segmentation</h3>
        <b>Outputs</b><br/>
        1. Binary mask with values 0 and 1<br/>
        2. Int32 instance-label raster<br/>
        3. Three-band RGB masked raster<br/>
        4. Per-polygon and per-prompt CSV summary
        """

    # -----------------------------------------------------------------
    # Parameters
    # -----------------------------------------------------------------

    def initAlgorithm(self, config=None):

        self.addParameter(
            QgsProcessingParameterRasterLayer(
                self.INPUT_RASTER,
                self.tr("Input RGB raster"),
            )
        )

        self.addParameter(
            QgsProcessingParameterVectorLayer(
                self.INPUT_POLYGONS,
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
                self.tr("Text prompt terms"),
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
                self.tr("Binary mask raster"),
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
                self.tr("Summary CSV"),
                fileFilter="CSV files (*.csv)",
            )
        )

    # -----------------------------------------------------------------
    # Main processing
    # -----------------------------------------------------------------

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
        # Read parameters
        # -------------------------------------------------------------

        raster_layer = self.parameterAsRasterLayer(
            parameters,
            self.INPUT_RASTER,
            context,
        )

        polygon_layer = self.parameterAsVectorLayer(
            parameters,
            self.INPUT_POLYGONS,
            context,
        )

        only_selected = self.parameterAsBool(
            parameters,
            self.ONLY_SELECTED,
            context,
        )

        model_path = self.parameterAsString(
            parameters,
            self.MODEL_PKL,
            context,
        )

        prompt_text = self.parameterAsString(
            parameters,
            self.POSITIVE_PROMPT,
            context,
        )

        threshold = self.parameterAsDouble(
            parameters,
            self.THRESHOLD,
            context,
        )

        output_mask = self.parameterAsOutputLayer(
            parameters,
            self.OUTPUT_MASK,
            context,
        )

        output_instances = self.parameterAsOutputLayer(
            parameters,
            self.OUTPUT_INSTANCES,
            context,
        )

        output_rgb_mask = self.parameterAsOutputLayer(
            parameters,
            self.OUTPUT_RGB_MASK,
            context,
        )

        output_csv = self.parameterAsFileOutput(
            parameters,
            self.OUTPUT_CSV,
            context,
        )

        # -------------------------------------------------------------
        # Validate parameters
        # -------------------------------------------------------------

        if raster_layer is None:
            feedback.reportError(
                "Input raster is missing.",
                fatalError=True,
            )
            return {}

        if polygon_layer is None:
            feedback.reportError(
                "Polygon layer is missing.",
                fatalError=True,
            )
            return {}

        if not os.path.exists(model_path):
            feedback.reportError(
                f"Model file was not found: {model_path}",
                fatalError=True,
            )
            return {}

        prompts = [
            prompt.strip()
            for prompt in prompt_text.split(",")
            if prompt.strip()
        ]

        # Remove duplicate prompts and preserve entered order
        prompts = list(dict.fromkeys(prompts))

        if not prompts:
            feedback.reportError(
                "At least one text prompt is required.",
                fatalError=True,
            )
            return {}

        feedback.pushInfo(f"Prompt terms: {prompts}")
        feedback.pushInfo(
            "Prompts will be evaluated individually."
        )
        feedback.pushInfo(
            "Masks will be confidence-ranked within each prompt."
        )
        feedback.pushInfo(
            "Confidence scores will not be compared across prompts."
        )

        if output_csv:
            csv_directory = os.path.dirname(output_csv)

            if csv_directory:
                os.makedirs(csv_directory, exist_ok=True)

        # -------------------------------------------------------------
        # Load SAM 3
        # -------------------------------------------------------------

        feedback.pushInfo(f"Loading model: {model_path}")

        try:
            with open(model_path, "rb") as model_file:
                model = pickle.load(model_file)
        except Exception as error:
            feedback.reportError(
                f"Model loading failed: {error}",
                fatalError=True,
            )
            return {}

        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        feedback.pushInfo(f"Device: {device}")

        model.to(device).eval()

        processor = Sam3Processor(
            model,
            confidence_threshold=threshold,
        )

        _move_obj_to_device(processor, device)

        try:
            torch.backends.cudnn.benchmark = True
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass

        use_fp16 = device.type == "cuda"

        inference_dtype = (
            torch.float16 if use_fp16 else torch.float32
        )

        feedback.pushInfo(
            f"Precision: {'FP16' if use_fp16 else 'FP32'}"
        )

        # -------------------------------------------------------------
        # Select polygons
        # -------------------------------------------------------------

        if only_selected:
            selected_ids = polygon_layer.selectedFeatureIds()

            if not selected_ids:
                feedback.reportError(
                    "No polygons are selected.",
                    fatalError=True,
                )
                return {}

            request = QgsFeatureRequest().setFilterFids(
                selected_ids
            )

            feature_iterator = polygon_layer.getFeatures(request)
            total_features = len(selected_ids)

        else:
            feature_iterator = polygon_layer.getFeatures()
            total_features = polygon_layer.featureCount()

        feedback.pushInfo(
            f"Number of polygons: {total_features}"
        )

        # -------------------------------------------------------------
        # Summary containers
        # -------------------------------------------------------------

        csv_rows = []

        statistics = {
            "processed_polygons": 0,
            "successful_polygons": 0,
            "empty_polygons": 0,
            "detected_masks": 0,
        }

        raster_path = raster_layer.source().split("|")[0]

        # -------------------------------------------------------------
        # Open input raster
        # -------------------------------------------------------------

        with rasterio.open(raster_path) as source:

            raster_width = source.width
            raster_height = source.height
            source_profile = source.profile.copy()
            raster_transform = source.transform

            global_binary = np.zeros(
                (raster_height, raster_width),
                dtype=np.uint8,
            )

            global_instances = np.zeros(
                (raster_height, raster_width),
                dtype=np.int32,
            )

            next_instance_id = 1

            # ---------------------------------------------------------
            # Process polygons
            # ---------------------------------------------------------

            for feature_index, feature in enumerate(
                feature_iterator
            ):

                if feedback.isCanceled():
                    feedback.pushInfo(
                        "Processing cancelled by the user."
                    )
                    break

                if total_features > 0:
                    feedback.setProgress(
                        int(feature_index / total_features * 100)
                    )

                feature_id = feature.id()
                statistics["processed_polygons"] += 1

                try:
                    geometry = feature.geometry()

                    if geometry is None or geometry.isEmpty():
                        feedback.pushWarning(
                            f"Polygon {feature_id} is empty."
                        )
                        continue

                    bounding_box = geometry.boundingBox()

                    col_min_f, row_min_f = (
                        ~raster_transform
                        * (
                            bounding_box.xMinimum(),
                            bounding_box.yMaximum(),
                        )
                    )

                    col_max_f, row_max_f = (
                        ~raster_transform
                        * (
                            bounding_box.xMaximum(),
                            bounding_box.yMinimum(),
                        )
                    )

                    col_min = max(0, int(np.floor(col_min_f)))
                    row_min = max(0, int(np.floor(row_min_f)))

                    col_max = min(
                        raster_width,
                        int(np.ceil(col_max_f)),
                    )

                    row_max = min(
                        raster_height,
                        int(np.ceil(row_max_f)),
                    )

                    tile_width = col_max - col_min
                    tile_height = row_max - row_min

                    if tile_width <= 0 or tile_height <= 0:
                        feedback.pushWarning(
                            f"Polygon {feature_id} has an invalid extent."
                        )
                        continue

                    feedback.pushInfo(
                        f"Polygon {feature_index + 1}/{total_features}, "
                        f"ID {feature_id}, "
                        f"tile {tile_width} x {tile_height}"
                    )

                    window = Window(
                        col_min,
                        row_min,
                        tile_width,
                        tile_height,
                    )

                    window_transform = source.window_transform(window)

                    tile_data = source.read(
                        window=window,
                        boundless=True,
                        fill_value=0,
                    )

                    # Convert raster tile to uint8 RGB
                    if tile_data.shape[0] >= 3:
                        rgb_chw = np.clip(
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

                        rgb_chw = np.repeat(
                            one_band,
                            3,
                            axis=0,
                        )

                    else:
                        feedback.pushWarning(
                            f"Polygon {feature_id}: no readable bands."
                        )
                        continue

                    rgb_tile = np.transpose(
                        rgb_chw,
                        (1, 2, 0),
                    )

                    tile_image = Image.fromarray(
                        rgb_tile,
                        mode="RGB",
                    )

                    # Create polygon mask within bounding-box tile.
                    # True means inside the polygon.
                    polygon_geojson = geometry.asJson()

                    import json
                    polygon_shape = json.loads(polygon_geojson)

                    inside_polygon = geometry_mask(
                        [polygon_shape],
                        out_shape=(tile_height, tile_width),
                        transform=window_transform,
                        invert=True,
                        all_touched=False,
                    )

                    prompt_results = []

                    # -------------------------------------------------
                    # SAM 3 inference
                    # -------------------------------------------------

                    with torch.inference_mode():

                        state = processor.set_image(tile_image)

                        for prompt in prompts:

                            if feedback.isCanceled():
                                raise KeyboardInterrupt

                            feedback.pushInfo(
                                f'  Evaluating prompt: "{prompt}"'
                            )

                            with torch.autocast(
                                device_type="cuda",
                                dtype=inference_dtype,
                                enabled=use_fp16,
                            ):
                                output = processor.set_text_prompt(
                                    state=state,
                                    prompt=prompt,
                                )

                            masks = _prepare_masks(
                                output.get("masks")
                            )

                            scores = _prepare_scores(
                                output.get("scores")
                            )

                            if masks is None or masks.shape[0] == 0:
                                feedback.pushInfo(
                                    "    No masks detected."
                                )

                                csv_rows.append(
                                    {
                                        "polygon": feature_id,
                                        "prompt": prompt,
                                        "mask_count": 0,
                                        "mean_score": "none",
                                    }
                                )
                                continue

                            prompt_results.append(
                                {
                                    "prompt": prompt,
                                    "masks": masks,
                                    "scores": scores,
                                }
                            )

                            finite_scores = scores[
                                np.isfinite(scores)
                            ]

                            mean_prompt_score = (
                                float(np.mean(finite_scores))
                                if finite_scores.size > 0
                                else float("nan")
                            )

                            csv_rows.append(
                                {
                                    "polygon": feature_id,
                                    "prompt": prompt,
                                    "mask_count": masks.shape[0],
                                    "mean_score": (
                                        round(mean_prompt_score, 4)
                                        if np.isfinite(mean_prompt_score)
                                        else "nan"
                                    ),
                                }
                            )

                    if not prompt_results:
                        statistics["empty_polygons"] += 1
                        continue

                    row_slice = slice(row_min, row_max)
                    col_slice = slice(col_min, col_max)

                    tile_instance_target = global_instances[
                        row_slice,
                        col_slice,
                    ]

                    tile_union = np.zeros(
                        (tile_height, tile_width),
                        dtype=np.uint8,
                    )

                    polygon_detection_count = 0

                    # -------------------------------------------------
                    # Process each prompt independently
                    # -------------------------------------------------

                    for prompt_result in prompt_results:

                        prompt = prompt_result["prompt"]
                        masks = prompt_result["masks"]
                        scores = prompt_result["scores"]

                        polygon_detection_count += masks.shape[0]

                        order = _confidence_order(
                            masks=masks,
                            scores=scores,
                            prompt=prompt,
                            feature_id=feature_id,
                            feedback=feedback,
                        )

                        for mask_index in order:

                            predicted_mask = _binary_mask(
                                mask=masks[mask_index],
                                threshold=threshold,
                                height=tile_height,
                                width=tile_width,
                            )

                            # Remove predictions outside polygon.
                            predicted_mask &= inside_polygon

                            # Add all predicted foreground pixels to
                            # the semantic binary union.
                            tile_union |= (
                                predicted_mask.astype(np.uint8)
                            )

                            # Higher-confidence masks within the current
                            # prompt are processed first.
                            new_pixels = (
                                predicted_mask
                                & (tile_instance_target == 0)
                            )

                            if np.any(new_pixels):
                                tile_instance_target[new_pixels] = (
                                    next_instance_id
                                )

                                next_instance_id += 1

                    global_binary[
                        row_slice,
                        col_slice,
                    ] = np.maximum(
                        global_binary[row_slice, col_slice],
                        tile_union,
                    )

                    statistics["successful_polygons"] += 1
                    statistics["detected_masks"] += (
                        polygon_detection_count
                    )

                except KeyboardInterrupt:
                    feedback.pushInfo(
                        "Processing cancelled safely."
                    )
                    break

                except Exception as error:
                    feedback.pushWarning(
                        f"Polygon {feature_id} failed: "
                        f"{str(error)[:300]}"
                    )

            # ---------------------------------------------------------
            # Generate RGB masked output
            # ---------------------------------------------------------

            feedback.pushInfo("Generating masked multiband raster.")
            original_data = source.read()
            number_of_bands = source.count
            binary_mask = global_binary == 1
            masked_data = np.where(
              binary_mask[np.newaxis, :, :],
              original_data.astype(np.float32),
              np.nan,
            ).astype(np.float32)
            feedback.pushInfo(
               f"Masked raster contains {number_of_bands} band(s)."
            )
            for band_index in range(number_of_bands):
               valid_count = int(
                  np.count_nonzero(np.isfinite(masked_data[band_index]))
                  )
               feedback.pushInfo(
                  f"Band {band_index + 1}: "
                  f"{valid_count} valid masked pixels"
                  )
               masked_profile = _clean_profile(source_profile)
               masked_profile.update(
                  {
                     "driver": "GTiff",
                     "height": raster_height,
                     "width": raster_width,
                     "count": number_of_bands,
                     "dtype": "float32",
                     "nodata": np.nan,
                     "compress": "lzw",
                     "interleave": "band",
                     }
                  )
               source_colorinterp = source.colorinterp

       try:
          with rasterio.open(
             output_rgb_mask,
             "w",
             **masked_profile,
             ) as destination:
                destination.write(masked_data)
                if (
                   source_colorinterp
                   and len(source_colorinterp) == number_of_bands
                   ):
                      destination.colorinterp = source_colorinterp

          except Exception as error:
             feedback.pushWarning(
                "NaN NoData could not be written. "
                "Using -9999 as the NoData value."
                )
             fallback_nodata = -9999.0
             masked_data_fallback = np.where(
                np.isnan(masked_data),
                fallback_nodata,
                masked_data,
                ).astype(np.float32)
             masked_profile["nodata"] = fallback_nodata
             with rasterio.open(
                output_rgb_mask,
                "w",
                **masked_profile,
                ) as destination:
                   destination.write(masked_data_fallback)
                   if (
                      source_colorinterp
                      and len(source_colorinterp) == number_of_bands
                      ):
                         destination.colorinterp = source_colorinterp

             feedback.pushInfo(
                f"Masked multiband raster written to: {output_rgb_mask}"
                )           


            # ---------------------------------------------------------
            # Write binary raster
            # ---------------------------------------------------------

            binary_profile = _clean_profile(source_profile)

            binary_profile.update(
                {
                    "driver": "GTiff",
                    "height": raster_height,
                    "width": raster_width,
                    "count": 1,
                    "dtype": "uint8",
                    "nodata": 0,
                    "compress": "lzw",
                }
            )

            with rasterio.open(
                output_mask,
                "w",
                **binary_profile,
            ) as destination:
                destination.write(global_binary, 1)

            feedback.pushInfo(
                f"Binary mask written: {output_mask}"
            )

            # ---------------------------------------------------------
            # Write instance raster
            # ---------------------------------------------------------

            instance_profile = _clean_profile(source_profile)

            instance_profile.update(
                {
                    "driver": "GTiff",
                    "height": raster_height,
                    "width": raster_width,
                    "count": 1,
                    "dtype": "int32",
                    "nodata": 0,
                    "compress": "lzw",
                }
            )

            with rasterio.open(
                output_instances,
                "w",
                **instance_profile,
            ) as destination:
                destination.write(global_instances, 1)

            feedback.pushInfo(
                f"Instance raster written: {output_instances}"
            )

            # ---------------------------------------------------------
            # Write RGB masked raster
            # ---------------------------------------------------------

            rgb_profile = _clean_profile(source_profile)

            rgb_profile.update(
                {
                    "driver": "GTiff",
                    "height": raster_height,
                    "width": raster_width,
                    "count": 3,
                    "dtype": "uint8",
                    "nodata": 0,
                    "compress": "lzw",
                    "interleave": "pixel",
                    "photometric": "RGB",
                }
            )

            with rasterio.open(
                output_rgb_mask,
                "w",
                **rgb_profile,
            ) as destination:
                destination.write(rgb_masked)

            feedback.pushInfo(
                f"RGB masked raster written: {output_rgb_mask}"
            )

        # -------------------------------------------------------------
        # Write CSV
        # -------------------------------------------------------------

        if output_csv:
            with open(
                output_csv,
                "w",
                newline="",
                encoding="utf-8",
            ) as csv_file:

                fieldnames = [
                    "polygon",
                    "prompt",
                    "mask_count",
                    "mean_score",
                ]

                writer = csv.DictWriter(
                    csv_file,
                    fieldnames=fieldnames,
                )

                writer.writeheader()
                writer.writerows(csv_rows)

            feedback.pushInfo(
                f"CSV summary written: {output_csv}"
            )

        # -------------------------------------------------------------
        # Summary
        # -------------------------------------------------------------

        feedback.pushInfo("=" * 60)
        feedback.pushInfo("Processing summary")

        feedback.pushInfo(
            f'Processed polygons: '
            f'{statistics["processed_polygons"]}'
        )

        feedback.pushInfo(
            f'Successful polygons: '
            f'{statistics["successful_polygons"]}'
        )

        feedback.pushInfo(
            f'Polygons without detections: '
            f'{statistics["empty_polygons"]}'
        )

        feedback.pushInfo(
            f'Detected masks: '
            f'{statistics["detected_masks"]}'
        )

        feedback.pushInfo(
            f'Assigned instances: {next_instance_id - 1}'
        )

        feedback.setProgress(100)

        return {
            self.OUTPUT_MASK: output_mask,
            self.OUTPUT_INSTANCES: output_instances,
            self.OUTPUT_RGB_MASK: output_rgb_mask,
            self.OUTPUT_CSV: output_csv,
        }
