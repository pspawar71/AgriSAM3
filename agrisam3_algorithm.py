# -*- coding: utf-8 -*-
"""
QGIS Processing: SAM3
POSITIVE-ONLY - 2 RASTER OUTPUTS + CSV SUMMARY 
"""

import os
import pickle
import csv
import numpy as np
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

import rasterio
from rasterio.windows import Window

import torch
import torch.nn as nn

# QGIS imports
from qgis.PyQt.QtCore import QCoreApplication
from qgis.PyQt.QtGui import QIcon
from qgis.core import (
    QgsProcessingAlgorithm,
    QgsProcessingParameterRasterLayer,
    QgsProcessingParameterVectorLayer,
    QgsProcessingParameterRasterDestination,
    QgsProcessingParameterFile,
    QgsProcessingParameterString,
    QgsProcessingParameterNumber,
    QgsProcessingParameterBoolean,
    QgsProcessingParameterFileDestination,
    QgsProcessingFeedback,
)

# Defensive import for QGIS environment compatibility
try:
    import sam3
    from sam3.model.sam3_image_processor import Sam3Processor
except ImportError:
    sam3 = None


# --------------------------- Helpers -------------------------------------
def _move_obj_to_device(obj, device):
    """Move all nn.Modules and torch.Tensors in obj to device recursively"""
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
        except Exception:
            pass


# --------------------------- Algorithm -----------------------------------
class SAM3PolygonPositiveOnly(QgsProcessingAlgorithm):
    INPUT_RASTER = 'INPUT_RASTER'
    INPUT_POLY = 'INPUT_POLY'
    ONLY_SELECTED = 'ONLY_SELECTED'
    OUTPUT_MASK = 'OUTPUT_MASK'
    OUTPUT_INSTANCES = 'OUTPUT_INSTANCES'   
    MODEL_PKL = 'MODEL_PKL'
    POSITIVE_PROMPT = 'POSITIVE_PROMPT'
    THRESHOLD = 'THRESHOLD'
    OUTPUT_CSV = 'OUTPUT_CSV'

    def __init__(self):
        super().__init__()

    def icon(self):
        icon_path = os.path.join(os.path.dirname(__file__), 'Logo_AgriSam3.jpg')
        if os.path.exists(icon_path):
            return QIcon(icon_path)
        return QgsProcessingAlgorithm.icon(self)

    def tr(self, s):
        return QCoreApplication.translate('SAM3PolygonPositiveOnly', s)

    def createInstance(self):
        return SAM3PolygonPositiveOnly()

    def name(self):
        return 'sam3_polygon_positive_only'

    def displayName(self):
        return 'SAM3 (PlotSeg) – Instances, Binary Mask, RGB Mask'

    def group(self):
        return 'AgriSAM3'

    def shortHelpString(self):
        return """<h3> AgriSAM3 - SAM3 Segmentation (Binary + Instances + CSV)</h3>

        <b>INPUTS:</b><br/>
        • <b>RGB Raster</b> - GeoTIFF orthomosaic<br/>
        • <b>Plot Polygons</b> - Field trial boundaries (selected/all)<br/>
        • <b>SAM3 Model</b> - Pre-trained .pkl file<br/>
        • <b>Text Prompts</b> - `plants,vegetations` (comma = OR)<br/>
        • <b>Threshold</b> - 0.0-1.0 (default: 0.3)<br/>
        <b>OUTPUTS:</b><br/>
        • <b>Binary_mask.tif</b> - Pure 0/1 binary mask (float32)<br/>
        • <b>instances.tif</b> - Single-band Int32 instance labels (0=bg, 1..N=IDs)<br/>
        • <b>summary.csv</b> - Per-plot statistics<br/>
        <b>FEATURES:</b><br/>
        ✅ <b>BINARY</b> 0/1 mask union<br/>
        ✅ <b>INSTANCE LABEL</b> raster with unique IDs per detection<br/>
        ✅ <b>GPU Accelerated</b> (CUDA/FP16)<br/>
        ✅ <b>Multi-prompt</b> union (plants OR leaves)<br/>
        ✅ <b>Selected polygons</b> support"""

    def initAlgorithm(self, config=None):
        self.addParameter(QgsProcessingParameterRasterLayer(self.INPUT_RASTER, 'Input RGB raster'))
        self.addParameter(QgsProcessingParameterVectorLayer(self.INPUT_POLY, 'Plot polygons'))
        self.addParameter(QgsProcessingParameterBoolean(self.ONLY_SELECTED, 'Use only selected polygons', defaultValue=False))
        self.addParameter(QgsProcessingParameterRasterDestination(self.OUTPUT_MASK, 'Binary mask raster (0/1, float32)'))
        self.addParameter(QgsProcessingParameterRasterDestination(self.OUTPUT_INSTANCES, 'Instance labels raster (int32)')) 
        self.addParameter(QgsProcessingParameterFile(self.MODEL_PKL, 'YOUR SAM3 model (.pkl)', behavior=QgsProcessingParameterFile.File))
        self.addParameter(QgsProcessingParameterString(self.POSITIVE_PROMPT, 'Text prompts', defaultValue='plants,leaves'))
        self.addParameter(QgsProcessingParameterNumber(self.THRESHOLD, 'Mask threshold', type=QgsProcessingParameterNumber.Double, defaultValue=0.3))
        # Let the user pick an exact CSV file path (custom folder + filename)
        self.addParameter(QgsProcessingParameterFileDestination(self.OUTPUT_CSV, 'Summary CSV file', fileFilter='CSV files (*.csv)'))

    def processAlgorithm(self, parameters, context, feedback: QgsProcessingFeedback):
        if sam3 is None:
            feedback.pushError("❌ 'sam3' library missing. Install via OSGeo4W/QGIS Python.")
            return {}

        input_raster = self.parameterAsRasterLayer(parameters, self.INPUT_RASTER, context)
        poly_layer = self.parameterAsVectorLayer(parameters, self.INPUT_POLY, context)
        out_mask = self.parameterAsOutputLayer(parameters, self.OUTPUT_MASK, context)
        out_instances = self.parameterAsOutputLayer(parameters, self.OUTPUT_INSTANCES, context)  
        out_csv = self.parameterAsFileOutput(parameters, self.OUTPUT_CSV, context)
        model_pkl = self.parameterAsString(parameters, self.MODEL_PKL, context)
        positive_prompt = self.parameterAsString(parameters, self.POSITIVE_PROMPT, context)
        threshold = self.parameterAsDouble(parameters, self.THRESHOLD, context)
        only_selected = self.parameterAsBool(parameters, self.ONLY_SELECTED, context)

        if not input_raster or not poly_layer:
            feedback.pushError('❌ Missing raster or polygons')
            return {}
        if not os.path.exists(model_pkl):
            feedback.pushError(f'❌ Model missing: {model_pkl}')
            return {}

        # Ensure CSV directory exists
        try:
            if out_csv:
                os.makedirs(os.path.dirname(out_csv), exist_ok=True)
        except Exception as e:
            feedback.pushWarning(f'⚠️ Could not ensure CSV directory: {e}')

        feedback.pushInfo(f'Loading YOUR SAM3 model: {model_pkl}')
        try:
            with open(model_pkl, 'rb') as f:
                model = pickle.load(f)
        except Exception as e:
            feedback.pushError(f'❌ Model load failed: {str(e)[:200]}')
            return {}

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        feedback.pushInfo(f'Using device: {device}')

        model.to(device).eval()
        processor = Sam3Processor(model, confidence_threshold=threshold)
        _move_obj_to_device(processor, device)
        feedback.pushInfo('Processor ready')

        try:
            torch.backends.cudnn.benchmark = True
            torch.set_float32_matmul_precision('high')
        except Exception:
            pass

        use_fp16 = (device.type == 'cuda')
        inference_dtype = torch.float16 if use_fp16 else torch.float32
        feedback.pushInfo(f'Precision: {"FP16" if use_fp16 else "FP32"}')

        positive_prompts = [p.strip() for p in positive_prompt.split(',') if p.strip()]
        feedback.pushInfo(f'Positive prompts: {positive_prompts}')

        results = []
        stats = {'total': 0, 'success': 0, 'zero_masks': 0, 'total_masks': 0}

        with rasterio.open(input_raster.source()) as src:
            width, height = src.width, src.height
            profile = src.profile.copy()
            transform = src.transform

            # GLOBAL ARRAYS - INITIALIZED TO 0
            global_mask = np.zeros((height, width), dtype=np.float32)   # Positive final (0/1)
            global_instances = np.zeros((height, width), dtype=np.int32)  # Instance labels (0=bg, 1..N)
            next_instance_id = 1  # global counter across all polygons/tiles

            # Choose feature iterator: all vs selected
            if only_selected:
                selected_ids = poly_layer.selectedFeatureIds()
                if not selected_ids:
                    feedback.pushInfo('No selected polygons; nothing to process.')
                    # Still write empty CSV if path provided
                    if out_csv:
                        with open(out_csv, 'w', newline='', encoding='utf-8') as f:
                            writer = csv.DictWriter(f, fieldnames=['polygon', 'pos_masks', 'score'])
                            writer.writeheader()
                    # Write empty rasters out (all zeros)
                    mask_profile = profile.copy()
                    mask_profile.update({'count': 1, 'dtype': 'float32', 'nodata': 0})
                    with rasterio.open(out_mask, 'w', **mask_profile) as dst:
                        dst.write(global_mask, 1)

                    inst_profile = profile.copy()
                    inst_profile.update({'count': 1, 'dtype': 'int32', 'nodata': 0})
                    with rasterio.open(out_instances, 'w', **inst_profile) as dst:
                        dst.write(global_instances, 1)

                    return {
                        self.OUTPUT_MASK: out_mask,
                        self.OUTPUT_INSTANCES: out_instances,
                        self.OUTPUT_CSV: out_csv,
                    }
                from qgis.core import QgsFeatureRequest
                request = QgsFeatureRequest().setFilterFids(selected_ids)
                feats_iter = poly_layer.getFeatures(request)
                total_feats = len(selected_ids)
                feedback.pushInfo(f'Processing {total_feats} SELECTED polygons → 0/1 + instances')
            else:
                feats_iter = poly_layer.getFeatures()
                total_feats = poly_layer.featureCount()
                feedback.pushInfo(f' Processing {total_feats} ALL polygons → 0/1 + instances')

            for idx, feat in enumerate(feats_iter):
                if feedback.isCanceled():
                    feedback.pushInfo('🛑 Processing cancelled by user')
                    break

                if total_feats > 0:
                    feedback.setProgress(int((idx / total_feats) * 100))

                feat_id = feat.id()
                stats['total'] += 1

                try:
                    geom = feat.geometry()
                    if not geom or geom.isEmpty():
                        feedback.pushInfo(f'Skipped polygon {feat_id}: Empty geometry')
                        continue

                    bbox = geom.boundingBox()
                    col_min_f, row_min_f = ~transform * (bbox.xMinimum(), bbox.yMaximum())
                    col_max_f, row_max_f = ~transform * (bbox.xMaximum(), bbox.yMinimum())

                    col_min = max(0, int(np.floor(col_min_f)))
                    row_min = max(0, int(np.floor(row_min_f)))
                    col_max = min(width,  int(np.ceil(col_max_f)))
                    row_max = min(height, int(np.ceil(row_max_f)))

                    w, h = col_max - col_min, row_max - row_min
                    if w <= 0 or h <= 0:
                        feedback.pushInfo(f'Skipped polygon {feat_id}: Invalid bbox')
                        continue

                    feedback.pushInfo(f'Polygon {idx+1}/{total_feats} (ID:{feat_id}) - Tile: {w}x{h}px')

                    window = Window(col_min, row_min, w, h)
                    tile_data = src.read(window=window, boundless=True, fill_value=0)

                    if tile_data.shape[0] >= 3:
                        rgb = np.clip(tile_data[:3], 0, 255).astype(np.uint8)
                    else:
                        rgb = np.repeat(
                            np.clip(tile_data[0:1], 0, 255).astype(np.uint8),
                            3,
                            axis=0,
                        )

                    rgb_tile = np.transpose(rgb, (1, 2, 0))
                    tile_img = Image.fromarray(rgb_tile)

                    positive_masks = []
                    all_scores = []

                    with torch.inference_mode():
                        state = processor.set_image(tile_img)

                        # POSITIVE PROMPTS
                        for p in positive_prompts:
                            if feedback.isCanceled():
                                raise KeyboardInterrupt
                            feedback.pushInfo(f'  [+] "{p}"')

                            with torch.autocast(
                                device_type='cuda',
                                dtype=inference_dtype,
                                enabled=(device.type == 'cuda'),
                            ):
                                out = processor.set_text_prompt(state=state, prompt=p)

                            masks = out.get('masks')
                            if masks is not None:
                                if torch.is_tensor(masks):
                                    masks_np = masks.detach().cpu().numpy()
                                    if masks_np.ndim == 4:
                                        masks_np = masks_np.squeeze(1)  # [N,1,H,W] -> [N,H,W]
                                else:
                                    masks_np = np.array(masks)

                                if masks_np.ndim == 2:
                                    masks_np = masks_np[None, ...]
                                if masks_np.ndim == 3 and masks_np.shape[0] > 0:
                                    positive_masks.append(masks_np)
                                    feedback.pushInfo(f'    Detected {len(masks_np)} positive mask(s)')

                            scores = out.get('scores')
                            if scores is not None:
                                if torch.is_tensor(scores):
                                    scores = scores.detach().cpu().numpy()
                                all_scores.extend(list(np.ravel(scores)))

                    if not positive_masks:
                        stats['zero_masks'] += 1
                        feedback.pushInfo(f'Polygon {feat_id}: No positive masks')
                        results.append({
                            'polygon': feat_id,
                            'pos_masks': 0,
                            'score': 'none',
                        })
                        continue

                    # Concatenate all positive detections across prompts for this tile
                    pos_masks = np.concatenate(positive_masks, axis=0)  # [N_tile, h, w]
                    n_pos_masks = pos_masks.shape[0]
                    mean_score = float(np.mean(all_scores)) if all_scores else float('nan')
                    stats['success'] += 1
                    stats['total_masks'] += n_pos_masks

                    # Binary union (0/1) within tile
                    pos_union = (pos_masks > threshold).any(axis=0).astype(np.uint8)

                    # ---- Write into global arrays ----
                    row_slice = slice(row_min, row_max)
                    col_slice = slice(col_min, col_max)

                    # 1) Global binary union (0/1 in float32)
                    global_mask[row_slice, col_slice] = np.maximum(
                        global_mask[row_slice, col_slice],
                        pos_union.astype(np.float32)
                    )

                    # 2) Instance labels (int32)
                    # Rank masks from highest to lowest confidence.
                    # Overlapping pixels are assigned to the highest-confidence mask.
                    tile_target = global_instances[row_slice, col_slice]

                    scores_np = np.asarray(all_scores, dtype=np.float32)

                    if scores_np.size >= n_pos_masks:
                       mask_scores = scores_np[:n_pos_masks]
                       mask_scores = np.nan_to_num(
                       mask_scores,
                       nan=-np.inf,
                       posinf=-np.inf,
                       neginf=-np.inf,
                       )

                # Stable descending sort: highest confidence first.
                     order = np.argsort(-mask_scores, kind="stable")
                 else:
               # Fallback when there is not one score for every mask.
                     feedback.pushWarning(
                     f"Polygon {feat_id}: found {n_pos_masks} masks but "
                     f"only {scores_np.size} scores. Using the original mask order."
                  )
                  order = np.arange(n_pos_masks)

           for k in order:
               m_bin = pos_masks[k] > threshold

               # The current mask can claim only unassigned pixels.
               new_pixels = m_bin & (tile_target == 0)

               if np.any(new_pixels):
                  tile_target[new_pixels] = next_instance_id
                  next_instance_id += 1                   

                    results.append({
                        'polygon': feat_id,
                        'pos_masks': n_pos_masks,
                        'score': round(mean_score, 4) if not np.isnan(mean_score) else 'nan',
                    })

                except KeyboardInterrupt:
                    feedback.pushInfo('🛑 Cancelled safely')
                    break
                except Exception as e:
                    feedback.pushInfo(f'❌ Polygon {feat_id}: {str(e)[:200]}')
                    continue

            feedback.pushInfo('=' * 60)
            feedback.pushInfo('Processing Summary (Positive Only):')
            feedback.pushInfo(f'Total polygons: {stats["total"]}')
            feedback.pushInfo(f'Successful: {stats["success"]}')
            feedback.pushInfo(f'No positive masks: {stats["zero_masks"]}')
            feedback.pushInfo(f'Total positive detections: {stats["total_masks"]}')

            feedback.pushInfo('Saving outputs: 0/1 binary mask and int32 instances...')

            # POSITIVE MASK (float32 0/1)
            mask_profile = profile.copy()
            mask_profile.update({
                'count': 1,
                'dtype': 'float32',
                'nodata': None
            })
            with rasterio.open(out_mask, 'w', **mask_profile) as dst:
                dst.write(global_mask.astype('float32'), 1)
            feedback.pushInfo(f' Positive mask (0/1): {out_mask}')

            # INSTANCE LABELS (int32, 0=bg, 1..N=IDs)
            inst_profile = profile.copy()
            inst_profile.update({
                'count': 1,
                'dtype': 'int32',
                'nodata': 0
            })
            with rasterio.open(out_instances, 'w', **inst_profile) as dst:
                dst.write(global_instances.astype('int32'), 1)
            feedback.pushInfo(f' Instance labels (int32): {out_instances}')

            # ----------------- CSV Summary -----------------
            if out_csv:
                with open(out_csv, 'w', newline='', encoding='utf-8') as f:
                    writer = csv.DictWriter(f, fieldnames=['polygon', 'pos_masks', 'score'])
                    writer.writeheader()
                    writer.writerows(results)
                feedback.pushInfo(f'📄 Summary CSV written: {out_csv}')
            else:
                feedback.pushWarning('⚠️ No CSV output path provided; summary not saved.')

            feedback.pushInfo('COMPLETE! Wrote 0/1 binary mask and int32 instance labels.')
            feedback.setProgress(100)

        return {
            self.OUTPUT_MASK: out_mask,
            self.OUTPUT_INSTANCES: out_instances,
            self.OUTPUT_CSV: out_csv,
        }
