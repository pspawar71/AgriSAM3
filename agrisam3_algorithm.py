# -*- coding: utf-8 -*-
"""
QGIS Processing: SAM3
SIMPLIFIED STYLE - POSITIVE + 2 OUTPUTS 
"""

import os
import time
import pickle
import csv
import numpy as np
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import rasterio
from rasterio.windows import Window

import torch
import torch.nn as nn

# QGIS imports
from qgis.PyQt.QtCore import QCoreApplication, QVariant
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
    QgsProcessingParameterVectorDestination,
    QgsProcessingFeedback,
    QgsField,
    QgsFeature,
    QgsFeatureRequest,
    QgsVectorLayer,
    QgsVectorFileWriter,
    QgsProject,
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
    OUTPUT_OVER = 'OUTPUT_OVER'
    OUTPUT_GPKG = 'OUTPUT_GPKG'
    MODEL_PKL = 'MODEL_PKL'
    POSITIVE_PROMPT = 'POSITIVE_PROMPT'
    THRESHOLD = 'THRESHOLD'

    def __init__(self):
        super().__init__()

    def icon(self):
        icon_path = os.path.join(os.path.dirname(__file__), 'icon.png')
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
        return 'AgriSAM3'

    def group(self):
        return 'AgriSAM3'

    def groupId(self):
        return 'AgriSAM3'

    def shortHelpString(self):
        return """<h3> AgriSAM3 - SAM3 Segmentation</h3>

        <b>INPUTS:</b><br/>
        • <b>RGB Raster</b> - GeoTIFF orthomosaic<br/>
        • <b>Plot Polygons</b> - Field trial boundaries (selected/all)<br/>
        • <b>SAM3 Model</b> - Pre-trained .pkl file<br/>
        • <b>Positive Prompts</b> - `plants,vegetations` (comma = OR)<br/>
        • <b>Threshold</b> - 0.0-1.0 (default: 0.5)<br/>
        <b>OUTPUTS:</b><br/>
        • <b>positive_mask.tif</b> - Pure 0/255 binary mask<br/>
        • <b>overlay.tif</b> - Colored segmentation visualization<br/>
        • <b>detailed_summary.csv</b> - Per-plot statistics<br/>
        <b>FEATURES:</b><br/>
        ✅ <b>HARDBINARY</b> 0/255 output<br/>
        ✅ <b>GPU Accelerated</b> (CUDA/FP16)<br/>
        ✅ <b>Multi-prompt</b> union (plants OR leaves)<br/>
        ✅ <b>Selected polygons</b> support"""

    def initAlgorithm(self, config=None):
        self.addParameter(QgsProcessingParameterRasterLayer(self.INPUT_RASTER, 'Input RGB raster'))
        self.addParameter(QgsProcessingParameterVectorLayer(self.INPUT_POLY, 'Plot polygons'))
        self.addParameter(QgsProcessingParameterBoolean(self.ONLY_SELECTED, 'Use only selected polygons', defaultValue=False))
        self.addParameter(QgsProcessingParameterRasterDestination(self.OUTPUT_MASK, 'Positive mask raster'))
        self.addParameter(QgsProcessingParameterRasterDestination(self.OUTPUT_OVER, 'Overlay raster'))
        self.addParameter(QgsProcessingParameterFile(self.MODEL_PKL, 'YOUR SAM3 model (.pkl)', behavior=QgsProcessingParameterFile.File))
        self.addParameter(QgsProcessingParameterString(self.POSITIVE_PROMPT, 'Positive prompts (comma=OR)', defaultValue='plants,leaves'))
        self.addParameter(QgsProcessingParameterNumber(self.THRESHOLD, 'Binary threshold', type=QgsProcessingParameterNumber.Double, defaultValue=0.5))
        # QGIS 3.40: do not pass 'types=' here
        self.addParameter(
            QgsProcessingParameterVectorDestination(
                self.OUTPUT_GPKG,
                'Save results + plot attributes (.gpkg)'
            )
        )

    def processAlgorithm(self, parameters, context, feedback: QgsProcessingFeedback):
        if sam3 is None:
            feedback.pushError("❌ 'sam3' library missing. Install via OSGeo4W/QGIS Python.")
            return {}

        input_raster = self.parameterAsRasterLayer(parameters, self.INPUT_RASTER, context)
        poly_layer = self.parameterAsVectorLayer(parameters, self.INPUT_POLY, context)
        out_mask = self.parameterAsOutputLayer(parameters, self.OUTPUT_MASK, context)
        out_over = self.parameterAsOutputLayer(parameters, self.OUTPUT_OVER, context)
        out_gpkg = self.parameterAsOutputLayer(parameters, self.OUTPUT_GPKG, context)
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

        feedback.pushInfo(f'Loading YOUR SAM3 model: {model_pkl}')
        try:
            with open(model_pkl, 'rb') as f:
                model = pickle.load(f)
        except Exception as e:
            feedback.pushError(f'❌ Model load failed: {str(e)[:100]}')
            return {}

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        feedback.pushInfo(f'Using device: {device}')

        model.to(device).eval()
        processor = Sam3Processor(model, confidence_threshold=threshold)
        _move_obj_to_device(processor, device)
        feedback.pushInfo('✅ Processor ready')

        try:
            torch.backends.cudnn.benchmark = True
            torch.set_float32_matmul_precision('high')
        except Exception:
            pass

        use_fp16 = (device.type == 'cuda')
        inference_dtype = torch.float16 if use_fp16 else torch.float32
        feedback.pushInfo(f'⚡ Precision: {"FP16" if use_fp16 else "FP32"}')

        positive_prompts = [p.strip() for p in positive_prompt.split(',') if p.strip()]
        feedback.pushInfo(f'📝 Positive prompts: {positive_prompts}')

        results = []
        stats = {'total': 0, 'success': 0, 'zero_masks': 0, 'total_masks': 0}

        with rasterio.open(input_raster.source()) as src:
            width, height = src.width, src.height
            profile = src.profile.copy()
            transform = src.transform

            # GLOBAL ARRAYS - INITIALIZED TO 0
            global_mask = np.zeros((height, width), dtype=np.uint8)    # Positive final (0/255)
            global_over = np.zeros((height, width, 3), dtype=np.uint8) # Overlay RGB

            # Choose feature iterator: all vs selected
            if only_selected:
                selected_ids = poly_layer.selectedFeatureIds()
                if not selected_ids:
                    feedback.pushInfo('No selected polygons; nothing to process.')
                    return {}
                request = QgsFeatureRequest().setFilterFids(selected_ids)
                feats_iter = poly_layer.getFeatures(request)
                total_feats = len(selected_ids)
                feedback.pushInfo(f'✅ Processing {total_feats} SELECTED polygons → PURE 0/255')
            else:
                feats_iter = poly_layer.getFeatures()
                total_feats = poly_layer.featureCount()
                feedback.pushInfo(f'✅ Processing {total_feats} ALL polygons → PURE 0/255')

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
                    col_max = min(width, int(np.ceil(col_max_f)))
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
                                        masks_np = masks_np.squeeze(1)
                                else:
                                    masks_np = np.array(masks)

                                if len(masks_np) > 0:
                                    positive_masks.append(masks_np)
                                    feedback.pushInfo(f'    Detected {len(masks_np)} positive mask(s)')

                            scores = out.get('scores')
                            if scores is not None:
                                if torch.is_tensor(scores):
                                    scores = scores.detach().cpu().numpy()
                                all_scores.extend(list(scores))

                    # COMPUTE FINAL POSITIVE MASK
                    if not positive_masks:
                        stats['zero_masks'] += 1
                        feedback.pushInfo(f'Polygon {feat_id}: No positive masks')
                        results.append({
                            'polygon': feat_id,
                            'pos_masks': 0,
                            'score': 'none',
                        })
                        continue

                    pos_masks = np.concatenate(positive_masks, axis=0)
                    pos_union = (pos_masks > threshold).any(axis=0).astype(np.uint8)

                    n_pos_masks = pos_masks.shape[0]
                    mean_score = float(np.mean(all_scores)) if all_scores else float('nan')
                    stats['success'] += 1
                    stats['total_masks'] += n_pos_masks

                    feedback.pushInfo(f'Polygon {feat_id}: {n_pos_masks} pos masks, score {mean_score:.4f}')

                    # ✅ HARDBINARY FIX: Pure 0/255
                    final_pos_binary = (pos_union > 0).astype(np.uint8) * 255  # 0→0, 1→255 ONLY

                    feedback.pushInfo(
                        f'  Pixels→ Pos:{int(pos_union.sum())}, '
                        f'Binary→ PosMax:{int(final_pos_binary.max())}'
                    )

                    # ✅ MAXIMUM MERGING
                    row_slice = slice(row_min, row_max)
                    col_slice = slice(col_min, col_max)

                    global_mask[row_slice, col_slice] = np.maximum(
                        global_mask[row_slice, col_slice],
                        final_pos_binary
                    )

                    # OVERLAY (positive masks with colors)
                    overlay_tile = rgb_tile.copy().astype(np.float32)
                    cmap = plt.get_cmap("tab20").resampled(max(n_pos_masks, 4))
                    for i in range(n_pos_masks):
                        mask_display = pos_masks[i] > threshold
                        overlay_tile[mask_display] = (
                            0.6 * overlay_tile[mask_display] +
                            0.4 * np.array(cmap(i)[:3]) * 255
                        )
                    global_over[row_slice, col_slice] = np.maximum(
                        global_over[row_slice, col_slice],
                        overlay_tile.astype(np.uint8)
                    )

                    results.append({
                        'polygon': feat_id,
                        'pos_masks': n_pos_masks,
                        'score': round(mean_score, 4),
                    })

                except KeyboardInterrupt:
                    feedback.pushInfo('🛑 Cancelled safely')
                    break
                except Exception as e:
                    feedback.pushInfo(f'❌ Polygon {feat_id}: {str(e)[:100]}')
                    continue

            feedback.pushInfo('=' * 60)
            feedback.pushInfo('Processing Summary (Positive Only):')
            feedback.pushInfo(f'Total polygons: {stats["total"]}')
            feedback.pushInfo(f'Successful: {stats["success"]}')
            feedback.pushInfo(f'No positive masks: {stats["zero_masks"]}')
            feedback.pushInfo(f'Total positive detections: {stats["total_masks"]}')

            feedback.pushInfo('Saving outputs with PURE 0/255 binary values...')

            # POSITIVE MASK (0 or 255 only)
            mask_profile = profile.copy()
            mask_profile.update({
                'count': 1,
                'dtype': 'uint8',
                'nodata': 0
            })
            with rasterio.open(out_mask, 'w', **mask_profile) as dst:
                dst.write(global_mask, 1)
            feedback.pushInfo(f'✅ Positive mask (0/255): {out_mask}')

            # OVERLAY RGB (0-255 per channel)
            over_profile = profile.copy()
            over_profile.update({
                'count': 3,
                'dtype': 'uint8',
                'nodata': 0
            })
            with rasterio.open(out_over, 'w', **over_profile) as dst:
                dst.write(np.transpose(global_over, (2, 0, 1)))
            feedback.pushInfo(f'✅ Overlay RGB: {out_over}')

            # ----------------- GPKG Summary -----------------
            # Prepare fields: copy existing + append SAM3 fields
            fields = poly_layer.fields()  # all existing attributes
            fields.append(QgsField('sam3_masks', QVariant.Int))
            fields.append(QgsField('sam3_score', QVariant.Double))

            # Temporary memory layer (polygon)
            temp_layer = QgsVectorLayer(f'Polygon?crs={poly_layer.crs().authid()}', 'temp_results', 'memory')
            temp_provider = temp_layer.dataProvider()
            temp_provider.addAttributes(fields)
            temp_layer.updateFields()

            # Build dict for quick lookup
            sam3_dict = {r['polygon']: r for r in results}

            # Create features, copy geometry + attributes and append SAM3 outputs
            new_features = []
            for orig_feat in poly_layer.getFeatures():
                feat_new = QgsFeature(fields)
                feat_new.setGeometry(orig_feat.geometry())

                attrs = orig_feat.attributes()
                sam3_data = sam3_dict.get(orig_feat.id(), {})
                attrs.append(int(sam3_data.get('pos_masks', 0)))
                score_val = sam3_data.get('score', 'none')
                attrs.append(float(score_val) if score_val != 'none' else None)

                feat_new.setAttributes(attrs)
                new_features.append(feat_new)

            temp_provider.addFeatures(new_features)
            temp_layer.updateExtents()

            # Save to user-selected GPKG
            options = QgsVectorFileWriter.SaveVectorOptions()
            options.driverName = 'GPKG'
            options.layerName = 'sam3_results'
            err, msg, new_layers = QgsVectorFileWriter.writeAsVectorFormatV3(
                temp_layer, out_gpkg, context.transformContext(), options
            )

            if err == QgsVectorFileWriter.NoError:
                feedback.pushInfo(f'✅ Saved: {out_gpkg} (with plot attributes)')

                # Auto-load layer in QGIS
                gpkg_layer = QgsVectorLayer(out_gpkg, 'SAM3 Results + Attributes', 'ogr')
                if gpkg_layer.isValid():
                    QgsProject.instance().addMapLayer(gpkg_layer)
                    feedback.pushInfo('✅ Layer added to QGIS!')
                else:
                    feedback.pushWarning('⚠️ Layer load failed')
            else:
                feedback.pushError(f'❌ GPKG save failed: {msg}')
                # CSV fallback
                base = os.path.splitext(out_gpkg)[0] if out_gpkg else os.path.join(os.path.expanduser('~'), 'sam3_results')
                csv_path = base + '_summary.csv'
                with open(csv_path, 'w', newline='', encoding='utf-8') as f:
                    writer = csv.DictWriter(f, fieldnames=['polygon', 'pos_masks', 'score'])
                    writer.writeheader()
                    writer.writerows(results)
                feedback.pushInfo(f'📄 Summary CSV written: {csv_path}')

            feedback.pushInfo('COMPLETE! Positive mask uses PURE 0/255 binary logic')
            feedback.setProgress(100)

        return {
            self.OUTPUT_MASK: out_mask,
            self.OUTPUT_OVER: out_over,
            self.OUTPUT_GPKG: out_gpkg,
        }
