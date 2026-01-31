# -*- coding: utf-8 -*-
"""
QGIS Processing: SAM3 (SEPARATE POS/NEG + NEG MASK OUTPUT)
SIMPLIFIED STYLE - POSITIVE + NEGATIVE PROMPTS + 3 OUTPUTS 
+ ✅ SEPARATE text fields: Positive | Negative  
+ ✅ POSITIVE MASK + NEGATIVE MASK + OVERLAY
+ ✅ Comma = OR within positive/negative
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

# Defensive import for QGIS environment compatibility
try:
    import sam3
    from sam3.model.sam3_image_processor import Sam3Processor
except ImportError:
    sam3 = None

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
    QgsProcessingFeedback,
    QgsProcessingParameterBoolean,
)

# --------------------------- Helpers -------------------------------------
def _move_obj_to_device(obj, device):
    """Move all nn.Modules and torch.Tensors in obj to device recursively"""
    visited = set()
    def _move(value):
        if id(value) in visited: return value
        visited.add(id(value))
        if isinstance(value, nn.Module):
            try:
                value = value.to(device)
                for name, child in value.named_children():
                    try: setattr(value, name, child.to(device))
                    except: pass
                return value
            except: return value
        if isinstance(value, torch.Tensor):
            try: return value.to(device)
            except: return value
        if isinstance(value, (list, tuple)): 
            return type(value)(_move(v) for v in value)
        if isinstance(value, dict): 
            return {k: _move(v) for k, v in value.items()}
        return value
    for name, value in vars(obj).items():
        try:
            moved = _move(value)
            if moved is not value: setattr(obj, name, moved)
        except: pass

# --------------------------- Algorithm -----------------------------------
class SAM3PolygonSeparatePrompts(QgsProcessingAlgorithm):
    INPUT_RASTER = 'INPUT_RASTER'
    INPUT_POLY = 'INPUT_POLY'
    ONLY_SELECTED = 'ONLY_SELECTED'
    OUTPUT_MASK = 'OUTPUT_MASK'
    OUTPUT_NEG_MASK = 'OUTPUT_NEG_MASK'
    OUTPUT_OVER = 'OUTPUT_OVER'
    MODEL_PKL = 'MODEL_PKL'
    POSITIVE_PROMPT = 'POSITIVE_PROMPT'
    NEGATIVE_PROMPT = 'NEGATIVE_PROMPT'
    THRESHOLD = 'THRESHOLD'

    def __init__(self):
        super().__init__()

    def icon(self):
        icon_path = os.path.join(os.path.dirname(__file__), 'icon.png')
        if os.path.exists(icon_path):
            return QIcon(icon_path)
        return QgsProcessingAlgorithm.icon(self)

    def tr(self, s):
        return QCoreApplication.translate('SAM3PolygonSeparatePrompts', s)

    def createInstance(self):
        return SAM3PolygonSeparatePrompts()

    def name(self):
        return 'sam3_polygon_separate'

    def displayName(self):
        return 'AgriSAM3'

    def group(self):
        return 'AgriSAM3'

    def groupId(self):
        return 'AgriSAM3'

    def shortHelpString(self):
        return (
            "SAM3: POSITIVE MASK + NEGATIVE MASK + OVERLAY\n\n"
            "✅ POSITIVE: plants,leaves\n"
            "✅ NEGATIVE: soil,shadows,bare ground\n"
            "✅ Outputs: positive_mask.tif | negative_mask.tif | overlay.tif\n\n"
            "Final positive = POSITIVE minus NEGATIVE"
        )

    def initAlgorithm(self, config=None):
        self.addParameter(QgsProcessingParameterRasterLayer(self.INPUT_RASTER, 'Input RGB raster'))
        self.addParameter(QgsProcessingParameterVectorLayer(self.INPUT_POLY, 'Plot polygons'))
        self.addParameter(QgsProcessingParameterBoolean(self.ONLY_SELECTED, 'Use only selected polygons', defaultValue=False))
        self.addParameter(QgsProcessingParameterRasterDestination(self.OUTPUT_MASK, 'Positive mask raster'))
        self.addParameter(QgsProcessingParameterRasterDestination(self.OUTPUT_NEG_MASK, 'Negative mask raster'))
        self.addParameter(QgsProcessingParameterRasterDestination(self.OUTPUT_OVER, 'Overlay raster'))
        self.addParameter(QgsProcessingParameterFile(self.MODEL_PKL, 'YOUR SAM3 model (.pkl)', behavior=QgsProcessingParameterFile.File))
        self.addParameter(QgsProcessingParameterString(self.POSITIVE_PROMPT, 'Positive prompts', defaultValue='plants'))
        self.addParameter(QgsProcessingParameterString(self.NEGATIVE_PROMPT, 'Negative prompts (subtract)', defaultValue='soil'))
        self.addParameter(QgsProcessingParameterNumber(self.THRESHOLD, 'Binary threshold', type=QgsProcessingParameterNumber.Double, defaultValue=0.2))

    def processAlgorithm(self, parameters, context, feedback):
        if sam3 is None:
            raise RuntimeError("The 'sam3' library is missing. Install it in QGIS Python.")

        input_raster = self.parameterAsRasterLayer(parameters, self.INPUT_RASTER, context)
        poly_layer = self.parameterAsVectorLayer(parameters, self.INPUT_POLY, context)
        out_mask = self.parameterAsOutputLayer(parameters, self.OUTPUT_MASK, context)
        out_neg_mask = self.parameterAsOutputLayer(parameters, self.OUTPUT_NEG_MASK, context)
        out_over = self.parameterAsOutputLayer(parameters, self.OUTPUT_OVER, context)
        model_pkl = self.parameterAsString(parameters, self.MODEL_PKL, context)
        positive_prompt = self.parameterAsString(parameters, self.POSITIVE_PROMPT, context)
        negative_prompt = self.parameterAsString(parameters, self.NEGATIVE_PROMPT, context)
        threshold = self.parameterAsDouble(parameters, self.THRESHOLD, context)
        only_selected = self.parameterAsBool(parameters, self.ONLY_SELECTED, context)

        feedback.pushInfo(f'Loading YOUR SAM3 model: {model_pkl}')
        with open(model_pkl, 'rb') as f:
            model = pickle.load(f)

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model.to(device).eval()
        processor = Sam3Processor(model, confidence_threshold=threshold)
        _move_obj_to_device(processor, device)

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        use_fp16 = (device.type == 'cuda')
        inference_dtype = torch.float16 if use_fp16 else torch.float32

        positive_prompts = [p.strip() for p in positive_prompt.split(',') if p.strip()]
        negative_prompts = [n.strip() for n in negative_prompt.split(',') if n.strip()]

        with rasterio.open(input_raster.source()) as src:
            width, height = src.width, src.height
            profile, transform = src.profile.copy(), src.transform
            global_mask = np.zeros((height, width), dtype=np.uint8)
            global_neg_mask = np.zeros((height, width), dtype=np.uint8)
            global_over = np.zeros((height, width, 3), dtype=np.uint8)

            feats_iter = poly_layer.getSelectedFeatures() if only_selected else poly_layer.getFeatures()
            total_feats = poly_layer.selectedFeatureCount() if only_selected else poly_layer.featureCount()

            results = []
            stats = {'total': 0, 'success': 0, 'zero_masks': 0, 'total_masks': 0}

            for idx, feat in enumerate(feats_iter):
                if feedback.isCanceled(): break
                feedback.setProgress(int((idx / total_feats) * 100))
                
                geom = feat.geometry()
                if not geom or geom.isEmpty(): continue
                bbox = geom.boundingBox()
                c1, r1 = ~transform * (bbox.xMinimum(), bbox.yMaximum())
                c2, r2 = ~transform * (bbox.xMaximum(), bbox.yMinimum())
                c1, r1, c2, r2 = max(0, int(c1)), max(0, int(r1)), min(width, int(c2)), min(height, int(r2))
                
                if c2 <= c1 or r2 <= r1: continue
                window = Window(c1, r1, c2 - c1, r2 - r1)
                tile_data = src.read(window=window, boundless=True, fill_value=0)
                rgb_tile = np.transpose(np.clip(tile_data[:3], 0, 255), (1, 2, 0)).astype(np.uint8)
                tile_img = Image.fromarray(rgb_tile)

                positive_masks, negative_masks, all_scores = [], [], []

                with torch.inference_mode():
                    state = processor.set_image(tile_img)
                    for p in positive_prompts:
                        with torch.autocast(device_type=device.type, dtype=inference_dtype, enabled=use_fp16):
                            out = processor.set_text_prompt(state=state, prompt=p)
                        if out.get('masks') is not None:
                            m = out['masks'].cpu().numpy().squeeze(1)
                            positive_masks.append(m)
                            if out.get('scores') is not None: all_scores.extend(out['scores'].cpu().numpy().tolist())
                    
                    for n in negative_prompts:
                        with torch.autocast(device_type=device.type, dtype=inference_dtype, enabled=use_fp16):
                            out = processor.set_text_prompt(state=state, prompt=n)
                        if out.get('masks') is not None: negative_masks.append(out['masks'].cpu().numpy().squeeze(1))

                if not positive_masks:
                    stats['zero_masks'] += 1
                    continue

                pos_union = (np.concatenate(positive_masks, 0) > threshold).any(0).astype(np.uint8)
                neg_union = (np.concatenate(negative_masks, 0) > threshold).any(0).astype(np.uint8) if negative_masks else np.zeros_like(pos_union)
                final_pos = pos_union * (1 - neg_union)

                global_mask[r1:r2, c1:c2] = np.maximum(global_mask[r1:r2, c1:c2], final_pos * 255)
                global_neg_mask[r1:r2, c1:c2] = np.maximum(global_neg_mask[r1:r2, c1:c2], neg_union * 255)

                # Overlay logic
                overlay_tile = rgb_tile.copy().astype(np.float32)
                cmap = plt.get_cmap("tab20")
                combined_pos = np.concatenate(positive_masks, 0)
                for i in range(len(combined_pos)):
                    m_disp = combined_pos[i] > threshold
                    overlay_tile[m_disp] = 0.6 * overlay_tile[m_disp] + 0.4 * np.array(cmap(i % 20)[:3]) * 255
                global_over[r1:r2, c1:c2] = np.maximum(global_over[r1:r2, c1:c2], overlay_tile.astype(np.uint8))

                stats['success'] += 1
                results.append({'polygon': feat.id(), 'pos_masks': len(combined_pos), 'score': np.mean(all_scores) if all_scores else 0})

            # Save Files
            mask_profile = profile.copy()
            mask_profile.update(count=1, dtype='uint8', nodata=0)
            with rasterio.open(out_mask, 'w', **mask_profile) as dst: dst.write(global_mask, 1)
            with rasterio.open(out_neg_mask, 'w', **mask_profile) as dst: dst.write(global_neg_mask, 1)
            over_profile = profile.copy()
            over_profile.update(count=3, dtype='uint8', nodata=0)
            with rasterio.open(out_over, 'w', **over_profile) as dst: dst.write(np.transpose(global_over, (2, 0, 1)))

        return {self.OUTPUT_MASK: out_mask, self.OUTPUT_NEG_MASK: out_neg_mask, self.OUTPUT_OVER: out_over}