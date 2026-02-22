# -*- coding: utf-8 -*-
"""
AgriSAM3 – Raster Mask (Multi‑band)
Applies a single-band mask to a multi-band mosaic and outputs a masked multi-band raster.
Pixels equal to the given mask value are kept; others are set to NaN (float32).
"""

import os
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling

from qgis.PyQt.QtCore import QCoreApplication
from qgis.PyQt.QtGui import QIcon
from qgis.core import (
    QgsProcessingAlgorithm,
    QgsProcessingParameterRasterLayer,
    QgsProcessingParameterString,
    QgsProcessingParameterRasterDestination,
    QgsProcessingFeedback,
)


class RasterMaskMultiBand(QgsProcessingAlgorithm):
    MOSAIC = 'MOSAIC'
    MASK = 'MASK'
    MASK_VALUE = 'MASK_VALUE'
    OUTPUT = 'OUTPUT'

    def __init__(self):
        super().__init__()

    # ---------------- Metadata / UI ----------------
    def name(self):
        return 'raster_mask_multiband'

    def displayName(self):
        return self.tr('AgriSAM3 – Raster Mask (Multi‑band)')

    def group(self):
        return 'AgriSAM3'

    def groupId(self):
        return 'AgriSAM3'

    def shortHelpString(self):
        return self.tr(
            "<h3>AgriSAM3 – Raster Mask (Multi‑band)</h3>"
            "<p>Applies a single‑band mask to a multi‑band mosaic. Pixels where "
            "<code>mask == value</code> are retained in all bands; other pixels are set to NaN (float32).</p>"
            "<b>Inputs:</b><br/>"
            "• Multi‑band mosaic (raster)<br/>"
            "• Mask raster (single band)<br/>"
            "• Mask value (default 1)<br/>"
            "<b>Output:</b><br/>"
            "• Multi‑band masked raster (float32, NaN NoData)"
        )

    def icon(self):
        # Optional: show plugin icon if present next to this file
        icon_path = os.path.join(os.path.dirname(__file__), 'icon.png')
        if os.path.exists(icon_path):
            return QIcon(icon_path)
        return super().icon()

    def tr(self, s):
        return QCoreApplication.translate("RasterMaskMultiBand", s)

    def createInstance(self):
        return RasterMaskMultiBand()

    # ---------------- Parameters ----------------
    def initAlgorithm(self, config=None):
        self.addParameter(
            QgsProcessingParameterRasterLayer(self.MOSAIC, self.tr('Multi‑band mosaic'))
        )
        self.addParameter(
            QgsProcessingParameterRasterLayer(self.MASK, self.tr('Mask raster (single band)'))
        )
        self.addParameter(
            QgsProcessingParameterString(self.MASK_VALUE, self.tr('Mask value'), defaultValue='1')
        )
        self.addParameter(
            QgsProcessingParameterRasterDestination(self.OUTPUT, self.tr('Masked raster output'))
        )

    # ---------------- Processing ----------------
    def processAlgorithm(self, parameters, context, feedback: QgsProcessingFeedback):
        mosaic_layer = self.parameterAsRasterLayer(parameters, self.MOSAIC, context)
        mask_layer = self.parameterAsRasterLayer(parameters, self.MASK, context)
        mask_value_str = self.parameterAsString(parameters, self.MASK_VALUE, context)
        out_path = self.parameterAsOutputLayer(parameters, self.OUTPUT, context)

        if mosaic_layer is None or mask_layer is None:
            raise Exception("❌ Missing mosaic or mask input.")

        mosaic_path = mosaic_layer.source()
        mask_path = mask_layer.source()

        # Parse mask value
        try:
            mask_value = float(mask_value_str)
        except Exception:
            raise Exception(f"❌ Mask value must be numeric. Got: {mask_value_str!r}")

        feedback.pushInfo(f"📊 Mosaic: {os.path.basename(mosaic_path)}")
        feedback.pushInfo(f"📊 Mask: {os.path.basename(mask_path)}")
        feedback.pushInfo(f"🎯 Mask value: {mask_value}")

        # Read mosaic (all bands)
        with rasterio.open(mosaic_path) as mosaic_src:
            profile = mosaic_src.profile.copy()
            num_bands = mosaic_src.count
            mosaic_data = mosaic_src.read()  # (bands, rows, cols)
            mosaic_transform = mosaic_src.transform
            mosaic_crs = mosaic_src.crs
            mosaic_height, mosaic_width = mosaic_src.height, mosaic_src.width
            feedback.pushInfo(f"   Mosaic: {num_bands} bands, shape {mosaic_data.shape}")

        # Read mask and capture georeferencing
        with rasterio.open(mask_path) as mask_src:
            mask_data_raw = mask_src.read(1, masked=False)  # single band
            mask_transform = mask_src.transform
            mask_crs = mask_src.crs
            mask_nodata = mask_src.nodata

        # Reproject mask to mosaic grid
        mask_resampled = np.full((mosaic_height, mosaic_width), np.nan, dtype=np.float32)
        reproject(
            source=mask_data_raw.astype(np.float32),
            destination=mask_resampled,
            src_transform=mask_transform,
            src_crs=mask_crs,
            dst_transform=mosaic_transform,
            dst_crs=mosaic_crs,
            dst_width=mosaic_width,
            dst_height=mosaic_height,
            resampling=Resampling.nearest
        )

        # Build binary mask (exact match). If mask is float and you want tolerance:
        # tol = 1e-6
        # binary_mask = (np.isfinite(mask_resampled) & (np.abs(mask_resampled - mask_value) <= tol)).astype(np.float32)
        binary_mask = (mask_resampled == mask_value).astype(np.float32)

        # Exclude mask NoData from inclusion
        if mask_nodata is not None and np.isfinite(mask_nodata):
            binary_mask = np.where(np.isclose(mask_resampled, mask_nodata), 0.0, binary_mask)

        feedback.pushInfo("🎭 Masking ALL bands...")
        # Apply mask to all bands (vectorized)
        # Keep pixels where binary_mask==1.0; else set to NaN
        masked_data = np.where(
            binary_mask[None, :, :] == 1.0,
            mosaic_data.astype(np.float32),
            np.nan
        )

        # Prepare profile for float32 output
        profile.update({
            'count': num_bands,
            'dtype': 'float32',
        })

        # Set nodata; prefer NaN, but fall back if driver/environment rejects it
        use_nan_nodata = True
        if use_nan_nodata:
            try:
                profile['nodata'] = np.nan
            except Exception:
                profile['nodata'] = -9999.0
                masked_data = np.where(np.isnan(masked_data), -9999.0, masked_data)
        else:
            profile['nodata'] = -9999.0
            masked_data = np.where(np.isnan(masked_data), -9999.0, masked_data)

        # If writing GTiff, enable compression
        if profile.get('driver', 'GTiff') == 'GTiff':
            profile.update({'compress': 'lzw'})

        # Write output
        with rasterio.open(out_path, 'w', **profile) as dst:
            dst.write(masked_data)

        feedback.pushInfo(f"✅ Multi‑band mask complete: {os.path.basename(out_path)}")
        feedback.pushInfo(f"   {num_bands} bands masked where mask == {mask_value}")
        return {self.OUTPUT: out_path}