# -*- coding: utf-8 -*-
import os
from qgis.core import QgsProcessingProvider
from qgis.PyQt.QtGui import QIcon

# Existing algorithm(s)
from .agrisam3_algorithm import SAM3PolygonPositiveOnly

# NEW: Multi-band mask algorithm
from .agrisam3_mask_multiband import RasterMaskMultiBand


class AgriSAM3Provider(QgsProcessingProvider):
    def loadAlgorithms(self):
        # Register all algorithms here
        self.addAlgorithm(SAM3PolygonPositiveOnly())
        self.addAlgorithm(RasterMaskMultiBand())

    def id(self):
        # Provider ID string (stable identifier)
        return 'agrisam3'

    def name(self):
        # Display name shown in Processing Toolbox groups
        return 'AgriSAM3'

    def icon(self):
        # Optional: custom icon if icon.png exists next to this file
        icon_path = os.path.join(os.path.dirname(__file__), 'icon.png')
        if os.path.exists(icon_path):
            return QIcon(icon_path)
        # Fallback to default provider icon
        return super().icon()
