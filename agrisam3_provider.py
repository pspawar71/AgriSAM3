# -*- coding: utf-8 -*-
import os
from qgis.core import QgsProcessingProvider
from qgis.PyQt.QtGui import QIcon
from .agrisam3_algorithm import SAM3PolygonPositiveOnly
#from .RasterMask import RasterMaskMultiBand
from .sam3_batch_masks_pkl import SAM3BatchMasksPKL
from .agrisam3_single_file import SAM3SingleImagePKL 
class AgriSAM3Provider(QgsProcessingProvider):
    def loadAlgorithms(self):
        self.addAlgorithm(SAM3PolygonPositiveOnly())
        #self.addAlgorithm(RasterMaskMultiBand())
        self.addAlgorithm(SAM3BatchMasksPKL())
        self.addAlgorithm(SAM3SingleImagePKL())

    def id(self):
        return 'agrisam3'

    def name(self):
        return 'AgriSAM3'

    def icon(self):
        # Fixed the attribute error by using a standard fallback
        icon_path = os.path.join(os.path.dirname(__file__), 'icon.png')
        if os.path.exists(icon_path):
            return QIcon(icon_path)

        return QgsProcessingProvider.icon(self)



