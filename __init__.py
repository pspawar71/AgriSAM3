# -*- coding: utf-8 -*-
import os
from qgis.PyQt.QtGui import QIcon
from qgis.PyQt.QtWidgets import QAction
from qgis.core import QgsApplication

def classFactory(iface):
    return AgriSAM3Plugin(iface)

class AgriSAM3Plugin:
    def __init__(self, iface):
        self.iface = iface
        self.provider = None
        self.action = None
    
    def initGui(self):
        # Create action for the toolbar/menu
        icon_path = os.path.join(os.path.dirname(__file__), 'Logo_AgriSam3.jpg')
        self.action = QAction(QIcon(icon_path), "AgriSAM3: Field Segmentation", self.iface.mainWindow())
        self.action.triggered.connect(self.run_agrisam3)
        
        self.iface.addPluginToMenu("&AgriSAM3", self.action)
        self.iface.addToolBarIcon(self.action)
        
        # Load the Processing Provider
        from .agrisam3_provider import AgriSAM3Provider
        self.provider = AgriSAM3Provider()
        QgsApplication.processingRegistry().addProvider(self.provider)
    
    def unload(self):
        self.iface.removePluginMenu("&AgriSAM3", self.action)
        self.iface.removeToolBarIcon(self.action)
        if self.provider:
            QgsApplication.processingRegistry().removeProvider(self.provider)
    
    def run_agrisam3(self):
        """Correct way to launch a processing algorithm dialog in QGIS 3"""
        import processing
        processing.execAlgorithmDialog('agrisam3:sam3_polygon_separate')
