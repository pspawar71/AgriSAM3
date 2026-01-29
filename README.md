# AgriSAM3-UAV
UAV RGB canopy segmentation pipeline using the SAM‑3 model for plot-level crop analysis. Performs zero-shot segmentation of crop canopies, generates plot masks, and exports ready-to-analyze rasters for high-throughput field phenotyping workflows.

This pipeline **requires** the SAM‑3 model. Please see the installation requirements of SAM‑3 on the official repository: https://github.com/facebookresearch/sam3
## Prerequisites

- Python 3.12 or higher  
- PyTorch 2.7 or higher  
- CUDA-compatible GPU with CUDA 12.6 or higher  

## Getting Started

1. Request access to the SAM‑3 checkpoints on the official Hugging Face repository as described in the SAM‑3 README: https://github.com/facebookresearch/sam3  
2. After your access is approved, authenticate with Hugging Face following the steps in their documentation (for example, by running `hf auth login` after generating an access token).  
3. If you prefer not to use Git, download the ZIP of the official SAM‑3 repository from GitHub (Code → Download ZIP), unzip it, then move the inner extracted folder so there is only a single directory level and rename that folder to `sam3`. Use this `sam3` directory as the project root when running the installation command (pip install -e .) in OSGeo4W shell as explain in following steps.

   
## QGIS and SAM‑3 Installation (OSGeo4W Shell, Windows)

### 1. Install QGIS via OSGeo4W

1. Go to the official QGIS download page: https://qgis.org/download/
2. Under **Windows**, choose **OSGeo4W (Network Installer)**.
3. Download and run the installer (`osgeo4w-setup.exe`).
4. In the installer:
   - Choose **Express Desktop Install**.
   - Select **QGIS Desktop 3.x**.
   - Complete the installation with the default options.

After this, you should see:
- A **QGIS Desktop** shortcut in the Start menu.
- An **OSGeo4W Shell** (or **QGIS Shell**) shortcut in the Start menu.

---

### 2. Install PyTorch and SAM‑3 in the QGIS (OSGeo4W) environment

1. Open the **OSGeo4W Shell** from the Start menu.

2. Install PyTorch with CUDA support (in the QGIS Python environment):
   In OSGeo4W Shell - python
   ```bat
   pip install torch==2.7.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
   
3. Change to your sam3 folder (replace the path with where you unzipped/placed sam3):
   ```bat
   cd "sam3"
4. Install SAM‑3 into the QGIS Python environment:
   ```bat
   pip install -e .

### 3. Test the installation in the OSGeo4W shell

1. Open the **OSGeo4W** from the Start menu.

2. Start Python:
   In OSGeo4W Shell - python
   ```bat
   python
   import torch, sam3
   print(torch.__version__)
   print(torch.cuda.is_available())
   print(torch.cuda.get_device_name(0))

3. The installation is correct if:

- No errors are printed for import qgis or import sam3.

- torch.__version__ shows 2.7.0 (or higher).

- torch.cuda.is_available() prints True.

- torch.cuda.get_device_name(0) prints the name of your GPU.

4. Now load the model and save it to the sam3 folder for easy access and loading in every session.
   In OSGeo4W Shell - python
   ```bat
   import torch
   from sam3.model_builder import build_sam3_image_model
   from sam3.model.sam3_image_processor import Sam3Processor
   model = build_sam3_image_model()
   import pickle
   pickle_path = "\path to your sam3 folder"
   with open(pickle_path, "wb") as f:
       pickle.dump(model, f)
   print("Saved SAM3 model to:", pickle_path)
Exit Python:
```bat
exit()

