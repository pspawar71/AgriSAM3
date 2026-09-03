# AgriSAM3
UAV RGB canopy segmentation pipeline using the SAM 3 model for plot-level crop analysis. Performs zero-shot segmentation of crop canopies, generates plot masks, and exports ready-to-analyze rasters for high-throughput field phenotyping workflows.

<p align="center">
  <img src="https://github.com/filipematias23/images_FQ/blob/main/readme/Logo_AgriSam3.jpg">
</p>

<div id="menu" />

---------------------------------------------

## Resources
  
[Installation](#instal)

[How to Use](#use)

[Combining Segmentation Strategies](#seg)

[Contact](#contact)

<div id="instal" />

---------------------------------------------


## Prerequisites

- This pipeline **requires** the SAM 3 model. Please see the installation requirements of SAM 3 on the official repository: https://github.com/facebookresearch/sam3
- Python 3.12 or higher  
- PyTorch 2.7 or higher  
- CUDA-compatible GPU with CUDA 12.6 or higher  

<br />

## Getting Started

1. Request access to the SAM 3 checkpoints on the official Hugging Face repository as described in the SAM 3 README: https://github.com/facebookresearch/sam3  
2. After your access is approved, authenticate with Hugging Face following the steps in their documentation (for example, by running `hf auth login` after generating an access token).  
3. If you prefer not to use Git, download the ZIP of the official SAM 3 repository from GitHub (Code → Download ZIP), unzip it, then move the inner extracted folder so there is only a single directory level and rename that folder to `sam3`. Use this `sam3` directory as the project root when running the installation command (pip install -e .) in OSGeo4W shell as explain in following steps.

<br />
   
## QGIS and SAM 3 Installation (OSGeo4W Shell, Windows)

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

<br />

### 2. Install PyTorch and SAM 3 in the QGIS (OSGeo4W) environment

1. Open the **OSGeo4W Shell** from the Start menu.

2. Install PyTorch with CUDA support (in the QGIS Python environment):
   In OSGeo4W Shell - python
   ```bat
   pip install torch==2.7.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
   
3. Change to your sam3 folder (replace the path with where you unzipped/placed sam3):
   ```bat
   cd "sam3"
4. Install SAM 3 into the QGIS Python environment:
   ```bat
   pip install -e .

<br />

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

- No errors are printed for import sam3.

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
   pickle_path = r"\path to your sam3 folder"
   with open(pickle_path, "wb") as f:
       pickle.dump(model, f)
   print("Saved SAM3 model to:", pickle_path)
   #Exit Python:
   exit()

<br />

## AgriSAM3 in QGIS

AgriSAM3 is a QGIS Processing plugin designed for high-precision agricultural segmentation using the **SAM3 (Segment Anything Model 3)** architecture. It allows users to perform field-based analysis by defining separate **Positive** and **Negative** prompts to refine vegetation or feature masks.

<br />

### Features
✅ BINARY 0/1 mask union

✅ INSTANCE LABEL raster with unique IDs per detection

✅ GPU Accelerated (CUDA/FP16)

✅ Multi-prompt union (plants OR leaves)

✅ Selected polygons support

<br />

### Installation

Follow these steps to install the plugin manually into QGIS:

#### 1. Download the Plugin
* Scroll to the top of this GitHub page.
* Click the green **Code** button and select **Download ZIP**.
* **Important:** Keep the file as a `.zip`. Do not extract it.

<br />

#### 2. Install in QGIS
* Launch **QGIS** (Version 3.0 or higher).
* Go to the top menu and select **Plugins** > **Manage and Install Plugins...**
* In the sidebar of the window, click on the **Install from ZIP** tab.
* Click the **(...)** button and select the `AgriSAM3-main.zip` file you just downloaded.
* Click **Install Plugin**.
* *Note: If you see a security warning, click "Yes" to proceed.*

<br />

#### 3. Verify Installation
* Open your **Processing Toolbox** (Ctrl+Alt+T).
* Look for the **AgriSAM3**.
* Double-click **AgriSAM3** to start.

<br />

### Prerequisites & Dependencies

This plugin requires specific AI libraries that are not bundled with standard QGIS. To ensure the plugin runs, follow these steps:

1.  Open the **QGIS Python Console** (Plugins > Python Console).
2.  Paste and run the following command to install required libraries:
    ```python
    import pip
    pip.main(['install', 'torch', 'torchvision', 'rasterio', 'matplotlib', 'pillow'])
    ```
3.  Ensure you have your **SAM3 model file (.pkl)** ready for the model input parameter.


<br />

[Menu](#menu)

<div id="use" />

---------------------------------------------

## How to Use

| Parameter | Description | Example |
| :--- | :--- | :--- |
| **Input Raster** | Your high-res RGB Geotiff | `orthomosaic.tif` |
| **Plot Polygons** | Vector layer containing the boundaries | `field_plots.shp` |
| **Positive Prompt** | Keywords for what you want to detect | `plants, leaves` |
| **Threshold** | Confidence level (0.0 to 1.0) | `0.2` |

<br />

## Tutorial dataset
* You can download the UAV RGB dataset from Hugging Face [here](https://huggingface.co/datasets/pspawar71/SOYBEAN_UAV_RGB/resolve/main/072425FAY_A1A_DIV.tif)

* Download Plot Shapefile: [here](https://huggingface.co/datasets/pspawar71/SOYBEAN_UAV_RGB/resolve/main/Plot%20Shapefile.zip)

<br />

> Begin by importing both the RGB orthoimage and the plot shapefile into QGIS. Then, access the **`AgriSAM3`** function through the **Processing Toolbox** by navigating to **AgriSAM3 > AgriSAM3** as shown in the following image:

<br />

<p align="center">
  <img src="https://raw.githubusercontent.com/pspawar71/Tutorial_Images/master/Images/AgSImage_1.png" alt="AgS Image 1">
</p>

<br />

> The function is very simple to use. As highlighted in the image below, follow these steps:

1. In the QGIS Layers panel, ensure you have loaded both your RGB raster and Plot Grid shapefile.
2. Select your input RGB raster from the dropdown menu.
3. Select your Plot Grid layer from the dropdown menu.
4. Load your SAM3 model (.pkl file) by clicking the "..." button and navigating to the model location.
5. In the "Positive prompts" field, enter "plants" to detect vegetation.
6. Set the Binary threshold value to 0.200000 (this can be adjusted based on your needs).
7. Click the "Run" button to execute the segmentation process.

<br />

<p align="center">
  <img src="https://github.com/filipematias23/images_FQ/blob/main/readme/ag3_2.jpg">
</p>

<br />

> The tool will generate three output files:

* positive_mask.tif - Pure 0/1 binary mask (float32)

* instances.tif - Single-band Int32 instance labels (0=bg, 1..N=IDs)

* summary.csv - Per-plot statistics


<br />

**Each output will automatically open in QGIS once the process is complete, as indicated by the checked boxes in the interface.**

<br />

<p align="center">
  <img src="https://github.com/pspawar71/Tutorial_Images/blob/master/Images/qgisSAM_demo1.gif"
       alt="QGIS GeoAI workflow"
       width="800">
</p>
<br />

[Menu](#menu)

<div id="seg" />

---------------------------------------------

## Combining Segmentation Strategies

<br />

> Users can combine multiple strategies and prompts to achieve precise image segmentation. The segmentation output is directly influenced by the prompt information provided.

**Example Workflow:**

> In the example below, a two-step prompting approach was used:

**Step 1:** Soil Removal

> The first prompt was designed to differentiate "plants" (positive) from "soil" (negative). The resulting positive mask was applied to segment the image and remove soil pixels with the [**`fieldMask`**](https://github.com/pspawar71/FIELDimageR-QGIS?tab=readme-ov-file#p6) function from the [**FIELDimageR-QGIS**](https://github.com/pspawar71/FIELDimageR-QGIS) plugin with the following parameters:

<br />

1. index_layer =  "Positive mask raster"
2. mask_layer_name = "Band 1"
3. mask_crop_values = "250"

<br />

> This sequential approach ensures that unwanted background elements (soil) are removed before further analysis, improving the accuracy of plant segmentation as highlighted in the image below:

<br />

<p align="center">
  <img src="https://github.com/filipematias23/images_FQ/blob/main/readme/ag3_4.jpg">
</p>

<br />

**Step 2:** Weeds Removal

> The second prompt was designed to differentiate "sow plants in line" (positive) from "weeds" (negative). The resulting positive mask was applied to segment the previus seguimented image from step-1 to remove weed pixels with the same parameters and function [**`fieldMask`**](https://github.com/pspawar71/FIELDimageR-QGIS?tab=readme-ov-file#p6):

<br />

1. index_layer =  "Positive mask raster"
2. mask_layer_name = "Band 1"
3. mask_crop_values = "250"
  
<br />

<p align="center">
  <img src="https://github.com/filipematias23/images_FQ/blob/main/readme/ag3_5.jpg">
</p>

<br />

[Menu](#menu)

<div id="contact" />

---------------------------------------------

## Performance Tracking
* **Downloads:** This plugin tracks cumulative downloads via the [QGIS Plugin Repository](https://plugins.qgis.org/).
* **Stars:** If you find this tool useful, please click the ⭐ **Star** button at the top of this GitHub page!

## License
This project is licensed under the **GPLv2** - see the `LICENSE` file for details.

## Support
For bugs or feature requests, please open an issue in the [Bug Tracker](https://github.com/pspawar71/AgriSAM3/issues).

[Menu](#menu)

