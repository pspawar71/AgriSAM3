# AgriSAM3
AgriSAM3 is an open-source QGIS plugin that applies SAM 3 to UAV RGB orthomosaics and standard RGB images. It supports text prompt-based segmentation, batch processing, and the export outputs for high-throughput phenotyping.

<p align="center">
  <img src="Logo_AgriSam3.jpg">
</p>

<div id="menu" />

---------------------------------------------

## Resources
  
[Installation](#instal)

[How to Use](#use)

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

AgriSAM3 is a QGIS Processing plugin for agricultural crop segmentation from RGB imagery using the SAM 3 (Segment Anything Model 3) architecture. It supports both geospatial RGB orthomosaics with plot boundaries for plot-level segmentation and non-geospatial RGB images for individual-image segmentation.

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
3.  Ensure you have your **SAM 3 model file (.pkl)** ready for the model input parameter.


<br />

[Menu](#menu)

<div id="use" />

---------------------------------------------

## How to Use

| Parameter | Description | Example |
| :--- | :--- | :--- |
| **Input Raster** | Your high-res RGB Geotiff | `orthomosaic.tif` |
| **Plot Polygons** | Vector layer containing the boundaries | `field_plots.shp` |
| **Text Prompt** | Keywords for what you want to detect | `plants, leaves` |
| **Threshold** | Confidence level (0.0 to 1.0) | `0.2` |

<br />

## Tutorial dataset
* You can download the UAV RGB dataset from Hugging Face [here](https://huggingface.co/datasets/pspawar71/SOYBEAN_UAV_RGB/resolve/main/072425FAY_A1A_DIV.tif)

* Download Plot Shapefile: [here](https://huggingface.co/datasets/pspawar71/SOYBEAN_UAV_RGB/resolve/main/Plot%20Shapefile.zip)

<br />

> Begin by importing both the RGB orthoimage and the plot shapefile into QGIS. Then, access the **`AgriSAM3`** function through the **Processing Toolbox** by navigating to **AgriSAM3 > AgriSAM3(PlotSeg)** as shown in the following image:

<br />

<p align="center">
  <img src="https://raw.githubusercontent.com/pspawar71/Tutorial_Images/master/Images/AgSImage_1.png" alt="AgS Image 1">
</p>

<br />

> The function is very simple to use. As highlighted in the image below, follow these steps:

<br />

<p align="center">
  <img src="https://raw.githubusercontent.com/pspawar71/Tutorial_Images/master/Images/AgSImage_2.png" alt="AgS Image 2">
</p>

<br />

1. In the QGIS Layers panel, ensure you have loaded both your RGB raster and Plot Grid shapefile.
2. Select your input RGB raster from the dropdown menu.
3. Select your Plot Grid layer from the dropdown menu.
4. Load your SAM 3 model (.pkl file) by clicking the "..." button and navigating to the model location.
5. In the "Text prompt" field, enter "plants" to detect vegetation.
6. Set the Binary threshold value to 0.3 (this can be adjusted based on your needs).
7. Click the "Run" button to execute the segmentation process.

<br />


<br />

> The tool will generate four output files:

* Binary_mask.tif -  0/1 binary mask 

* instances.tif - Single-band  instance labels (0=bg, 1..N=IDs)

* RGB_Mask.tif - Three-band RGB raster Mask of targeted concept with NaN background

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

## SAM 3 RGB Raster Segmentation

In addition to plot-level segmentation, AgriSAM3 supports direct segmentation of RGB images without requiring plot boundaries. This function uses the SAM 3 model and text prompts to identify and segment objects of interest, such as plants and leaves.

<br />

> Begin by loading your RGB image into QGIS. Then, open the
> **Processing Toolbox** and navigate to
> **AgriSAM3 > SAM3 (RGB Raster) - Instances, Binary Mask, RGB Mask**.

<br />

<p align="center">
  <img src="https://raw.githubusercontent.com/pspawar71/Tutorial_Images/master/Images/AgSImage_3.png"
       alt="AgriSAM3 RGB Raster Segmentation"
       width="900">
</p>

<br />

> Follow these steps to perform RGB raster segmentation:

1. **Load RGB raster:** In the QGIS Layers panel, ensure your
   RGB image is loaded and visible.

2. **Select input raster:** Choose your RGB image from the
   "Input raster layer" dropdown menu.

3. **Load SAM3 model:** Click the "..." button next to
   "Picked SAM 3 model (.pkl)" and navigate to your
   pretrained SAM 3 model file.

4. **Enter text prompt:** In the "Text prompt" field,
   enter "plant" to detect and segment plants.

5. **Set threshold:** Set the "Confidence and mask threshold"
   to 0.5. This value can be adjusted depending on
   segmentation performance.

6. **Configure outputs:** Specify the output file locations
   or retain the default temporary file settings.

7. **Run segmentation:** Click the "Run" button to execute
   the SAM 3 segmentation process.

<br />

> The tool generates three output files:

<br />

<p align="center">
  <img src="https://raw.githubusercontent.com/pspawar71/Tutorial_Images/master/Images/AgSImage_4.png"
       alt="AgriSAM3 RGB Raster Segmentation"
       width="900">
</p>

<br />

* **instances.tif** - Single-band raster containing instance
  labels (0 = background, 1...N = individual object IDs).

* **Binary_mask.tif** - Binary raster containing detected
  objects (0 = background, 255 = detected objects).

* **RGB_mask.tif** - Three-band RGB raster showing the
  segmented objects.

<br />

**Each output will automatically open in QGIS once processing is complete, provided the corresponding output option is checked.**

<br />

> [!IMPORTANT]
> **Supported Imagery and Applications:** AgriSAM3 supports both UAV and ground-based RGB imagery in **JPG, JPEG, TIF, TIFF, and PNG** formats. The generated outputs enable visualization of individual instances, binary segmentation masks, and RGB images containing detected objects. These outputs can also be used to extract plant phenotypic traits using QGIS's built-in tools.

<br />

<p align="center">
  <img src="https://raw.githubusercontent.com/pspawar71/Tutorial_Images/master/Images/AgSImage_5.png"
       alt="AgriSAM3 RGB Raster Segmentation"
       width="900">
</p>

<br />

> [!TIP]
> 🎥 **Video Tutorial:** Watch the [AgriSAM3 step-by-step video tutorial](https://www.linkedin.com/feed/update/urn:li:activity:7500983060184870913/) to learn how to perform RGB image segmentation in QGIS.
---------------------------------------------

## SAM 3 Batch Processing in QGIS

The **SAM 3 (Batch)** function allows users to automatically segment multiple RGB images using a single text prompt and threshold setting.

<br />

> Open the **QGIS Processing Toolbox** and navigate to **AgriSAM3 > SAM3 (Batch) - Instances, Binary Mask, RGB Mask**.

<br />

<p align="center">
  <img src="https://raw.githubusercontent.com/pspawar71/Tutorial_Images/master/Images/AgSImage_6.png"
       alt="AgriSAM3 RGB Raster Segmentation"
       width="900">
</p>

<br />

> Follow these steps to perform batch segmentation:

1. **Select input folder:** Click the "..." button next to **Input folder** and select the folder containing your RGB images.

2. **Select output folder:** Specify the folder where the segmentation results will be saved.

3. **Load SAM3 model:** Click the "..." button next to **Your SAM 3 model (.pkl)** and select your pretrained SAM 3 model file.

4. **Enter text prompt:** In the **Text prompt** field, enter "plants" to detect vegetation.

5. **Set mask threshold:** Set the **Mask threshold** to 0.5 (adjustable depending on segmentation performance).

6. **Run batch segmentation:** Click the **Run** button to automatically process the RGB images in the selected input folder.

7. **Access segmentation outputs:** Once processing is complete, open the output folder to view the generated results for each image.

<br />

> The tool generates three output files for each processed image:

* **Instance labels:** Raster identifying individual detected objects.

* **Binary mask:** Raster representing detected vegetation.

* **RGB mask:** RGB image containing the segmented vegetation.

<br />

> [!IMPORTANT]
> **Output Formats:** AgriSAM3 automatically saves segmentation outputs as **PNG** for non-geospatial RGB images and **GeoTIFF** for georeferenced RGB images containing valid coordinate reference system (CRS) and spatial transformation information.

<br />

The generated segmentation outputs can be visualized and further analyzed in QGIS to extract plant phenotypic traits using built-in processing tools.

<br />

---------------------------------------------

## License
This project is licensed under the **GPLv2** - see the `LICENSE` file for details.

---

## 📚 Citation

If you use **AgriSAM3** in your research, please cite:

Pawar, P. S., Matias, F., Heilman, A. M., Souza, M., Aishy, M. D., Larson, J., Hoff, G., Basani, M., Zhou, J., & Vieira, C. C. (2027). Zero-shot agricultural segmentation with SAM 3: Evaluating performance across crops, canopies, and field conditions. *Computers and Electronics in Agriculture*, Article 112794.

**DOI:** https://doi.org/10.1016/j.compag.2026.112794

## Support
For bugs or feature requests, please open an issue in the [Bug Tracker](https://github.com/pspawar71/AgriSAM3/issues).
* **Stars:** If you find this tool useful, please click the ⭐ **Star** button at the top of this GitHub page!

[Menu](#menu)

