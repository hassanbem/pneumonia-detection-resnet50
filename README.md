# Pneumonia Detection from Chest X-rays

A PyTorch-based pipeline for detecting pneumonia from chest X-ray images. The project contains a Colab-optimized Jupyter notebook that downloads a public chest X-ray dataset from Kaggle, performs transfer learning (ResNet-50), trains and evaluates a classifier, and produces Grad-CAM visualizations.

**Project structure**
- `notebook/main.ipynb`: Primary notebook with all steps (download, preprocessing, training, evaluation, Grad-CAM, single-image prediction).
- `requirements.txt`: Recommended Python packages for running the project.
- `models/best_model.pth`: Example trained model (if provided).
- `outputs/`: Placeholder for saved plots and outputs.

**Quick notes**
- The notebook was developed and tested on Google Colab (T4 GPU). CPU runs are possible but slower.
- PyTorch has CUDA-specific wheels. For GPU usage, install PyTorch following the official instructions at https://pytorch.org/get-started/locally/.

**Setup (recommended)**
1. Create and activate a virtual environment:
```
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # PowerShell on Windows
```
2. Install packages (this may install a CPU-only `torch`):
```
pip install -r requirements.txt
```
3. If you need a GPU-enabled PyTorch, install the correct wheel first (example for CUDA 11.8):
```
pip install --pre torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

**Running the notebook**
- Open `notebook/main.ipynb` in JupyterLab or Google Colab.
- If using Colab: change runtime to GPU (T4 recommended), run cells top-to-bottom. The notebook will attempt to download the dataset via the Kaggle API.
- If running locally, provide a valid `kaggle.json` (or set `KAGGLE_USERNAME` and `KAGGLE_KEY` environment variables) as described in the notebook.

**Dataset**
- The notebook downloads the dataset `paultimothymooney/chest-xray-pneumonia` from Kaggle and extracts it under `/content/data` (Colab). Locally you can set `DATA_DIR` in the notebook to point to your dataset location.

**Model & outputs**
- The notebook saves the best model to `/content/best_model.pth` during training. If you run locally, update the save/load paths or copy the saved file into `models/best_model.pth`.
- Training curves, Grad-CAM, and evaluation plots are saved by the notebook (see `notebook` cells that call `plt.savefig(...)`).

**Single-image prediction**
- The notebook provides a `predict_single(img_path, model, threshold=0.5)` function to classify individual images and display results.

**Common commands**
- Install pinned environment (after creating venv):
```
pip install -r requirements.txt
```
- Freeze exact versions from your environment:
```
pip freeze > requirements-full.txt
```

**Commit example**
```
git add requirements.txt README.md
git commit -m "Add requirements and README"
git push
```

**Troubleshooting**
- If `torch` installs as CPU-only but you expect GPU: follow the PyTorch install page and explicitly install the CUDA wheel matching your GPU/CUDA.
- If Kaggle download fails: verify your Kaggle credentials (`kaggle.json` or `KAGGLE_USERNAME`/`KAGGLE_KEY`) and that the `kaggle` CLI is installed.


.
