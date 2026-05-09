# Pneumonia Detection from Chest X-rays

A polished deep-learning project for classifying chest X-ray images as **NORMAL** or **PNEUMONIA** using transfer learning with **ResNet-50**. The notebook is optimized for **Google Colab + T4 GPU**, includes class balancing, evaluation metrics, Grad-CAM explainability, and a single-image prediction demo.

![Sample X-rays](outputs/sample_images.png)

## Highlights

- **Transfer learning** with ImageNet-pretrained `ResNet-50`
- **Class imbalance handling** with a weighted sampler
- **Mixed precision training** for faster GPU execution
- **Evaluation** with accuracy, classification report, confusion matrix, and ROC-AUC
- **Explainability** using Grad-CAM heatmaps
- **Single-image inference** for quick predictions on new X-rays

## Repository Structure

- `notebook/main.ipynb` — main workflow: setup, dataset download, training, evaluation, and explainability
- `requirements.txt` — core Python dependencies
- `models/best_model.pth` — saved best model checkpoint
- `outputs/` — generated plots and visual results
- `.gitignore` — keeps the repo clean by excluding local environments and large data folders

## Dataset

This project uses the public Kaggle dataset:

`paultimothymooney/chest-xray-pneumonia`

The notebook downloads and unpacks it automatically in Colab. If you run locally, you can point `DATA_DIR` to your downloaded dataset path.

## Results Preview

![Training Curves](outputs/training_curves.png)

![Evaluation Plots](outputs/evaluation_plots.png)

![Grad-CAM](outputs/gradcam.png)

## Quick Start

### 1) Create a virtual environment

```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
```

### 2) Install dependencies

```powershell
pip install -r requirements.txt
```

> If you want GPU-accelerated PyTorch, install the correct CUDA wheel from the [official PyTorch site](https://pytorch.org/get-started/locally/) before installing the rest of the requirements.

### 3) Open the notebook

Open `notebook/main.ipynb` in **JupyterLab**, **VS Code**, or **Google Colab**.

### 4) Configure Kaggle access

You can either:
- upload `kaggle.json`, or
- set `KAGGLE_USERNAME` and `KAGGLE_KEY` environment variables

The notebook shows both options.

## How It Works

1. Downloads the chest X-ray dataset from Kaggle
2. Applies image preprocessing and augmentation
3. Trains a `ResNet-50` classifier in two phases
4. Evaluates the best checkpoint on the test split
5. Generates confusion matrix, ROC curve, and Grad-CAM explanations
6. Predicts a single image with confidence scores

## Example Usage

Use the helper in the notebook:

```python
result = predict_single("path/to/chest_xray_image.jpeg")
print(result)
```

It returns the predicted class, confidence, and class probabilities.

## Expected Output Files

The notebook saves plots such as:

- `outputs/sample_images.png`
- `outputs/training_curves.png`
- `outputs/evaluation_plots.png`
- `outputs/gradcam.png`

