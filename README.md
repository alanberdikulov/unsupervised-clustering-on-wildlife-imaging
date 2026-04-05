# Wildlife image clustering

Unsupervised exploration of natural groupings in a wildlife image dataset. The notebook compares **raw pixel features** and **deep features from a pretrained ResNet50**, using **PCA** and **UMAP** for dimensionality reduction. **K-Means** clustering runs on UMAP embeddings with a **hyperparameter grid search** and **silhouette scores** for evaluation, followed by **2D visualizations** and **sample images per cluster**.

## Contents

- `clustering.ipynb` — full workflow (data loading, PCA/UMAP, ResNet50 extraction, grid search, plots)

## Dataset

The notebook expects a folder named `wild_species` containing **`.jpg` files in a single directory** (it uses `wild_species/*.jpg`, not subfolders). By default it uses:

```text
163602/datasets/wild_species/
```

**Public data you can use instead:** download [Wild Animals Images](https://www.kaggle.com/datasets/whenamancodes/wild-animals-images) from Kaggle (account required), unzip it, then copy or move **all** `.jpg` files into one folder named `wild_species`. If the archive uses class subfolders, flatten them so every image sits directly under `wild_species`.

Adjust `DATA_ROOT` in the first code cell so it points at the **parent** of `wild_species` (for example, if your data is `C:\data\wild_species\`, set `DATA_ROOT = Path(r'C:\data')`).

## Requirements

- Python 3.10+ recommended
- NumPy, pandas, scikit-learn, matplotlib, Pillow
- PyTorch and torchvision (with CUDA optional)
- [UMAP](https://github.com/lmcinnes/umap): `umap-learn`
- tqdm

Example install:

```bash
pip install numpy pandas scikit-learn matplotlib pillow torch torchvision umap-learn tqdm
```

Install PyTorch from [pytorch.org](https://pytorch.org) if you want a specific CUDA build.

## Running

```bash
jupyter lab clustering.ipynb
```

or open `clustering.ipynb` in Jupyter Notebook / VS Code.

Run cells in order. Ensure the dataset path is valid before the loading section.
