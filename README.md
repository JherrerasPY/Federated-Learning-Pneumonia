# **Federated Pneumonia Detection with DenseNet121 (Flower FedAvgM)**

A federated learning prototype that trains a DenseNet121 classifier across six simulated clients using chest X-ray datasets. It includes robust preprocessing, per-client K-fold validation, centralized round-wise evaluation, and ready-made plotting utilities.

---

## **Key Features**

* Federated training with Flower FedAvgM across 6 clients (2 per dataset).
* DenseNet121 backbone with ImageNet initialisation, BN frozen, optional partial unfreezing.
* Robust image preprocessing: p1–p99 scaling, optional CLAHE, square crop, 224×224, single-channel to RGB adapt.
* Focal loss with alpha derived from global positive fraction, gamma 2.0.
* Safe server-side test evaluation each round; final combined and per-dataset metrics.
* Auto-logged metrics to fl_logs.json plus plotting script with smart y-axis zoom.

---

## **Repository Layout**

```
.
├─ notebooks/
│  └─ federated_pneumonia.ipynb         # Main notebook
├─ src/
│  └─ helper.py                          # Dataset loading/accessors used by the notebook
├─ requirements.txt                      # Reproducible CPU install
├─ README.md
└─ plots/                                # Created by plotting cells (not committed)
```

---

## **Datasets**

Download and place locally before running the notebook. Keep original Kaggle folder names or adapt your loader accordingly.

* 3-Kinds: [https://www.kaggle.com/datasets/artyomkolas/3-kinds-of-pneumonia](https://www.kaggle.com/datasets/artyomkolas/3-kinds-of-pneumonia)
* RSNA: [https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge/data](https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge/data)
* ChestXray: [https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia/data](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia/data)

Typical layout:

```
data/
├─ kinds3/        # 3-Kinds-of-Pneumonia
├─ rsna/          # RSNA Pneumonia
└─ chestxray/     # Kermany Chest X-ray Pneumonia
```

---

## **Quick Start (CPU, simplest)**

Use Anaconda Prompt in the repo root.

```bat
conda create -n JavierH_envCode python=3.10 -y
conda activate JavierH_envCode

pip install --upgrade pip
pip install -r requirements.txt
```

Open notebooks/federated_pneumonia.ipynb and run all cells. The notebook expects a small loader in src/helper.py that constructs the in-memory objects kinds3, rsna, chestxray used by the accessors.

---

## **Optional: GPU Setup for TensorFlow 2.10**

TensorFlow 2.10 GPU typically requires CUDA 11.2 and cuDNN 8.1 available inside the environment.

```bat
conda create -n JavierH_envCode python=3.10 -y
conda activate JavierH_envCode

conda install -c conda-forge cudatoolkit=11.2 cudnn=8.1 -y

python -m pip install --upgrade pip
pip install tensorflow==2.10.* flwr==1.1.* scikit-image scikit-learn matplotlib
```

Verify GPU visibility by running the first cell; it prints the number of GPUs and enables memory growth.

---

## **How It Works**

* Six clients are simulated: two from each dataset. Each client keeps a pool set for training and a 10% local holdout.
* Training uses per-client K-fold splits (StratifiedKFold when possible) and early stopping on validation AUC.
* Server runs FedAvgM with server_learning_rate 0.5 and server_momentum 0.7 for 10 rounds. Warmup rounds freeze the backbone; later rounds unfreeze the last 200 layers for fine-tuning.
* A focal loss is used with gamma 2.0 and alpha computed from the global positive fraction of all client pools.
* After each round, the server evaluates on a combined test set and logs centralized metrics.
* At the end, final metrics are computed for combined, kinds3, rsna, and chestxray test partitions, plus per-client holdout confusion matrices.
* All metrics are saved to fl_logs.json. The plotting script in the notebook renders global curves and client-fold curves with an auto y-axis zoom to focus on the informative 0.7–1.0 range.

---

## **Results Snapshot**

Example final combined test (your run will vary):

* Accuracy 0.815
* AUC 0.906
* Confusion matrix reported in the notebook for combined and per-dataset splits

---

## **Reproducing Plots**

The notebook includes a plotting section that:

* Draws global ACC/AUC per round with smart zoom.
* Draws per-client, per-fold ACC/AUC per round with smart zoom.
* Renders per-client holdout confusion matrices (counts and normalized).

It reads from fl_logs.json produced by a completed training run.

---

## **Common Pitfalls**

* NameError fit_metrics_aggregation: ensure the strategy argument is fit_metrics_aggregation_fn and the function is defined with that exact name.
* Python version: if requirements fail on 3.9, use 3.10 as above.
* Windows unzip: if unzip is unavailable, use File Explorer to extract the archive or install 7-Zip.

---

## **Tech Stack**

* Python 3.10
* TensorFlow 2.10, Keras
* Flower 1.1
* scikit-learn, scikit-image, matplotlib
* NumPy

---

## **License**

Add your chosen license here.
