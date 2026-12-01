# PathoVision

PathoVision is a histopathology research project that classifies microscope images of lung and colon tissue. The Streamlit dashboard loads a saved model, predicts one of five tissue classes, and shows a Grad-CAM heatmap of the areas that supported the prediction. It accepts JPG and PNG files and includes five examples from the held-out test set.

## Project files

```text
app.py                         Streamlit dashboard and image review
ui.css                         Dashboard layout, image panels, and presentation
requirements.txt               Dependencies used by Streamlit Community Cloud
requirements-training.txt      Additional packages for local training
.streamlit/config.toml         App configuration and upload limit
.gitignore                     Excludes local data, environments, and secrets
scripts/
  prepare_dataset.py           Decode, deduplicate, and split LC25000
  image_input.py               Shared RGB conversion and 64 × 64 resizing
  model_builder_functional.py  Custom five-output CNN
  train_model.py               Training, checkpoint selection, and reporting
  evaluation.py                Accuracy, per-class metrics, and plots
  inference.py                 Checkpoint loading, prediction, and Grad-CAM
  verify_model.py              Recheck predictions from original test JPEGs
  project_config.py            Paths, class order, image size, and seed
models/
  pathovision.keras            Trained Keras checkpoint
  class_labels.json            Output labels and checkpoint checksum
data/
  source.json                   Data source, attribution, and archive checksum
  dataset_info_reference.json   Verified split and preprocessing metadata
results/
  examples/input/              Five original held-out JPEGs for the demo
  metrics.json                 Training, validation, and held-out test metrics
  training_history.csv         Loss and accuracy by epoch
  learning_curves.png          Training and validation trends
  confusion_matrix.csv         True class versus predicted class counts
  confusion_matrix.png         Visual confusion matrix
  verification.json            Record of the original test reproduction
```

## How I built PathoVision

### 1. Prepare the dataset

I used the LC25000 distribution with 25,000 microscope images. The five output classes are colon adenocarcinoma, benign colon tissue, lung adenocarcinoma, benign lung tissue, and lung squamous cell carcinoma. The preparation script keeps the archive's published test split and assigns development images to training or validation using seed 42.

The script converts each image to RGB and resizes it to 64 × 64 pixels. It checks for exact duplicate model inputs, including matches after horizontal flips and quarter turns. It excludes 1,280 duplicates overall, including 10 from the published test set. The final split contains 17,692 training, 3,539 validation, and 2,489 test images. The preparation script writes one manifest row per source image and records its split or reason for exclusion.

[LC25000 authors' paper](https://arxiv.org/abs/1912.12142) · [Dataset distribution used in this project](https://www.kaggle.com/datasets/javaidahmadwani/lc25000)

### 2. Train and select the classifier

I used a custom convolutional neural network with two convolution layers, pooling, batch normalization, dropout, and a final softmax layer with five outputs. During training, the code uses small rotations, zoom changes, and horizontal flips. Validation and test inputs receive the same resize and pixel scaling as inference images.

Training uses Adam, categorical cross-entropy, and batch size 32. The code gives extra loss weight to the two lung cancer classes. It chooses the checkpoint with the lowest validation loss and uses early stopping when validation loss stops improving. The included training run stopped at epoch 19 and saved the model from epoch 12.

### 3. Evaluate and verify the saved model

The saved model correctly classified **2,371 of 2,489** held-out images for **95.26% accuracy** and **0.9524 macro F1**. I verified those predictions by reopening the original test JPEGs and recomputing the results. See the [saved metrics](results/metrics.json) and [confusion matrix](results/confusion_matrix.png).

The model's most common error was labeling lung squamous cell carcinoma as lung adenocarcinoma. It made that error on 63 test images. The dataset includes augmented images and lacks patient or slide identifiers in the distributed filenames. The metrics describe image-level performance on this benchmark. Patient-level and clinical performance remain unverified.

### 4. Review predictions in Streamlit

The dashboard presents a built-in sample on startup or lets the user select a JPG or PNG. It loads the trained checkpoint and the matching class labels, resizes the image, scales RGB pixel values to 0–1, and displays the top prediction and all five class scores. The heatmap guide explains how to interpret the colors and offers two examples to compare a correct prediction with a misclassification.

Grad-CAM uses the predicted class's score and the final convolution layer to estimate where the model found supporting evidence. The dashboard overlays this map on the source image and offers a PNG download. If the model produces no positive Grad-CAM signal, the dashboard reports that explicitly. Uploaded images are processed by the Python process running Streamlit. Use public benchmark samples for a public demo.

The model and metrics here are for the **custom CNN trained on LC25000**. Updated résumé descriptions should use those details if pointing to this repository.

## Run locally

Use Python **3.12**. In PowerShell, open the extracted folder containing `app.py` and run:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

On macOS or Linux, use `.venv/bin/python` for the last two commands. The app opens at the local URL printed by Streamlit.

## Push to GitHub

Extract the deployment ZIP. Use the folder that contains `app.py` as the repository root. Commit its contents, including `.gitignore` and `.streamlit/config.toml`. Use the deployment package alone. Your Desktop project may also contain the original dataset archive, processed cache, installed Python packages, and Windows executables, which the Streamlit app can run without.

### GitHub website

1. Create an empty GitHub repository called `pathovision-streamlit`.
2. Open the repository and choose **Add file → Upload files**, or **uploading an existing file** on an empty repository.
3. Upload the extracted files and folders. Keep `app.py`, `requirements.txt`, and `README.md` at the repository root. Check that `models/pathovision.keras` and `.streamlit/config.toml` appear after the upload.
4. Commit to `main`. GitHub renders this README below the file list.

### Git commands

Create an empty repository without a starter README first. Open PowerShell in the extracted folder. Replace `YOUR-USERNAME` with your GitHub username.

```powershell
git init -b main
git add .
git commit -m "Add PathoVision Streamlit dashboard and workflow"
git remote add origin https://github.com/YOUR-USERNAME/pathovision-streamlit.git
git push -u origin main
```

## Deploy to Streamlit Community Cloud

1. Sign in at [Streamlit Community Cloud](https://share.streamlit.io/) and connect the GitHub account that can access the repository.
2. Click **Create app**, then **Yup, I have an app**.
3. Choose `YOUR-USERNAME/pathovision-streamlit`, branch `main`, and main file path `app.py`.
4. In **Advanced settings**, select **Python 3.12**. This bundle uses headless OpenCV and installs the CPU TensorFlow package on the hosted Linux machine. The app requires no secrets.
5. Click **Deploy**. Once it opens, confirm the built-in sample shows a prediction and a Grad-CAM image, and try **Download Grad-CAM PNG**.

For dependency errors, open the app's logs and confirm the file path and Python version. If the model can't load, confirm that both files in `models/` were committed and that the checkpoint is the actual file. [Official Community Cloud deployment instructions](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)

## Optional local retraining

Download the LC25000 distribution linked above and save its ZIP as `data/LC25000.zip`. In the same local Python environment, run the following. Training writes to the local `models/` and `results/` directories and replaces the corresponding model and metric files. Keep an untouched copy of the supplied ZIP if you want to retain the original checkpoint.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-training.txt
.\.venv\Scripts\python.exe scripts/prepare_dataset.py
.\.venv\Scripts\python.exe scripts/train_model.py
.\.venv\Scripts\python.exe scripts/verify_model.py
```

Retraining can produce different metrics. Any new checkpoint should be distributed with the matching label map and evaluation files.
