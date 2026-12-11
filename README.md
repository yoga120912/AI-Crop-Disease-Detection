# AI for Crop Disease Detection

A beginner-friendly image-classification prototype based on your project brief. It uses a CNN-style transfer-learning model (MobileNetV2) to classify crop-leaf images into the labels present in your dataset, then provides a Streamlit upload-and-predict interface.

## Important: dataset and trained model
The ZIP includes the complete project code, but not your Parquet dataset or a trained model. The dataset file was not available in the workspace when this ZIP was prepared, and its column names have not yet been inspected. Therefore, no accuracy score or disease result is claimed. You must add your dataset and train the model before the app can make predictions.

## 1. Project structure

- `data/` — put your `train-00000-of-00001.parquet` file here
- `models/` — trained model and class-name mapping are saved here
- `inspect_dataset.py` — prints columns and sample values
- `train.py` — trains and evaluates the image classifier
- `app.py` — web interface for image upload and prediction
- `requirements.txt` — Python dependencies

## 2. Install

Use Python 3.10 or 3.11 in a terminal:

```bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

## 3. Add and inspect the dataset

Copy your Parquet file into `data/` with this exact filename:

`data/train-00000-of-00001.parquet`

Run:

```bash
python inspect_dataset.py
```

Look at the printed column names and sample values. Identify:
- the column containing image data (often named `image`)
- the column containing the disease class (often named `label`)

Do not assume those names: use the actual names printed by the inspection script.

## 4. Train the model

Replace `IMAGE_COLUMN` and `LABEL_COLUMN` with the exact column names from your dataset:

```bash
python train.py --image-col IMAGE_COLUMN --label-col LABEL_COLUMN --epochs 8
```

The script creates:
- `models/crop_disease_model.keras`
- `models/class_names.json`
- `models/evaluation.json`

It prints test accuracy, precision, recall, F1-score and a confusion matrix. These are calculated from your actual test split; do not copy example values.

If the script reports unsupported image data, inspect the sample value and adapt `parse_image()` in `train.py` to that dataset's format.

## 5. Run the application

After successful training:

```bash
streamlit run app.py
```

Open the local URL shown in the terminal, then upload a JPG/PNG leaf image.

## Methodology

1. Dataset inspection and validation
2. Image decoding and resizing to 224 × 224
3. Pixel normalization and training augmentation
4. Stratified train/test split
5. Transfer learning with a pretrained MobileNetV2 feature extractor
6. Softmax classification and evaluation
7. Streamlit prediction interface

## Limitations and responsible use

- The model can only recognize classes present in the training dataset.
- Performance depends on image quality, label correctness, class balance and dataset diversity.
- A single dataset may not represent field conditions, lighting, camera types or regions.
- This prototype does not reliably estimate disease severity or prescribe pesticides/treatments.
- Treat predictions as preliminary screening, not professional agricultural advice.

## Project brief alignment

The project brief describes image-based disease detection, preprocessing, CNN/transfer learning, model evaluation, a farmer-facing interface and future deployment. This ZIP implements a local prototype for those core elements. Cloud hosting, multilingual NLP, satellite/drone analysis, farm-management integration and field validation are future extensions, not implemented features.
