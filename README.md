# Skin Disease Predictor

This is a local React + TypeScript + TensorFlow.js college ML project. It predicts a skin disease class from two inputs:

- Skin lesion image
- Symptoms selected with checkboxes, plus simple optional notes keywords

It does not use a backend, API calls, Supabase, Mistral, or pretrained models.

## Project Flow

1. Train a CNN from your own skin disease image dataset.
2. Convert checkbox symptoms into a vector such as `[1, 0, 0, 1]`.
3. Join image features and symptom features inside one fusion model.
4. Export the trained Keras model to TensorFlow.js format.
5. Run prediction fully in the browser.

## Model Design

The model has two inputs.

Image branch:

```text
Image -> Conv2D -> ReLU -> MaxPool -> Conv2D -> ReLU -> MaxPool -> Flatten -> Dense
```

Symptom branch:

```text
Symptoms + notes keywords -> Dense
```

Fusion:

```text
Image features + Symptom features -> Concatenate -> Dense -> Softmax disease output
```

## Frontend Prediction Flow

The important React code is in:

- `src/App.tsx`
- `src/predict.ts`
- `src/mlConfig.ts`

Prediction steps:

1. Load the model with `tf.loadLayersModel('/model/model.json')`.
2. Convert the uploaded image to a normalized tensor with shape `[1, 128, 128, 3]`.
3. Convert selected checkboxes into `0` and `1` values.
4. Convert notes into four simple keyword values: `itch`, `pain`, `red`, `swelling`.
5. Run `model.predict([imageTensor, symptomTensor])`.
6. Display disease name, confidence, and a static recommendation.

## Train the Model

Install Python requirements:

```bash
pip install -r requirements.txt
```

Create a dataset folder:

```text
dataset/
  Acne/
  Eczema/
  Psoriasis/
  Melanoma/
  Ringworm/
```

Train and export:

```bash
python training/train_multimodal_model.py --dataset dataset --epochs 12
```

The exported browser model appears in:

```text
public/model/model.json
public/model/*.bin
```

## Run the React App

Install JavaScript dependencies:

```bash
npm install
```

Start the local app:

```bash
npm run dev
```

## Presentation Notes

This is multimodal because it uses two different data types: image pixels and structured symptoms. The CNN learns visual patterns from skin lesion images, while the symptom vector represents patient-reported information. The fusion layer combines both sources before making the final disease prediction.

The output confidence is the highest softmax probability from the model.
