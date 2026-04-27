# Training Pipeline

This project trains its own model. It does not use pretrained CNNs.

## 1. Prepare Dataset

Create a folder like this:

```text
dataset/
  Acne/
  Eczema/
  Psoriasis/
  Melanoma/
  Ringworm/
```

Put skin disease images inside the matching disease folder. The folder names are the class labels.

The React app currently uses this class order:

```text
Acne, Eczema, Psoriasis, Melanoma, Ringworm
```

If your dataset classes are different, update `src/mlConfig.ts` to match the exact order printed after training.

## 2. Install Python Packages

```bash
pip install -r requirements.txt
```

## 3. Train and Export

```bash
python training/train_multimodal_model.py --dataset dataset --epochs 12
```

The script saves:

- Keras model: `saved_model/healthcare_fusion.keras`
- TensorFlow.js model: `public/model/model.json`
- TensorFlow.js weights: `public/model/*.bin`
- Class order: `public/model/classes.txt`

## What the Model Learns

The model has two inputs:

- `image_input`: resized skin image, shape `(128, 128, 3)`
- `symptom_input`: checkbox symptoms plus simple notes keywords

The CNN learns image features. The symptom branch learns symptom features. The fusion layer concatenates both feature vectors and predicts the disease class with softmax confidence.
