"""
Train a simple multimodal healthcare model without pretrained networks.

Expected dataset structure:

dataset/
  Acne/
    image_1.jpg
    image_2.jpg
  Eczema/
    image_1.jpg
  Psoriasis/
  Melanoma/
  Ringworm/

Each folder name becomes one disease class. The script creates symptom vectors
from a simple disease-to-symptom mapping so you can train a fusion model even
when the image dataset does not include real symptom records.
"""

from pathlib import Path
import argparse

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

try:
    import tensorflowjs as tfjs
except ModuleNotFoundError:
    tfjs = None


IMAGE_SIZE = 128
SYMPTOMS = [
    "Fever",
    "Fatigue or weakness",
    "Headache",
    "Difficulty breathing",
    "Pain or discomfort",
    "Nausea or vomiting",
    "Cough",
    "Rash or skin changes",
    "itch",
    "pain",
    "red",
    "swelling",
]


SYMPTOM_MAP = {
    "Acne": ["Pain or discomfort", "Rash or skin changes", "red", "swelling"],
    "Eczema": ["Rash or skin changes", "itch", "red"],
    "Psoriasis": ["Rash or skin changes", "itch", "red"],
    "Melanoma": ["Rash or skin changes"],
    "Ringworm": ["Rash or skin changes", "itch", "red"],
}


def load_image(path: Path) -> np.ndarray:
    """Resize image and normalize pixels to the 0-1 range."""
    image_bytes = tf.io.read_file(str(path))
    image = tf.image.decode_image(image_bytes, channels=3, expand_animations=False)
    image = tf.image.resize(image, [IMAGE_SIZE, IMAGE_SIZE])
    image = tf.cast(image, tf.float32) / 255.0
    return image.numpy()


def make_symptom_vector(class_name: str, noise_probability: float = 0.08) -> np.ndarray:
    """Create a trainable symptom vector from the label plus tiny random noise."""
    vector = np.zeros(len(SYMPTOMS), dtype=np.float32)
    mapped_symptoms = SYMPTOM_MAP.get(class_name, ["Rash or skin changes"])

    for symptom in mapped_symptoms:
        if symptom in SYMPTOMS:
            vector[SYMPTOMS.index(symptom)] = 1.0

    # Noise makes the model less dependent on perfect checkbox input.
    noise = np.random.random(len(SYMPTOMS)) < noise_probability
    vector = np.maximum(vector, noise.astype(np.float32))
    return vector


def load_dataset(dataset_dir: Path):
    """Read image folders and return image tensors, symptom vectors, and labels."""
    class_names = sorted([path.name for path in dataset_dir.iterdir() if path.is_dir()])
    if not class_names:
        raise ValueError(f"No class folders found in {dataset_dir}")

    images = []
    symptoms = []
    labels = []

    for label_index, class_name in enumerate(class_names):
        class_dir = dataset_dir / class_name
        image_paths = list(class_dir.glob("*.jpg")) + list(class_dir.glob("*.jpeg")) + list(class_dir.glob("*.png"))

        for image_path in image_paths:
            images.append(load_image(image_path))
            symptoms.append(make_symptom_vector(class_name))
            labels.append(label_index)

    if not images:
        raise ValueError("No images found. Use .jpg, .jpeg, or .png files.")

    return (
        np.array(images, dtype=np.float32),
        np.array(symptoms, dtype=np.float32),
        tf.keras.utils.to_categorical(labels, num_classes=len(class_names)),
        class_names,
    )


def build_model(num_symptoms: int, num_classes: int) -> tf.keras.Model:
    """Build CNN image branch + symptom branch + dense fusion classifier."""
    image_input = tf.keras.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3), name="image_input")

    # CNN branch: learns visual features directly from pixels, with no pretrained model.
    x = tf.keras.layers.Conv2D(32, (3, 3), activation="relu")(image_input)
    x = tf.keras.layers.MaxPooling2D((2, 2))(x)
    x = tf.keras.layers.Conv2D(64, (3, 3), activation="relu")(x)
    x = tf.keras.layers.MaxPooling2D((2, 2))(x)
    x = tf.keras.layers.Flatten()(x)
    image_features = tf.keras.layers.Dense(128, activation="relu", name="image_features")(x)

    symptom_input = tf.keras.Input(shape=(num_symptoms,), name="symptom_input")
    symptom_features = tf.keras.layers.Dense(32, activation="relu", name="symptom_features")(symptom_input)

    # Feature fusion: combine learned image features with encoded symptom data.
    combined = tf.keras.layers.Concatenate(name="fusion")([image_features, symptom_features])
    combined = tf.keras.layers.Dense(64, activation="relu")(combined)
    combined = tf.keras.layers.Dropout(0.25)(combined)
    output = tf.keras.layers.Dense(num_classes, activation="softmax", name="disease_output")(combined)

    model = tf.keras.Model(inputs=[image_input, symptom_input], outputs=output)
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="dataset", help="Path to image dataset folder")
    parser.add_argument("--epochs", default=12, type=int)
    parser.add_argument("--batch-size", default=16, type=int)
    parser.add_argument("--saved-model", default="saved_model/healthcare_fusion.h5")
    parser.add_argument("--tfjs-output", default="public/model")
    args = parser.parse_args()

    images, symptoms, labels, class_names = load_dataset(Path(args.dataset))

    x_img_train, x_img_test, x_sym_train, x_sym_test, y_train, y_test = train_test_split(
        images,
        symptoms,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=np.argmax(labels, axis=1),
    )

    model = build_model(num_symptoms=symptoms.shape[1], num_classes=labels.shape[1])
    model.summary()

    model.fit(
        [x_img_train, x_sym_train],
        y_train,
        validation_data=([x_img_test, x_sym_test], y_test),
        epochs=args.epochs,
        batch_size=args.batch_size,
    )

    loss, accuracy = model.evaluate([x_img_test, x_sym_test], y_test, verbose=0)
    print(f"Test accuracy: {accuracy:.4f}")

    saved_model_path = Path(args.saved_model)
    saved_model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(saved_model_path)

    if tfjs is None:
        print()
        print("Training completed and the Keras model was saved.")
        print("TensorFlow.js export was skipped because tensorflowjs is not installed.")
        print("On Windows, tensorflowjs may fail to install because one dependency tries to build uvloop.")
        print("Use one of these export options:")
        print("  1. Try: pip install tensorflowjs==4.8.0")
        print("  2. Or upload saved_model/healthcare_fusion.h5 to Google Colab and run:")
        print("     pip install tensorflowjs")
        print("     tensorflowjs_converter --input_format=keras saved_model/healthcare_fusion.h5 public/model")
        return

    tfjs_output_path = Path(args.tfjs_output)
    tfjs_output_path.mkdir(parents=True, exist_ok=True)
    tfjs.converters.save_keras_model(model, str(tfjs_output_path))

    class_file = tfjs_output_path / "classes.txt"
    class_file.write_text("\n".join(class_names), encoding="utf-8")
    print(f"Saved TensorFlow.js model to {tfjs_output_path}")
    print(f"Class order: {class_names}")


if __name__ == "__main__":
    main()
