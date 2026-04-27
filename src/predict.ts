import * as tf from '@tensorflow/tfjs';
import { DISEASE_CLASSES, IMAGE_SIZE, RECOMMENDATIONS } from './mlConfig';

let loadedModel: tf.LayersModel | null = null;

export type PredictionResult = {
  disease: string;
  confidence: number;
  recommendation: string;
};

export async function loadHealthcareModel() {
  if (!loadedModel) {
    // The exported TensorFlow.js model must be placed at public/model/model.json.
    loadedModel = await tf.loadLayersModel('/model/model.json');
  }

  return loadedModel;
}

export function encodeSymptoms(selectedSymptoms: string[], allSymptoms: readonly string[]) {
  // Checkbox values become a boolean vector, for example: [fever, rash] -> [1, 0, 0, ..., 1].
  return allSymptoms.map((symptom) => (selectedSymptoms.includes(symptom) ? 1 : 0));
}

export function encodeNotes(notes: string) {
  // A tiny optional keyword encoding keeps the project simple and explainable.
  const lowerNotes = notes.toLowerCase();
  const keywords = ['itch', 'pain', 'red', 'swelling'];

  return keywords.map((keyword) => (lowerNotes.includes(keyword) ? 1 : 0));
}

export async function imageElementToTensor(image: HTMLImageElement) {
  // Convert browser image pixels into the same normalized shape used during training.
  return tf.tidy(() => {
    const pixels = tf.browser.fromPixels(image);
    const resized = tf.image.resizeBilinear(pixels, [IMAGE_SIZE, IMAGE_SIZE]);
    const normalized = resized.toFloat().div(255);

    return normalized.expandDims(0);
  });
}

export async function predictDisease(
  model: tf.LayersModel,
  imageElement: HTMLImageElement,
  symptomVector: number[],
  notesVector: number[],
): Promise<PredictionResult> {
  const imageTensor = await imageElementToTensor(imageElement);
  const symptomTensor = tf.tensor2d([symptomVector.concat(notesVector)]);

  try {
    // Fusion model prediction: image input + symptom input -> disease probabilities.
    const output = model.predict([imageTensor, symptomTensor]) as tf.Tensor;
    const probabilities = await output.data();
    const bestIndex = probabilities.indexOf(Math.max(...Array.from(probabilities)));
    const disease = DISEASE_CLASSES[bestIndex] ?? 'Unknown';

    output.dispose();

    return {
      disease,
      confidence: probabilities[bestIndex] ?? 0,
      recommendation: RECOMMENDATIONS[disease] ?? 'Please consult a qualified healthcare professional.',
    };
  } finally {
    imageTensor.dispose();
    symptomTensor.dispose();
  }
}
