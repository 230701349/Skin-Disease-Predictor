import { ChangeEvent, useEffect, useRef, useState } from 'react';
import { Activity, Camera, ImagePlus, Loader2, Upload } from 'lucide-react';
import type * as tf from '@tensorflow/tfjs';
import { encodeNotes, encodeSymptoms, loadHealthcareModel, predictDisease, type PredictionResult } from './predict';
import { SYMPTOMS } from './mlConfig';

function App() {
  const [model, setModel] = useState<tf.LayersModel | null>(null);
  const [modelError, setModelError] = useState('');
  const [imageUrl, setImageUrl] = useState('');
  const [selectedSymptoms, setSelectedSymptoms] = useState<string[]>([]);
  const [notes, setNotes] = useState('');
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [isPredicting, setIsPredicting] = useState(false);
  const imageRef = useRef<HTMLImageElement | null>(null);

  useEffect(() => {
    loadHealthcareModel()
      .then(setModel)
      .catch(() => {
        setModelError('Model not found. Train and export it to public/model/model.json first.');
      });
  }, []);

  function handleImageChange(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    if (!file) return;

    setResult(null);
    setImageUrl(URL.createObjectURL(file));
  }

  function toggleSymptom(symptom: string) {
    setSelectedSymptoms((current) =>
      current.includes(symptom) ? current.filter((item) => item !== symptom) : current.concat(symptom),
    );
  }

  async function handlePredict() {
    if (!model || !imageRef.current) return;

    setIsPredicting(true);
    setResult(null);

    const symptomVector = encodeSymptoms(selectedSymptoms, SYMPTOMS);
    const notesVector = encodeNotes(notes);
    const prediction = await predictDisease(model, imageRef.current, symptomVector, notesVector);

    setResult(prediction);
    setIsPredicting(false);
  }

  const canPredict = Boolean(model && imageUrl && !isPredicting);

  return (
    <main>
      <header className="topbar">
        <div className="topbar-inner">
          <Activity size={26} />
          <div>
            <h1>Skin Disease Predictor</h1>
            <p>Local multimodal ML analysis for skin symptoms and images</p>
          </div>
        </div>
      </header>

      <section className="workspace" aria-label="Healthcare prediction form">
        <div className="panel">
          <h2>Upload Skin Lesion Image</h2>
          <label className="upload-box">
            {imageUrl ? (
              <img
                ref={imageRef}
                className="preview"
                src={imageUrl}
                alt="Selected skin lesion"
                crossOrigin="anonymous"
              />
            ) : (
              <div className="empty-upload">
                <Upload size={42} />
                <p>Drop an image here, or choose one from your computer</p>
              </div>
            )}
            <input accept="image/*" type="file" onChange={handleImageChange} />
          </label>

          <div className="button-row">
            <label className="secondary-button">
              <ImagePlus size={16} />
              Choose File
              <input accept="image/*" type="file" onChange={handleImageChange} />
            </label>
            <label className="secondary-button">
              <Camera size={16} />
              Take Photo
              <input accept="image/*" capture="environment" type="file" onChange={handleImageChange} />
            </label>
          </div>
        </div>

        <div className="panel">
          <h2>Select Symptoms</h2>
          <div className="symptom-grid">
            {SYMPTOMS.map((symptom) => (
              <label key={symptom} className="symptom-option">
                <input
                  checked={selectedSymptoms.includes(symptom)}
                  type="checkbox"
                  onChange={() => toggleSymptom(symptom)}
                />
                <span>{symptom}</span>
              </label>
            ))}
          </div>

          <label className="notes-label" htmlFor="notes">
            Additional Details
          </label>
          <textarea
            id="notes"
            value={notes}
            placeholder="Describe lesion color, size, itchiness, pain, spread, or how long it has been present..."
            onChange={(event) => setNotes(event.target.value)}
          />
        </div>

        {modelError && <div className="notice">{modelError}</div>}

        <button className="primary-button" disabled={!canPredict} onClick={handlePredict}>
          {isPredicting ? <Loader2 className="spinner" size={18} /> : null}
          Analyze & Get Diagnosis
        </button>

        {result && (
          <section className="result-panel" aria-label="Prediction result">
            <h2>{result.disease}</h2>
            <p className="confidence">Confidence: {(result.confidence * 100).toFixed(2)}%</p>
            <p>{result.recommendation}</p>
          </section>
        )}
      </section>
    </main>
  );
}

export default App;
