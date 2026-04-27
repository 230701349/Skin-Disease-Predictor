export const IMAGE_SIZE = 128;

export const SYMPTOMS = [
  'Itching',
  'Redness',
  'Dry or scaly skin',
  'Skin pain or burning',
  'Swelling',
  'Blisters or bumps',
  'Dark or changing mole',
  'Circular rash',
] as const;

export const DISEASE_CLASSES = [
  'Acne',
  'Eczema',
  'Psoriasis',
  'Melanoma',
  'Ringworm',
] as const;

export type DiseaseClass = (typeof DISEASE_CLASSES)[number];

export const RECOMMENDATIONS: Record<DiseaseClass, string> = {
  Acne: 'Keep the affected area clean and avoid squeezing lesions. Consult a dermatologist if symptoms worsen.',
  Eczema: 'Use gentle moisturizers and avoid known irritants. Seek medical advice for persistent inflammation.',
  Psoriasis: 'Avoid scratching and keep skin moisturized. A dermatologist can suggest suitable treatment options.',
  Melanoma: 'This class needs urgent professional evaluation. Book a dermatologist visit as soon as possible.',
  Ringworm: 'Avoid sharing towels and keep the area dry. A clinician can confirm and prescribe antifungal treatment.',
};
