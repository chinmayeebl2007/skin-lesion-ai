import "../App.css";
import { useEffect, useRef, useState } from "react";
import { Activity, AlertCircle, CheckCircle2, ChevronDown, FileImage, FlaskConical, Info, Leaf, Microscope, RefreshCw, ShieldAlert, Sparkles, Upload, X } from "lucide-react";
import { API_BASE_URL } from "../api/config";
import { useDashboardState } from "./useDashboardState";

const CLASS_INFO = {
  akiec: {
    code: "AKIEC",
    english: "Actinic keratoses / intraepithelial carcinoma",
    kannada: "ಆಕ್ಟಿನಿಕ್ ಕೆರಾಟೋಸಿಸ್ / ಚರ್ಮದ ಮೇಲಿನ ಅಸಾಮಾನ್ಯ ಕೋಶ ಬದಲಾವಣೆ",
    simpleEnglish:
      "A category involving abnormal changes in the outer skin cells. Some cases can be associated with early skin cancer changes.",
    simpleKannada:
      "ಚರ್ಮದ ಮೇಲ್ಭಾಗದ ಕೋಶಗಳಲ್ಲಿ ಕಾಣಿಸಿಕೊಳ್ಳುವ ಅಸಾಮಾನ್ಯ ಬದಲಾವಣೆಗಳ ವರ್ಗ. ಕೆಲವು ಸಂದರ್ಭಗಳಲ್ಲಿ ಇದು ಆರಂಭಿಕ ಚರ್ಮದ ಕ್ಯಾನ್ಸರ್ ಬದಲಾವಣೆಗಳಿಗೆ ಸಂಬಂಧಿಸಿರಬಹುದು.",
  },

  bcc: {
    code: "BCC",
    english: "Basal cell carcinoma",
    kannada: "ಬೇಸಲ್ ಕೋಶ ಕಾರ್ಸಿನೋಮಾ",
    simpleEnglish:
      "A type of skin cancer that begins in basal cells of the skin. It commonly develops on areas exposed to sunlight.",
    simpleKannada:
      "ಚರ್ಮದ ಬೇಸಲ್ ಕೋಶಗಳಿಂದ ಆರಂಭವಾಗುವ ಒಂದು ವಿಧದ ಚರ್ಮದ ಕ್ಯಾನ್ಸರ್. ಇದು ಸಾಮಾನ್ಯವಾಗಿ ಸೂರ್ಯನ ಬೆಳಕಿಗೆ ಹೆಚ್ಚು ಒಡ್ಡಿಕೊಳ್ಳುವ ಚರ್ಮದ ಭಾಗಗಳಲ್ಲಿ ಕಾಣಿಸಿಕೊಳ್ಳುತ್ತದೆ.",
  },

  bkl: {
    code: "BKL",
    english: "Benign keratosis-like lesions",
    kannada: "ಹಾನಿಕರವಲ್ಲದ ಕೆರಾಟೋಸಿಸ್‌ನಂತಹ ಚರ್ಮದ ಬದಲಾವಣೆಗಳು",
    simpleEnglish:
      "A group of generally non-cancerous skin growths or changes that can look similar to keratosis.",
    simpleKannada:
      "ಸಾಮಾನ್ಯವಾಗಿ ಕ್ಯಾನ್ಸರ್ ಅಲ್ಲದ, ಕೆರಾಟೋಸಿಸ್‌ನಂತಹ ಕಾಣಿಸಿಕೊಳ್ಳುವ ಚರ್ಮದ ಬೆಳವಣಿಗೆಗಳು ಅಥವಾ ಬದಲಾವಣೆಗಳ ವರ್ಗ.",
  },

  df: {
    code: "DF",
    english: "Dermatofibroma",
    kannada: "ಡರ್ಮಟೋಫೈಬ್ರೋಮಾ",
    simpleEnglish:
      "A usually harmless, firm skin growth that often appears as a small raised bump.",
    simpleKannada:
      "ಸಾಮಾನ್ಯವಾಗಿ ಹಾನಿಕರವಲ್ಲದ, ಗಟ್ಟಿಯಾದ ಚರ್ಮದ ಬೆಳವಣಿಗೆ. ಇದು ಸಾಮಾನ್ಯವಾಗಿ ಚರ್ಮದ ಮೇಲೆ ಸಣ್ಣ ಗುಳ್ಳೆಯಂತೆ ಕಾಣಿಸಿಕೊಳ್ಳುತ್ತದೆ.",
  },

  mel: {
    code: "MEL",
    english: "Melanoma",
    kannada: "ಮೆಲನೋಮಾ",
    simpleEnglish:
      "A type of skin cancer that develops from pigment-producing cells called melanocytes.",
    simpleKannada:
      "ಚರ್ಮಕ್ಕೆ ಬಣ್ಣ ನೀಡುವ ಮೆಲನೋಸೈಟ್ ಎಂಬ ವರ್ಣಕ ಕೋಶಗಳಿಂದ ಉಂಟಾಗುವ ಒಂದು ವಿಧದ ಚರ್ಮದ ಕ್ಯಾನ್ಸರ್.",
  },

  nv: {
    code: "NV",
    english: "Melanocytic nevi",
    kannada: "ಮೆಲನೋಸೈಟಿಕ್ ನೆವಿ (ಸಾಮಾನ್ಯ ಮಚ್ಚೆ / ಮೋಲ್)",
    simpleEnglish:
      "Common moles formed from melanocytes, the pigment-producing cells in the skin. Most are harmless.",
    simpleKannada:
      "ಚರ್ಮಕ್ಕೆ ಬಣ್ಣ ನೀಡುವ ಮೆಲನೋಸೈಟ್ ಕೋಶಗಳಿಂದ ರೂಪುಗೊಳ್ಳುವ ಸಾಮಾನ್ಯ ಮಚ್ಚೆಗಳು ಅಥವಾ ಮೋಲ್‌ಗಳು. ಇವುಗಳಲ್ಲಿ ಬಹುತೇಕವು ಹಾನಿಕರವಲ್ಲ.",
  },

  vasc: {
    code: "VASC",
    english: "Vascular lesions",
    kannada: "ರಕ್ತನಾಳಗಳಿಗೆ ಸಂಬಂಧಿಸಿದ ಚರ್ಮದ ಬದಲಾವಣೆಗಳು",
    simpleEnglish:
      "Skin changes associated with blood vessels or vascular structures.",
    simpleKannada:
      "ಚರ್ಮದಲ್ಲಿರುವ ರಕ್ತನಾಳಗಳು ಅಥವಾ ರಕ್ತನಾಳಗಳಿಗೆ ಸಂಬಂಧಿಸಿದ ರಚನೆಗಳಿಂದ ಉಂಟಾಗುವ ಚರ್ಮದ ಬದಲಾವಣೆಗಳು.",
  },
};

const UI_TEXT = {
  en: {
    brandSubtitle: "Research & education",
    systemOnline: "AI system online",
    systemOffline: "AI system offline",

    eyebrow: "AI-ASSISTED IMAGE ANALYSIS",
    heroTitle: "Explore skin lesion",
    heroTitleAccent: "classification.",
    heroDescription:
      "Upload a dermoscopic image to see how the trained ResNet-18 model classifies it and which image regions contributed to its prediction.",

    feature1: "7-class classification",
    feature2: "GPU-accelerated inference",
    feature3: "Grad-CAM explanation",

    researchModel: "RESEARCH MODEL",
    trainedText:
      "Trained and evaluated on the HAM10000 dataset with leakage-safe lesion-level splits.",

    dropImage: "Drop your image here",
    browseImage: "or click to browse from your computer",
    fileLimit: "JPG, PNG or WEBP · Max 10 MB",
    processingLocal: "Images are processed by the local research application.",
    analyze: "Analyze image",
    analyzing: "Analyzing...",
    chooseAnother: "Choose another image",
    removeImage: "Remove image",

    backendOnline: "Backend connected",
    backendOffline: "Backend unavailable",
    backendHint: "Start the FastAPI backend to enable image analysis.",

    analysisComplete: "ANALYSIS COMPLETE",
    modelPrediction: "Model prediction",
    resultProduced: "The following result was produced by the trained classification model.",
    newAnalysis: "New analysis",

    uploadedImage: "UPLOADED IMAGE",
    original: "Original",
    predictedClass: "PREDICTED CLASS",
    classification: "Classification",
    modelConfidence: "Model confidence",
    modelProbability: "Model probability",
    topAlternative: "Top alternative",
    probabilityGap: "Probability gap",

    clearPreference: "Clear model preference",
    clearPreferenceText:
      "The model assigns substantially more probability to the predicted class than to the other available classes.",

    probabilityExplanation:
      "Model probability describes how the trained classifier distributes probability across its seven classes. It is not a measure of medical certainty.",

    classProbabilities: "Class probabilities",
    classes: "classes",
    showAll: "Show all 7 classes",
    showLess: "Show fewer classes",

    explainability: "EXPLAINABILITY",
    whereLooked: "Where did the model look?",
    gradcamDescription:
      "Grad-CAM highlights image regions associated with the selected prediction.",
    originalImage: "Original image",
    gradcamVisualization: "Grad-CAM visualization",
    higherActivation: "Higher activation",

    howToRead: "How to read this",
    gradcamExplanation:
      "Grad-CAM is an explanation technique that visualizes regions associated with the model's prediction. It does not identify a lesion or establish a diagnosis.",

    educationalTitle: "Educational and research use only",
    educationalText:
      "This application demonstrates an AI image classification model trained on HAM10000. Its output is not a medical diagnosis and should not be used to make healthcare decisions. If you have a skin lesion or health concern, consult a qualified healthcare professional.",

    aboutSystem: "ABOUT THE RESEARCH SYSTEM",
    insideModel: "Inside the model",
    aboutDescription:
      "A compact overview of the dataset, training approach, evaluation and explainability pipeline used in this project.",

    testAccuracy: "Test accuracy",
    macroF1: "Macro F1",
    macroRecall: "Macro recall",
    weightedF1: "Weighted F1",
    finalHeldOut: "Final held-out test set",
    acrossClasses: "Across all 7 classes",
    classBalanced: "Class-balanced sensitivity",
    supportWeighted: "Support-weighted performance",

    dataset: "DATASET",
    dataIntegrity: "DATA INTEGRITY",
    model: "MODEL",
    explainabilityLabel: "EXPLAINABILITY",

    hamTitle: "HAM10000",
    hamDescription:
      "The project uses the HAM10000 dermoscopic image dataset containing 10,015 images across seven diagnostic classes.",

    leakageTitle: "Leakage-safe splitting",
    leakageDescription:
      "Images belonging to the same lesion were kept within the same split to reduce the risk of lesion-level information leaking between training, validation and test data.",

    resnetTitle: "ResNet-18 transfer learning",
    resnetDescription:
      "An ImageNet-pretrained ResNet-18 was adapted for the seven-class HAM10000 classification task. The final checkpoint was selected using validation loss before final test evaluation.",

    gradcamTitle: "Grad-CAM",
    gradcamAbout:
      "Grad-CAM is applied to the final convolutional feature layer to visualize image regions associated with the selected prediction.",

    imagePreprocess: "Preprocess",
    classify: "Classify",
    explain: "Explain",
    upload: "Upload",
    imageValidation: "Image validation",
    resizeNormalize: "Resize & normalize",
    resnetInference: "ResNet-18 inference",
    gradcamVisualizationShort: "Grad-CAM visualization",

    limitation: "Important limitation",
    limitationText:
      "These metrics describe performance on the project's held-out HAM10000 test split. They should not be interpreted as clinical performance or evidence that the system can diagnose patients in real-world healthcare settings.",

    modelLabels: "MODEL LABEL",
    hamClass: "HAM10000 class",
    classificationCategory: "Classification category represented by the",
    localInference: "Local AI inference",
    researchInterface: "Research & education interface",

    language: "ಕನ್ನಡ",
    languageEnglish: "English",
    languageKannada: "ಕನ್ನಡ",

    validationEmpty: "Please select an image first.",
    validationType: "Please upload a JPG, JPEG, PNG, or WEBP image.",
    validationSize: "The image must be 10 MB or smaller.",
    predictionFailed: "Unable to analyze the image. Please check that the backend is running.",
  },

  kn: {
    brandSubtitle: "ಸಂಶೋಧನೆ ಮತ್ತು ಶಿಕ್ಷಣ",
    systemOnline: "AI ವ್ಯವಸ್ಥೆ ಸಕ್ರಿಯವಾಗಿದೆ",
    systemOffline: "AI ವ್ಯವಸ್ಥೆ ಲಭ್ಯವಿಲ್ಲ",

    eyebrow: "AI ಸಹಾಯಿತ ಚಿತ್ರ ವಿಶ್ಲೇಷಣೆ",
    heroTitle: "ಚರ್ಮದ ಬದಲಾವಣೆಗಳ",
    heroTitleAccent: "ವರ್ಗೀಕರಣವನ್ನು ನೋಡಿ.",
    heroDescription:
      "ಡರ್ಮೋಸ್ಕೋಪಿಕ್ ಚಿತ್ರವನ್ನು ಅಪ್‌ಲೋಡ್ ಮಾಡಿ. ತರಬೇತಿ ಪಡೆದ ResNet-18 ಮಾದರಿಯು ಅದನ್ನು ಯಾವ ವರ್ಗಕ್ಕೆ ಸೇರಿಸುತ್ತದೆ ಮತ್ತು ಯಾವ ಚಿತ್ರ ಭಾಗಗಳು ಅದರ ಫಲಿತಾಂಶಕ್ಕೆ ಹೆಚ್ಚು ಕೊಡುಗೆ ನೀಡಿವೆ ಎಂಬುದನ್ನು ನೋಡಿ.",

    feature1: "7 ವರ್ಗಗಳ ವರ್ಗೀಕರಣ",
    feature2: "GPU ವೇಗವರ್ಧಿತ ವಿಶ್ಲೇಷಣೆ",
    feature3: "Grad-CAM ವಿವರಣೆ",

    researchModel: "ಸಂಶೋಧನಾ ಮಾದರಿ",
    trainedText:
      "HAM10000 ಡೇಟಾಸೆಟ್‌ನಲ್ಲಿ ತರಬೇತಿ ಮತ್ತು ಮೌಲ್ಯಮಾಪನ ಮಾಡಲಾಗಿದೆ. ಒಂದೇ ಚರ್ಮದ ಬದಲಾವಣೆಗೆ ಸೇರಿದ ಚಿತ್ರಗಳನ್ನು ಒಂದೇ ಡೇಟಾ ವಿಭಾಗದಲ್ಲಿ ಇರಿಸಲಾಗಿದೆ.",

    dropImage: "ನಿಮ್ಮ ಚಿತ್ರವನ್ನು ಇಲ್ಲಿ ಬಿಡಿ",
    browseImage: "ಅಥವಾ ನಿಮ್ಮ ಕಂಪ್ಯೂಟರ್‌ನಿಂದ ಚಿತ್ರವನ್ನು ಆಯ್ಕೆಮಾಡಿ",
    fileLimit: "JPG, PNG ಅಥವಾ WEBP · ಗರಿಷ್ಠ 10 MB",
    processingLocal:
      "ಚಿತ್ರಗಳನ್ನು ಸ್ಥಳೀಯ ಸಂಶೋಧನಾ ಅಪ್ಲಿಕೇಶನ್‌ನಲ್ಲಿಯೇ ಸಂಸ್ಕರಿಸಲಾಗುತ್ತದೆ.",
    analyze: "ಚಿತ್ರವನ್ನು ವಿಶ್ಲೇಷಿಸಿ",
    analyzing: "ವಿಶ್ಲೇಷಿಸಲಾಗುತ್ತಿದೆ...",
    chooseAnother: "ಬೇರೆ ಚಿತ್ರ ಆಯ್ಕೆಮಾಡಿ",
    removeImage: "ಚಿತ್ರ ತೆಗೆದುಹಾಕಿ",

    backendOnline: "Backend ಸಂಪರ್ಕಗೊಂಡಿದೆ",
    backendOffline: "Backend ಲಭ್ಯವಿಲ್ಲ",
    backendHint:
      "ಚಿತ್ರ ವಿಶ್ಲೇಷಣೆಯನ್ನು ಸಕ್ರಿಯಗೊಳಿಸಲು FastAPI backend ಅನ್ನು ಚಾಲನೆ ಮಾಡಿ.",

    analysisComplete: "ವಿಶ್ಲೇಷಣೆ ಪೂರ್ಣಗೊಂಡಿದೆ",
    modelPrediction: "ಮಾದರಿಯ ಫಲಿತಾಂಶ",
    resultProduced:
      "ತರಬೇತಿ ಪಡೆದ ವರ್ಗೀಕರಣ ಮಾದರಿಯಿಂದ ಕೆಳಗಿನ ಫಲಿತಾಂಶವನ್ನು ಪಡೆಯಲಾಗಿದೆ.",
    newAnalysis: "ಹೊಸ ವಿಶ್ಲೇಷಣೆ",

    uploadedImage: "ಅಪ್‌ಲೋಡ್ ಮಾಡಿದ ಚಿತ್ರ",
    original: "ಮೂಲ ಚಿತ್ರ",
    predictedClass: "ಮಾದರಿ ಗುರುತಿಸಿದ ವರ್ಗ",
    classification: "ವರ್ಗೀಕರಣ",
    modelConfidence: "ಮಾದರಿಯ ವಿಶ್ವಾಸ ಪ್ರಮಾಣ",
    modelProbability: "ಮಾದರಿಯ ಸಾಧ್ಯತೆ",
    topAlternative: "ಮುಂದಿನ ಸಾಧ್ಯತೆಯ ವರ್ಗ",
    probabilityGap: "ಸಾಧ್ಯತೆಯ ವ್ಯತ್ಯಾಸ",

    clearPreference: "ಮಾದರಿಯ ಸ್ಪಷ್ಟ ಆದ್ಯತೆ",
    clearPreferenceText:
      "ಇತರ ಲಭ್ಯವಿರುವ ವರ್ಗಗಳಿಗೆ ಹೋಲಿಸಿದರೆ, ಮಾದರಿಯು ಗುರುತಿಸಿದ ವರ್ಗಕ್ಕೆ ಗಣನೀಯವಾಗಿ ಹೆಚ್ಚಿನ ಸಾಧ್ಯತೆಯನ್ನು ನೀಡಿದೆ.",

    probabilityExplanation:
      "ಮಾದರಿಯ ಸಾಧ್ಯತೆ ಎಂದರೆ ತರಬೇತಿ ಪಡೆದ ವರ್ಗೀಕರಣ ಮಾದರಿಯು ತನ್ನ ಏಳು ವರ್ಗಗಳ ನಡುವೆ ಸಾಧ್ಯತೆಯನ್ನು ಹೇಗೆ ಹಂಚುತ್ತದೆ ಎಂಬುದು. ಇದು ವೈದ್ಯಕೀಯ ಖಚಿತತೆಯನ್ನು ಸೂಚಿಸುವುದಿಲ್ಲ.",

    classProbabilities: "ವರ್ಗಗಳ ಸಾಧ್ಯತೆಗಳು",
    classes: "ವರ್ಗಗಳು",
    showAll: "ಎಲ್ಲಾ 7 ವರ್ಗಗಳನ್ನು ತೋರಿಸಿ",
    showLess: "ಕಡಿಮೆ ವರ್ಗಗಳನ್ನು ತೋರಿಸಿ",

    explainability: "ವಿವರಣಾತ್ಮಕ ವಿಶ್ಲೇಷಣೆ",
    whereLooked: "ಮಾದರಿಯ ಗಮನ ಯಾವ ಭಾಗದಲ್ಲಿತ್ತು?",
    gradcamDescription:
      "Grad-CAM ಮಾದರಿಯ ಆಯ್ಕೆಯ ಫಲಿತಾಂಶಕ್ಕೆ ಸಂಬಂಧಿಸಿದ ಚಿತ್ರ ಭಾಗಗಳನ್ನು ಹೈಲೈಟ್ ಮಾಡುತ್ತದೆ.",
    originalImage: "ಮೂಲ ಚಿತ್ರ",
    gradcamVisualization: "Grad-CAM ದೃಶ್ಯೀಕರಣ",
    higherActivation: "ಹೆಚ್ಚಿನ ಸಕ್ರಿಯತೆ",

    howToRead: "ಇದನ್ನು ಹೇಗೆ ಅರ್ಥಮಾಡಿಕೊಳ್ಳಬೇಕು?",
    gradcamExplanation:
      "Grad-CAM ಎಂಬುದು ಮಾದರಿಯ ಫಲಿತಾಂಶಕ್ಕೆ ಸಂಬಂಧಿಸಿದ ಚಿತ್ರ ಪ್ರದೇಶಗಳನ್ನು ದೃಶ್ಯವಾಗಿ ತೋರಿಸುವ ವಿವರಣಾ ವಿಧಾನವಾಗಿದೆ. ಇದು ಚರ್ಮದ ಬದಲಾವಣೆಯನ್ನು ಸ್ವತಃ ಗುರುತಿಸುವುದಿಲ್ಲ ಮತ್ತು ವೈದ್ಯಕೀಯ ರೋಗನಿರ್ಣಯವನ್ನು ನೀಡುವುದಿಲ್ಲ.",

    educationalTitle: "ಶೈಕ್ಷಣಿಕ ಮತ್ತು ಸಂಶೋಧನಾ ಬಳಕೆಗೆ ಮಾತ್ರ",
    educationalText:
      "ಈ ಅಪ್ಲಿಕೇಶನ್ HAM10000 ಡೇಟಾಸೆಟ್‌ನಲ್ಲಿ ತರಬೇತಿ ಪಡೆದ AI ಚಿತ್ರ ವರ್ಗೀಕರಣ ಮಾದರಿಯನ್ನು ಪ್ರದರ್ಶಿಸುತ್ತದೆ. ಇದರ ಫಲಿತಾಂಶವು ವೈದ್ಯಕೀಯ ರೋಗನಿರ್ಣಯವಲ್ಲ ಮತ್ತು ಆರೋಗ್ಯ ಸಂಬಂಧಿತ ನಿರ್ಧಾರಗಳನ್ನು ತೆಗೆದುಕೊಳ್ಳಲು ಬಳಸಬಾರದು. ಚರ್ಮದಲ್ಲಿ ಯಾವುದೇ ಬದಲಾವಣೆ ಅಥವಾ ಆರೋಗ್ಯದ ಬಗ್ಗೆ ಆತಂಕವಿದ್ದರೆ, ಅರ್ಹ ವೈದ್ಯಕೀಯ ತಜ್ಞರನ್ನು ಸಂಪರ್ಕಿಸಿ.",

    aboutSystem: "ಸಂಶೋಧನಾ ವ್ಯವಸ್ಥೆಯ ಬಗ್ಗೆ",
    insideModel: "ಮಾದರಿಯ ಒಳನೋಟ",
    aboutDescription:
      "ಈ ಯೋಜನೆಯಲ್ಲಿ ಬಳಸಿರುವ ಡೇಟಾಸೆಟ್, ತರಬೇತಿ ವಿಧಾನ, ಮೌಲ್ಯಮಾಪನ ಮತ್ತು ವಿವರಣಾತ್ಮಕ ವಿಶ್ಲೇಷಣಾ ಪ್ರಕ್ರಿಯೆಯ ಸಂಕ್ಷಿಪ್ತ ಮಾಹಿತಿ.",

    testAccuracy: "ಪರೀಕ್ಷಾ ನಿಖರತೆ",
    macroF1: "Macro F1",
    macroRecall: "Macro recall",
    weightedF1: "Weighted F1",
    finalHeldOut: "ಅಂತಿಮ ಪರೀಕ್ಷಾ ಡೇಟಾ",
    acrossClasses: "ಎಲ್ಲಾ 7 ವರ್ಗಗಳ ಮೇಲೆ",
    classBalanced: "ವರ್ಗ-ಸಮತೋಲಿತ ಸಂವೇದನಾಶೀಲತೆ",
    supportWeighted: "ಡೇಟಾ ಪ್ರಮಾಣ ಆಧಾರಿತ ಕಾರ್ಯಕ್ಷಮತೆ",

    dataset: "ಡೇಟಾಸೆಟ್",
    dataIntegrity: "ಡೇಟಾ ಸಮಗ್ರತೆ",
    model: "ಮಾದರಿ",
    explainabilityLabel: "ವಿವರಣಾತ್ಮಕ ವಿಶ್ಲೇಷಣೆ",

    hamTitle: "HAM10000",
    hamDescription:
      "ಈ ಯೋಜನೆಯಲ್ಲಿ ಏಳು ರೋಗನಿರ್ಣಯ ವರ್ಗಗಳನ್ನು ಒಳಗೊಂಡಿರುವ 10,015 ಡರ್ಮೋಸ್ಕೋಪಿಕ್ ಚಿತ್ರಗಳ HAM10000 ಡೇಟಾಸೆಟ್ ಬಳಸಲಾಗಿದೆ.",

    leakageTitle: "ಮಾಹಿತಿ ಸೋರಿಕೆ ತಪ್ಪಿಸಿದ ವಿಭಜನೆ",
    leakageDescription:
      "ಒಂದೇ ಚರ್ಮದ ಬದಲಾವಣೆಗೆ ಸೇರಿದ ಚಿತ್ರಗಳನ್ನು ಒಂದೇ ವಿಭಾಗದಲ್ಲಿ ಇರಿಸಲಾಗಿದೆ. ಇದರಿಂದ ತರಬೇತಿ, validation ಮತ್ತು test ಡೇಟಾಗಳ ನಡುವೆ ಒಂದೇ lesion‌ನ ಮಾಹಿತಿಯ ಸೋರಿಕೆಯ ಅಪಾಯ ಕಡಿಮೆಯಾಗುತ್ತದೆ.",

    resnetTitle: "ResNet-18 ವರ್ಗಾವಣೆ ಕಲಿಕೆ",
    resnetDescription:
      "ImageNet‌ನಲ್ಲಿ ಪೂರ್ವ-ತರಬೇತಿ ಪಡೆದ ResNet-18 ಅನ್ನು HAM10000‌ನ ಏಳು ವರ್ಗಗಳ ವರ್ಗೀಕರಣ ಕಾರ್ಯಕ್ಕೆ ಹೊಂದಿಸಲಾಗಿದೆ. ಅಂತಿಮ test ಮೌಲ್ಯಮಾಪನಕ್ಕೂ ಮೊದಲು validation loss ಆಧರಿಸಿ ಅಂತಿಮ checkpoint ಆಯ್ಕೆ ಮಾಡಲಾಗಿದೆ.",

    gradcamTitle: "Grad-CAM",
    gradcamAbout:
      "ಆಯ್ಕೆ ಮಾಡಲಾದ ಫಲಿತಾಂಶಕ್ಕೆ ಸಂಬಂಧಿಸಿದ ಚಿತ್ರ ಪ್ರದೇಶಗಳನ್ನು ದೃಶ್ಯೀಕರಿಸಲು ಕೊನೆಯ convolutional feature layer ಮೇಲೆ Grad-CAM ಬಳಸಲಾಗಿದೆ.",

    imagePreprocess: "ಪೂರ್ವಸಂಸ್ಕರಣೆ",
    classify: "ವರ್ಗೀಕರಣ",
    explain: "ವಿವರಣೆ",
    upload: "ಅಪ್‌ಲೋಡ್",
    imageValidation: "ಚಿತ್ರ ಪರಿಶೀಲನೆ",
    resizeNormalize: "ಗಾತ್ರ ಬದಲಾವಣೆ ಮತ್ತು ಸಾಮಾನ್ಯೀಕರಣ",
    resnetInference: "ResNet-18 ವಿಶ್ಲೇಷಣೆ",
    gradcamVisualizationShort: "Grad-CAM ದೃಶ್ಯೀಕರಣ",

    limitation: "ಪ್ರಮುಖ ಮಿತಿ",
    limitationText:
      "ಈ ಅಂಕಿಅಂಶಗಳು ಯೋಜನೆಯ ಪ್ರತ್ಯೇಕವಾಗಿ ಕಾಯ್ದಿರಿಸಿದ HAM10000 test split‌ನ ಕಾರ್ಯಕ್ಷಮತೆಯನ್ನು ಮಾತ್ರ ತೋರಿಸುತ್ತವೆ. ಇವುಗಳನ್ನು ವೈದ್ಯಕೀಯ ಕಾರ್ಯಕ್ಷಮತೆ ಎಂದು ಪರಿಗಣಿಸಬಾರದು ಅಥವಾ ನೈಜ ಆರೋಗ್ಯ ಸೇವಾ ಪರಿಸರದಲ್ಲಿ ರೋಗನಿರ್ಣಯ ಮಾಡುವ ಸಾಮರ್ಥ್ಯಕ್ಕೆ ಸಾಕ್ಷಿ ಎಂದು ಅರ್ಥೈಸಬಾರದು.",

    modelLabels: "ಮಾದರಿ ವರ್ಗ",
    hamClass: "HAM10000 ವರ್ಗ",
    classificationCategory: "ಈ ವರ್ಗವು ಪ್ರತಿನಿಧಿಸುವ ವರ್ಗೀಕರಣ:",
    localInference: "ಸ್ಥಳೀಯ AI ವಿಶ್ಲೇಷಣೆ",
    researchInterface: "ಸಂಶೋಧನೆ ಮತ್ತು ಶಿಕ್ಷಣದ ಇಂಟರ್ಫೇಸ್",

    language: "English",
    languageEnglish: "English",
    languageKannada: "ಕನ್ನಡ",

    validationEmpty: "ಮೊದಲು ಒಂದು ಚಿತ್ರವನ್ನು ಆಯ್ಕೆಮಾಡಿ.",
    validationType: "JPG, JPEG, PNG ಅಥವಾ WEBP ಚಿತ್ರವನ್ನು ಅಪ್‌ಲೋಡ್ ಮಾಡಿ.",
    validationSize: "ಚಿತ್ರದ ಗಾತ್ರ 10 MB ಅಥವಾ ಅದಕ್ಕಿಂತ ಕಡಿಮೆ ಇರಬೇಕು.",
    predictionFailed:
      "ಚಿತ್ರವನ್ನು ವಿಶ್ಲೇಷಿಸಲು ಸಾಧ್ಯವಾಗಲಿಲ್ಲ. Backend ಚಾಲನೆಯಲ್ಲಿದೆಯೇ ಎಂದು ಪರಿಶೀಲಿಸಿ.",
  },
};

function formatPercent(value) {
  const number = Number(value || 0) * 100;

  if (number >= 99.995) {
    return "100.00%";
  }

  if (number >= 10) {
    return `${number.toFixed(2)}%`;
  }

  return `${number.toFixed(2)}%`;
}

function getClassInfo(className) {
  return (
    CLASS_INFO[className] || {
      code: className?.toUpperCase() || "—",
      english: className || "Unknown",
      kannada: className || "Unknown",
      simpleEnglish: "",
      simpleKannada: "",
    }
  );
}

export default function ClassificationDashboard() {
  const { language, health, classification } = useDashboardState();
  const { file: selectedFile, previewUrl, result, error, busy: isAnalyzing, select, clear, predict } = classification;
  const t = UI_TEXT[language];
  const backendOnline = Boolean(health.data?.model_loaded);
  const [isDragging, setIsDragging] = useState(false);
  const [showAllClasses, setShowAllClasses] = useState(false);
  const resultsRef = useRef(null);
  const scrollOnResult = useRef(false);

  useEffect(() => {
    if (result && scrollOnResult.current) {
      resultsRef.current?.scrollIntoView({ block: "start" });
      scrollOnResult.current = false;
    }
  }, [result]);

  function handleFile(file) {
    if (file) select(file, t);
  }

  function handleFileInput(event) {
    handleFile(event.target.files?.[0]);
    event.target.value = "";
  }

  function handleDrop(event) {
    event.preventDefault();
    setIsDragging(false);
    handleFile(event.dataTransfer.files?.[0]);
  }

  function analyzeImage() {
    setShowAllClasses(false);
    scrollOnResult.current = true;
    predict(t);
  }

  const removeFile = clear;
  function resetAnalysis() {
    clear();
    window.scrollTo(0, 0);
  }

  const predictedInfo = result
    ? getClassInfo(result.predicted_class)
    : null;

  const probabilities = result
    ? Object.entries(result.probabilities || {}).sort(
        ([, first], [, second]) => second - first,
      )
    : [];

  const visibleProbabilities = showAllClasses
    ? probabilities
    : probabilities.slice(0, 4);

  const topAlternative = probabilities.find(
    ([className]) => className !== result?.predicted_class,
  );

  const probabilityGap = topAlternative
    ? Number(result.confidence || 0) - Number(topAlternative[1] || 0)
    : 0;

  const confidencePercentage = Math.max(
    0,
    Math.min(100, Number(result?.confidence || 0) * 100),
  );

  const confidenceCircumference = 2 * Math.PI * 42;

  const confidenceOffset =
    confidenceCircumference -
    (confidencePercentage / 100) * confidenceCircumference;

  return (
      <div className="classification-dashboard">
        <section className="hero-section">
          <div className="container hero-grid">
            <div className="hero-copy">
              <div className="eyebrow">
                <Sparkles size={14} />
                {t.eyebrow}
              </div>

              <h1>
                {t.heroTitle}
                <span>{t.heroTitleAccent}</span>
              </h1>

              <p className="hero-description">
                {t.heroDescription}
              </p>

              <div className="feature-list">
                <div className="feature-item">
                  <CheckCircle2 size={15} />
                  {t.feature1}
                </div>

                <div className="feature-item">
                  <CheckCircle2 size={15} />
                  {t.feature2}
                </div>

                <div className="feature-item">
                  <CheckCircle2 size={15} />
                  {t.feature3}
                </div>
              </div>
            </div>

            <div className="model-card">
              <div className="model-icon">
                <FlaskConical size={20} />
              </div>

              <div>
                <span className="card-kicker">{t.researchModel}</span>
                <h2>ResNet-18</h2>
                <p>{t.trainedText}</p>
              </div>
            </div>
          </div>

          <div className="container">
            <div className="upload-section">
              <div
                className={`upload-card ${
                  isDragging ? "upload-card-dragging" : ""
                }`}
                onDragOver={(event) => {
                  event.preventDefault();
                  setIsDragging(true);
                }}
                onDragLeave={() => setIsDragging(false)}
                onDrop={handleDrop}
              >
                {!selectedFile ? (
                  <label className="upload-dropzone">
                    <input
                      className="hidden-input"
                      type="file"
                      accept=".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp"
                      onChange={handleFileInput}
                    />

                    <span className="upload-icon">
                      <Upload size={24} />
                    </span>

                    <span className="upload-title">
                      {t.dropImage}
                    </span>

                    <span className="upload-description">
                      {t.browseImage}
                    </span>

                    <span className="upload-limit">
                      {t.fileLimit}
                    </span>
                  </label>
                ) : (
                  <div className="selected-file">
                    <div className="selected-preview">
                      <img
                        src={previewUrl}
                        alt={language === "kn" ? "ಆಯ್ಕೆ ಮಾಡಿದ ಚಿತ್ರ" : "Selected image"}
                      />
                    </div>

                    <div className="selected-details">
                      <div className="selected-file-label">
                        <FileImage size={14} />
                        {t.uploadedImage}
                      </div>

                      <h3>{selectedFile.name}</h3>

                      <p>
                        {(selectedFile.size / (1024 * 1024)).toFixed(2)} MB
                      </p>

                      <div className="selected-actions">
                        <button
                          className="primary-button"
                          type="button"
                          onClick={analyzeImage}
                          disabled={isAnalyzing}
                        >
                          {isAnalyzing ? (
                            <>
                              <RefreshCw size={14} className="spin" />
                              {t.analyzing}
                            </>
                          ) : (
                            <>
                              <Activity size={14} />
                              {t.analyze}
                            </>
                          )}
                        </button>

                        <button
                          className="icon-button"
                          type="button"
                          onClick={removeFile}
                          title={t.removeImage}
                          disabled={isAnalyzing}
                        >
                          <X size={16} />
                        </button>
                      </div>
                    </div>
                  </div>
                )}
              </div>

              {!selectedFile && (
                <div className="upload-footer">
                  <div className="privacy-note">
                    <ShieldAlert size={14} />
                    {t.processingLocal}
                  </div>

                  <button
                    className="primary-button"
                    type="button"
                    disabled
                  >
                    <Activity size={14} />
                    {t.analyze}
                  </button>
                </div>
              )}

              {!backendOnline && (
                <div className="backend-hint">
                  <AlertCircle size={13} />
                  {t.backendHint}
                </div>
              )}

              {error && (
                <div className="error-message">
                  <AlertCircle size={15} />
                  {error}
                </div>
              )}
            </div>
          </div>
        </section>

        {result && predictedInfo && (
          <section className="results-section" ref={resultsRef}>
            <div className="container">
              <div className="results-heading">
                <div>
                  <div className="eyebrow">
                    <Activity size={14} />
                    {t.analysisComplete}
                  </div>

                  <h2>{t.modelPrediction}</h2>

                  <p>{t.resultProduced}</p>
                </div>

                <button
                  className="secondary-button"
                  type="button"
                  onClick={resetAnalysis}
                >
                  <RefreshCw size={14} />
                  {t.newAnalysis}
                </button>
              </div>

              <div className="prediction-grid">
                <div className="result-card">
                  <div className="result-card-header">
                    <div>
                      <span className="card-kicker">
                        {t.uploadedImage}
                      </span>
                      <h3>{t.original}</h3>
                    </div>

                    <div className="small-card-icon">
                      <FileImage size={17} />
                    </div>
                  </div>

                  <div className="original-image-wrapper">
                    <img
                      className="result-image"
                      src={previewUrl}
                      alt={language === "kn" ? "ಅಪ್‌ಲೋಡ್ ಮಾಡಿದ ಮೂಲ ಚಿತ್ರ" : "Uploaded original"}
                    />
                  </div>

                  <div className="image-file-name">
                    {selectedFile?.name}
                  </div>
                </div>

                <div className="result-card prediction-card">
                  <div className="result-card-header">
                    <div>
                      <span className="card-kicker">
                        {t.predictedClass}
                      </span>
                      <h3>{t.classification}</h3>
                    </div>

                    <div className="success-icon">
                      <CheckCircle2 size={17} />
                    </div>
                  </div>

                  <div className="prediction-main">
                    <div>
                      <div className="prediction-class">
                        {predictedInfo.code}
                      </div>

                      <div className="prediction-name">
                        {language === "kn"
                          ? predictedInfo.kannada
                          : predictedInfo.english}
                      </div>
                    </div>

                    <div className="confidence-ring">
                      <svg viewBox="0 0 100 100">
                        <circle
                          className="confidence-ring-track"
                          cx="50"
                          cy="50"
                          r="42"
                        />

                        <circle
                          className="confidence-ring-progress"
                          cx="50"
                          cy="50"
                          r="42"
                          strokeDasharray={confidenceCircumference}
                          strokeDashoffset={confidenceOffset}
                        />
                      </svg>

                      <div className="confidence-ring-content">
                        <strong>
                          {formatPercent(result.confidence)}
                        </strong>

                        <span>{t.modelConfidence}</span>
                      </div>
                    </div>
                  </div>

                  <div className="confidence-section">
                    <div className="confidence-heading">
                      <span>{t.modelProbability}</span>
                      <strong>
                        {formatPercent(result.confidence)}
                      </strong>
                    </div>

                    <div className="confidence-bar">
                      <div
                        className="confidence-fill"
                        style={{
                          width: `${confidencePercentage}%`,
                        }}
                      />
                    </div>
                  </div>

                  {topAlternative && (
                    <div className="model-comparison">
                      <div className="model-comparison-row">
                        <span>{t.topAlternative}</span>

                        <strong>
                          {getClassInfo(topAlternative[0]).code}
                        </strong>

                        <span>
                          {formatPercent(topAlternative[1])}
                        </span>
                      </div>

                      <div className="model-comparison-row">
                        <span>{t.probabilityGap}</span>

                        <strong>{formatPercent(probabilityGap)}</strong>

                        <span>
                          {language === "kn"
                            ? "ಮುಂದಿನ ವರ್ಗಕ್ಕಿಂತ"
                            : "vs. top alternative"}
                        </span>
                      </div>
                    </div>
                  )}

                  <div className="prediction-timing">
                    <div className="timing-heading">
                      <span className="card-kicker">
                        {language === "kn"
                          ? "ಕಾರ್ಯಕ್ಷಮತೆ"
                          : "PREDICTION PERFORMANCE"}
                      </span>
                    </div>

                    <div className="timing-metrics">
                      <div className="timing-metric">
                        <span>
                          {language === "kn"
                            ? "ಮಾದರಿ ಇನ್ಫರೆನ್ಸ್ ಸಮಯ"
                            : "Model inference time"}
                        </span>
                        <strong>
                          {Number(result.inference_time_ms ?? 0).toFixed(2)} ms
                        </strong>
                      </div>

                      <div className="timing-metric">
                        <span>
                          {language === "kn"
                            ? "ಒಟ್ಟು ಪ್ರಕ್ರಿಯೆ ಸಮಯ"
                            : "Total processing time"}
                        </span>
                        <strong>
                          {Number(result.total_processing_time_ms ?? 0).toFixed(2)} ms
                        </strong>
                      </div>
                    </div>
                  </div>

                  <div className="confidence-note">
                    <Info size={14} />

                    <div>
                      <strong>{t.clearPreference}</strong>
                      <span>{t.clearPreferenceText}</span>
                    </div>
                  </div>

                  <div className="confidence-note">
                    <Info size={14} />

                    <div>
                      <span>{t.probabilityExplanation}</span>
                    </div>
                  </div>
                </div>
              </div>

              {result.image_quality && (
                <section className="dash-panel">
                  <h3>{language === "kn" ? "?????? ???????? ????????" : "Heuristic image quality screening"}</h3>
                  <p>{language === "kn" ? "? ??????? ?????????????????. ???????? ?????????????????? ???????????????." : "Unvalidated research thresholds. These checks cannot establish clinical reliability."}</p>
                  <p>{result.image_quality.width} ? {result.image_quality.height} px ? {language === "kn" ? "?????" : "Brightness"} {result.image_quality.brightness.toFixed(1)}/255 ? {language === "kn" ? "????????" : "Contrast"} {result.image_quality.contrast.toFixed(1)} ? Laplacian {result.image_quality.laplacian_variance.toFixed(1)} ? {language === "kn" ? "????????" : "Overexposed"} {result.image_quality.overexposed_percent.toFixed(2)}%</p>
                  <details>
                    <summary>{language === "kn" ? "???????" : "Thresholds"}</summary>
                    <p>{language === "kn" ? "?????? ??? 224 px; ??????????? ???????? ?65; ????? 40?215; ??????????? ?20; ???????? ?15%; ??????? ?60%." : "Minimum side 224 px, Laplacian variance ?65, brightness 40?215, contrast ?20, overexposure ?15%, confidence ?60%. Image intensity is sampled at up to 512 px."}</p>
                  </details>
                  {Object.values(result.image_quality.flags).some(Boolean) && (
                    <ul role="status">
                      {Object.entries(result.image_quality.flags).filter(([, flagged]) => flagged).map(([key]) => (
                        <li key={key}>{(language === "kn" ? {
                          resolution: "????? ??????????", blur: "????? ?????????????", brightness: "?????? ????? ????? ?????",
                          contrast: "????? ???????????", overexposure: "?????? ?????", confidence: "?????? ??? 60% ?????? ?????",
                        } : {
                          resolution: "Shortest side under 224 px", blur: "Possible blur", brightness: "Mean brightness outside 40?215",
                          contrast: "Low contrast", overexposure: "More than 15% near-white pixels", confidence: "Model score below 60%",
                        })[key]}</li>
                      ))}
                    </ul>
                  )}
                </section>
              )}

              <div className="probability-card">
                <div className="section-heading">
                  <div>
                    <span className="card-kicker">
                      {language === "kn" ? "ಮಾದರಿಯ ಫಲಿತಾಂಶ" : "MODEL OUTPUT"}
                    </span>

                    <h3>{t.classProbabilities}</h3>
                  </div>

                  <span className="probability-count">
                    7 {t.classes}
                  </span>
                </div>

                <div className="probability-list">
                  {visibleProbabilities.map(([className, probability]) => {
                    const info = getClassInfo(className);
                    const isActive =
                      className === result.predicted_class;

                    return (
                      <div
                        className="probability-row"
                        key={className}
                      >
                        <div className="probability-label">
                          <span
                            className={`probability-code ${
                              isActive
                                ? "probability-code-active"
                                : ""
                            }`}
                          >
                            {info.code}
                          </span>

                          <span className="probability-name">
                            {language === "kn"
                              ? info.kannada
                              : info.english}
                          </span>
                        </div>

                        <div className="probability-track">
                          <div
                            className={`probability-fill ${
                              isActive
                                ? "probability-fill-active"
                                : ""
                            }`}
                            style={{
                              width: `${Math.max(
                                0.4,
                                Number(probability) * 100,
                              )}%`,
                            }}
                          />
                        </div>

                        <span className="probability-value">
                          {formatPercent(probability)}
                        </span>
                      </div>
                    );
                  })}
                </div>

                <button
                  className="show-classes-button"
                  type="button"
                  onClick={() =>
                    setShowAllClasses((current) => !current)
                  }
                >
                  {showAllClasses ? t.showLess : t.showAll}

                  <ChevronDown
                    size={14}
                    className={
                      showAllClasses ? "chevron-open" : ""
                    }
                  />
                </button>
              </div>

              <div className="explainability-card">
                <div className="explainability-heading">
                  <div className="explainability-title-wrap">
                    <div className="explainability-icon">
                      <Sparkles size={20} />
                    </div>

                    <div>
                      <span className="card-kicker">
                        {t.explainability}
                      </span>

                      <h3>{t.whereLooked}</h3>

                      <p>{t.gradcamDescription}</p>
                    </div>
                  </div>
                </div>

                <div className="gradcam-grid">
                  <div className="gradcam-panel">
                    <div className="gradcam-panel-label">
                      <span>{t.originalImage}</span>
                    </div>

                    <img
                      className="gradcam-image"
                      src={previewUrl}
                      alt={
                        language === "kn"
                          ? "ಮೂಲ ಚರ್ಮದ ಚಿತ್ರ"
                          : "Original skin image"
                      }
                    />
                  </div>

                  <div className="gradcam-panel">
                    <div className="gradcam-panel-label">
                      <span>{t.gradcamVisualization}</span>

                      <span className="heat-indicator">
                        <span />
                        {t.higherActivation}
                      </span>
                    </div>

                    <img
                      className="gradcam-image"
                      src={`${API_BASE_URL}${result.gradcam_url}`}
                      alt={
                        language === "kn"
                          ? "Grad-CAM ದೃಶ್ಯೀಕರಣ"
                          : "Grad-CAM visualization"
                      }
                    />
                  </div>
                </div>

                <div className="gradcam-note">
                  <Sparkles size={14} />

                  <div>
                    <strong>{t.howToRead}:</strong>
                    {t.gradcamExplanation}
                  </div>
                </div>
              </div>

              <div className="disclaimer-card">
                <div className="disclaimer-icon">
                  <ShieldAlert size={18} />
                </div>

                <div>
                  <h3>{t.educationalTitle}</h3>
                  <p>{t.educationalText}</p>
                </div>
              </div>
            </div>
          </section>
        )}

        <section className="about-section">
          <div className="container">
            <div className="about-header">
              <div className="eyebrow">
                <FlaskConical size={14} />
                {t.aboutSystem}
              </div>

              <h2>{t.insideModel}</h2>

              <p>{t.aboutDescription}</p>
            </div>

            <div className="about-stats">
              <div className="about-stat">
                <span>{t.testAccuracy}</span>
                <strong>81.76%</strong>
                <small>{t.finalHeldOut}</small>
              </div>

              <div className="about-stat">
                <span>{t.macroF1}</span>
                <strong>66.24%</strong>
                <small>{t.acrossClasses}</small>
              </div>

              <div className="about-stat">
                <span>{t.macroRecall}</span>
                <strong>63.90%</strong>
                <small>{t.classBalanced}</small>
              </div>

              <div className="about-stat">
                <span>{t.weightedF1}</span>
                <strong>81.45%</strong>
                <small>{t.supportWeighted}</small>
              </div>
            </div>

            <div className="about-grid">
              <div className="about-card">
                <div className="about-card-icon">
                  <Leaf size={18} />
                </div>

                <div>
                  <span className="card-kicker">{t.dataset}</span>
                  <h3>{t.hamTitle}</h3>

                  <p>{t.hamDescription}</p>

                  <div className="about-tags">
                    <span>10,015 images</span>
                    <span>7 classes</span>
                    <span>7,470 lesions</span>
                  </div>
                </div>
              </div>

              <div className="about-card">
                <div className="about-card-icon">
                  <Activity size={18} />
                </div>

                <div>
                  <span className="card-kicker">
                    {t.dataIntegrity}
                  </span>

                  <h3>{t.leakageTitle}</h3>

                  <p>{t.leakageDescription}</p>

                  <div className="about-tags">
                    <span>Train 69.71%</span>
                    <span>Validation 15.30%</span>
                    <span>Test 15.00%</span>
                  </div>
                </div>
              </div>

              <div className="about-card">
                <div className="about-card-icon">
                  <FlaskConical size={18} />
                </div>

                <div>
                  <span className="card-kicker">{t.model}</span>

                  <h3>{t.resnetTitle}</h3>

                  <p>{t.resnetDescription}</p>

                  <div className="about-tags">
                    <span>ImageNet pretrained</span>
                    <span>224 × 224 input</span>
                    <span>7 outputs</span>
                  </div>
                </div>
              </div>

              <div className="about-card">
                <div className="about-card-icon">
                  <Sparkles size={18} />
                </div>

                <div>
                  <span className="card-kicker">
                    {t.explainabilityLabel}
                  </span>

                  <h3>{t.gradcamTitle}</h3>

                  <p>{t.gradcamAbout}</p>

                  <div className="about-tags">
                    <span>Visual explanation</span>
                    <span>Model attention</span>
                    <span>Post-hoc analysis</span>
                  </div>
                </div>
              </div>
            </div>

            <div className="pipeline-card">
              <div className="pipeline-header">
                <span className="card-kicker">
                  {language === "kn"
                    ? "ವ್ಯವಸ್ಥೆಯ ಪ್ರಕ್ರಿಯೆ"
                    : "SYSTEM PIPELINE"}
                </span>

                <h3>
                  {language === "kn"
                    ? "ಚಿತ್ರದಿಂದ ವಿವರಣೆಯವರೆಗೆ"
                    : "From image to explanation"}
                </h3>
              </div>

              <div className="pipeline">
                <div className="pipeline-step">
                  <div className="pipeline-number">01</div>

                  <strong>{t.upload}</strong>
                  <span>{t.imageValidation}</span>
                </div>

                <div className="pipeline-line" />

                <div className="pipeline-step">
                  <div className="pipeline-number">02</div>

                  <strong>{t.imagePreprocess}</strong>
                  <span>{t.resizeNormalize}</span>
                </div>

                <div className="pipeline-line" />

                <div className="pipeline-step">
                  <div className="pipeline-number">03</div>

                  <strong>{t.classify}</strong>
                  <span>{t.resnetInference}</span>
                </div>

                <div className="pipeline-line" />

                <div className="pipeline-step">
                  <div className="pipeline-number">04</div>

                  <strong>{t.explain}</strong>
                  <span>{t.gradcamVisualizationShort}</span>
                </div>
              </div>
            </div>

            <div className="about-note">
              <Info size={14} />

              <div>
                <strong>{t.limitation}:</strong>
                {t.limitationText}
              </div>
            </div>
          </div>
        </section>

        <section className="class-reference-section">
          <div className="container">
            <div className="about-header">
              <div className="eyebrow">
                <Microscope size={14} />
                {language === "kn"
                  ? "ವರ್ಗಗಳ ಸರಳ ವಿವರಣೆ"
                  : "CLASS REFERENCE"}
              </div>

              <h2>
                {language === "kn"
                  ? "ಈ ವರ್ಗಗಳ ಅರ್ಥವೇನು?"
                  : "What do these classes mean?"}
              </h2>

              <p>
                {language === "kn"
                  ? "ಕೆಳಗಿನ ವಿವರಣೆಗಳು ಸಾಮಾನ್ಯ ತಿಳುವಳಿಕೆಗಾಗಿ ಮಾತ್ರ. ಇವು ವೈದ್ಯಕೀಯ ರೋಗನಿರ್ಣಯವಲ್ಲ."
                  : "These short descriptions are provided for general understanding and are not medical diagnoses."}
              </p>
            </div>

            <div className="about-grid">
              {Object.entries(CLASS_INFO).map(([className, info]) => (
                <div className="about-card" key={className}>
                  <div className="about-card-icon">
                    <span
                      style={{
                        fontSize: "10px",
                        fontWeight: 800,
                        color: "#078c4c",
                      }}
                    >
                      {info.code}
                    </span>
                  </div>

                  <div>
                    <span className="card-kicker">
                      {t.modelLabels}
                    </span>

                    <h3>
                      {language === "kn"
                        ? info.kannada
                        : info.english}
                    </h3>

                    <p>
                      {language === "kn"
                        ? info.simpleKannada
                        : info.simpleEnglish}
                    </p>

                    <div className="about-tags">
                      <span>{info.code}</span>
                      <span>{t.hamClass}</span>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          </div>
        </section>
      </div>
  );
}
