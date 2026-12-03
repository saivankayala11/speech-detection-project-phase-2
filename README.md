# Speech Detection Project - Phase 2

## Project summary

This project explores **emotion recognition from speech**. Its main research question is whether audio-derived features can be used to classify an utterance into an emotion category, and how recurrent neural networks and federated learning perform on that task. The repository is a collection of research notebooks and experimental scripts, not yet a packaged, end-user application.

### Goal

The intended end goal is a reproducible speech-emotion recognition workflow that can learn from labeled speech, evaluate its predictions, and investigate training across multiple clients with Flower. In a federated setup, clients train locally and share model updates with a server rather than sending raw audio to it. This repository is a prototype of that approach: the current client scripts load feature files from local, hard-coded paths and create local train/test splits, so they do not yet demonstrate independent real-world client datasets or a complete privacy-preserving deployment.

### Inputs

- **Speech data:** Emotion-labeled audio recordings from datasets explored in the notebooks and local dataset folders. The speech experiments convert recordings into time-series audio features, including MFCCs, chroma, mel-spectrogram, RMS, zero-crossing, and spectral descriptors.
- **Federated training data:** The Flower server and clients currently expect two JSON feature files. Each file contains an `mfcc` array and corresponding integer `labels`; the scripts combine the selected feature arrays and use the labels for supervised learning. The two files must contain compatible samples, sequence shapes, and label ordering.
- **Related facial-expression experiment:** A separate CNN notebook uses FER-style CSV data containing image pixels and expression labels. This is an adjacent experiment, not an input to the speech model.

### Outputs

- **Per-utterance classification:** The speech model produces a seven-class softmax output. For an inference workflow, this represents a score/probability for each emotion class; the predicted class is the highest-scoring category. The meaning of each numeric label depends on the dataset's label mapping.
- **Training and evaluation results:** The Flower experiments report loss and accuracy during training/evaluation and write per-round server/client logs under `Flower_Federated/MIX_Features/RAVDESS_LSTM/` when run. These metrics help compare feature combinations and training rounds.
- **Facial-expression results:** The separate image experiment trains a seven-class CNN and reports its own classification metrics; those results should not be confused with speech-emotion predictions.

The current federated server does not save a final trained model by default; its model-weight saving code is commented out. A reliable prediction command, model export, and deployment interface remain future work.

## Repository contents

This repository keeps the project code, notebooks, and supporting files needed to work on the speech-detection project. Large datasets, generated feature exports, trained model files, and local runtime artifacts are excluded from Git to keep clones and pushes manageable.

## Files excluded from Git

The root `.gitignore` applies the following rules:

- **Trained models and checkpoints:** Files ending in `.h5`, `.hdf5`, `.keras`, `.pb`, `.pt`, `.pth`, `.onnx`, `.ckpt`, `.tflite`, or `.safetensors` are ignored, as are common TensorFlow checkpoint shards (`.data-*`, `.index`, `.meta`), `saved_model/` directories, and `weights_*/` export folders. These are reproducible training outputs and can be very large.
- **Datasets:** The `Dataset/`, `train/`, and `test/` directories and the root `icml_face_data.csv`, `train.csv`, and `test.csv` files are ignored. Dataset copies should be obtained separately rather than committed.
- **Generated feature exports:** Root `speech_features.json` and `audio_features.json`, `Speech_strand/Features/`, and `Flower_Federated/MIX_Features/` are ignored. These contain derived feature data that can be regenerated from source audio and extraction code.
- **Archives and media:** ZIP, TAR, compressed TAR, TGZ, 7z, and RAR archives are ignored by extension. The `Videos/`, `Captured_images/`, and `recording/` folders are also excluded because they may contain large input or generated media.
- **Other generated/local files:** Jupyter `.ipynb_checkpoints/`, Python bytecode and `__pycache__/`, and local `.venv/` or `venv/` environments are ignored. The generated `Ads/` and `archive/` folders and `example_submission.csv` are excluded as well.

## Important notes

`.gitignore` only prevents untracked matching files from being added. It does not remove a file that Git already tracks from a commit. If a previously tracked artifact should stop appearing in future commits, remove it from the Git index while keeping the local copy, then commit that change. Ignoring a file also does not delete it from disk.

The ignore rules do not exclude notebooks generally, source code, or small supporting files. If GitHub still reports a large push, inspect the exact path in the push output: large files already present in commit history may require a history cleanup, not just an ignore rule.

## Getting datasets and model artifacts

Large datasets and model outputs are intentionally not included in this repository. Keep them in their expected local project paths, or distribute them through an appropriate dataset/model hosting service and document the download location and required version here.
