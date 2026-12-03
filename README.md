# Speech Detection Project - Phase 2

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
