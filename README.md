# A Multi-Task Deep Learning Framework for Early Glaucoma Detection Using Paired Fundus Images

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Model](https://img.shields.io/badge/Model-EfficientNet--B0-2E7D32)
![Runs on Kaggle](https://img.shields.io/badge/Runs%20on-Kaggle-20BEFF?logo=kaggle&logoColor=white)

Glaucoma slowly damages the optic nerve, often before a person notices any change in vision. This project screens for it using fundus photos, which are pictures of the back of the eye.

The model looks at **both eyes together** and gives three answers:

- **Glaucoma risk:** should this person see an eye doctor?
- **10 clinical signs:** what in the photo points to glaucoma?
- **Doctor disagreement:** is this a hard case? The most uncertain eyes are sent to a doctor instead of being decided by the model.

## How it works

```mermaid
flowchart TD
    A[Photo of the eye] --> P[Crop, resize to 512 x 512, green channel + CLAHE]
    B[Photo of the other eye] --> P
    P --> E[Shared EfficientNet-B0]
    E --> F[Join both eyes + age]
    F --> R[Glaucoma risk]
    F --> S[10 clinical signs]
    F --> D[Doctor disagreement]
    R --> O[Refer or healthy]
    D --> U[Unsure: send to a doctor]
```

- The same network reads both eyes, so it can compare left and right.
- The other eye is optional. The model also works with a single photo.
- Photos were split by person, so no one appears in both training and testing.

## Results

**JustRAIGS test set** (15,272 photos, 481 with glaucoma)

| Model | AUC | Accuracy | Glaucoma eyes found | False alarms |
|---|:---:|:---:|:---:|:---:|
| Baseline (1 eye) | 0.979 | 94.4% | 438 / 481 | 815 |
| **Proposed (2 eyes)** | 0.979 | 94.9% | 435 / 481 | 739 |

**PAPILA** (420 eyes from another hospital, never used in training)

| Model | AUC | Accuracy | Glaucoma eyes found | False alarms |
|---|:---:|:---:|:---:|:---:|
| **Proposed (2 eyes)** | 0.876 | 90.0% | 48 / 87 | 3 |

**What this means**

- Both models have the same AUC on the test set. The two-eye model raises fewer false alarms but finds three fewer glaucoma eyes.
- Sending the 10.6% most uncertain test eyes to a doctor raises the share of glaucoma found in the remaining eyes from 90.4% to 96.0%.
- Early glaucoma at a new hospital is still hard: the model finds 38% of early cases in PAPILA.

## What's in this repository

| File | Description |
|---|---|
| [`glaucoma_detection.ipynb`](glaucoma_detection.ipynb) | Full code for training and testing, with results |
| [`model_weights_and_results.zip`](model_weights_and_results.zip) | Trained weights of both models, predictions, graphs and logs |
| [`demo/index.html`](demo/index.html) | Demo web page |
| [`demo/server.py`](demo/server.py) | Runs the model behind the demo page |

## How it was run

> [!IMPORTANT]
> This repository is for reading the code and results. It is not set up to be run directly.

- All training and testing was done on **Kaggle** with two T4 GPUs.
- The processed photos, trained models, logs and results were saved to private **Hugging Face** repositories. The notebook reads from and writes to them, so it won't run without access.
- You don't need to run anything to see the results. They are already shown in the notebook, and the trained weights, predictions and graphs are in `model_weights_and_results.zip`.
- The demo page also needs the model running on Kaggle, so it won't give predictions by itself.

## Data

The photos are not included here. Please get them from the official sources and follow their licences.

- **JustRAIGS:** [zenodo.org/records/10035093](https://zenodo.org/records/10035093) (CC BY-NC-ND 4.0)
- **PAPILA:** Kovalyk et al., [*Scientific Data*, 2022](https://doi.org/10.1038/s41597-022-01388-1)

> [!NOTE]
> This is a research project, not a medical device. Please don't use it to diagnose anyone.
