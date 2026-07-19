# Pokemon Image Classifier

An image-classification experiment that predicts a Pokemon's primary type from its artwork. The project uses PyTorch transfer learning with ResNet-50, groups the source captions into the 18 standard primary Pokemon types, and provides training, single-image, batch, URL, and visualization workflows.

## What It Does

- Downloads the [`GabeHD/pokemon-type-captions`](https://huggingface.co/datasets/GabeHD/pokemon-type-captions) dataset through Hugging Face.
- Maps caption labels to 18 primary types: Normal, Water, Fire, Grass, Electric, Psychic, Fighting, Poison, Ground, Flying, Bug, Rock, Ghost, Dragon, Dark, Steel, Fairy, and Ice.
- Fine-tunes a ResNet-50 model with a custom dropout, batch-normalization, and fully connected classification head.
- Uses stratified train/validation splitting, class-weighted loss, learning-rate reduction, gradient clipping, and early stopping.
- Saves the best checkpoint and label encoder for later inference.
- Produces confidence scores, top-k predictions, batch results, and Matplotlib visualizations.

## Project Structure

```text
Pokemon-ImageClassifier-ML/
|-- images/              # Sample Pokemon images used by main.py
|-- main.py              # Inference API and runnable examples
|-- train.py             # Dataset preparation and model training
|-- requirements.txt     # Captured Python environment
`-- README.md
```

Training creates a local `models/` directory containing:

```text
models/
|-- best_pokemon_grouped_classifier.pth
|-- pokemon_type_classifier_resnet50.pth
`-- label_encoder.pkl
```

Model artifacts are generated locally and are not included in this repository.

## Requirements

- Python 3.10 or newer
- Internet access for the Hugging Face dataset and pretrained ResNet-50 weights
- Enough memory to load and transform the image dataset
- Optional: an NVIDIA GPU with a compatible CUDA installation

The pinned PyTorch build in `requirements.txt` targets CUDA 12.6. Use the [PyTorch installation selector](https://pytorch.org/get-started/locally/) if your platform requires a different CPU or CUDA build.

## Setup

```bash
git clone https://github.com/LemonMantis5571/Pokemon-ImageClassifier-ML.git
cd Pokemon-ImageClassifier-ML

python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

```bash
# Linux or macOS
source .venv/bin/activate
```

Install the captured environment and the dataset/training packages used directly by the scripts:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu126
python -m pip install huggingface-hub pyarrow scikit-learn joblib
```

## Train the Classifier

Create the output directory, then start training:

```bash
mkdir models
python train.py
```

`train.py` performs the following pipeline:

1. Downloads the Parquet dataset from Hugging Face.
2. Extracts a primary type from each caption.
3. Applies image augmentation and ImageNet normalization.
4. Creates an 80/20 stratified training and validation split.
5. Fine-tunes ResNet-50 for up to 100 epochs with early stopping.
6. Writes the best checkpoint, final state dictionary, and fitted label encoder to `models/`.

Training can be computationally expensive because the current implementation transforms and stacks the full dataset in memory before creating the data loaders.

## Run Inference

After training has produced the expected files, run the bundled examples:

```bash
python main.py
```

The script evaluates the sample images in `images/`, prints predicted types and confidence scores, and displays a top-k confidence chart.

You can also use the classifier from another Python module:

```python
from main import PokemonTypeClassifier

classifier = PokemonTypeClassifier(
    model_path="models/best_pokemon_grouped_classifier.pth",
    label_encoder_path="models/label_encoder.pkl",
)

result = classifier.predict_single_image("images/pikachu.jpg")
print(result["predicted_type"], result["confidence"])

top_three = classifier.get_top_predictions("images/pikachu.jpg", top_k=3)
print(top_three)
```

Available inference helpers include:

- `predict_single_image`: classify a file path or PIL image.
- `predict_batch`: classify multiple local image paths while preserving per-file errors.
- `get_top_predictions`: return the highest-confidence type predictions.
- `visualize_prediction`: display the image beside a confidence bar chart.
- `predict_from_url`: download and classify an image URL.

## Limitations

- The model predicts a single grouped primary type, not an authoritative dual-type combination.
- Labels are derived from dataset captions, so dataset quality and class balance affect results.
- Visual similarity does not always correspond to canonical Pokemon typing.
- Model checkpoints are not versioned in the repository; train the model locally before inference.
- The project is an educational machine-learning experiment and is not affiliated with Pokemon, Nintendo, Game Freak, or The Pokemon Company.

## Dataset and Technology Credits

- Dataset: [`GabeHD/pokemon-type-captions`](https://huggingface.co/datasets/GabeHD/pokemon-type-captions)
- Model architecture: [ResNet-50](https://pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html)
- Core libraries: PyTorch, torchvision, pandas, scikit-learn, Pillow, Joblib, NumPy, and Matplotlib
