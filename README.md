# MoDA

## Environment

Linux, an NVIDIA GPU with BF16 support, and Python 3.10. After cloning the repository or extracting the source archive, run the following commands from the project root.

```bash
conda create -n moda python=3.10 -y
conda activate moda
python -m pip install -r requirements.txt
```

## Model

- [moda.py](models/moda.py) defines the two-stream MoDA model and its classification head.
- [modules.py](models/modules.py) implements LHPF, CDFA, KRFM and multi-scale feature aggregation.
- [xception.py](models/xception.py) defines the backbone used in each stream.
- [ablation.py](models/ablation.py) defines the six ablation variants.
- [models/__init__.py](models/__init__.py) exports the model factory and checkpoint loader.

## Data and weights

Large files are distributed separately.

|Resource|Purpose|Extraction or storage location|
|---|---|---|
|20 MAD tar archives|Training and testing|Place them in `data/archives/` without extracting them|
|`MoDA_weights.zip`|Testing trained models|Extract from the project root into `weights/`|
|`MoDA_init.zip`|Training from pretrained branches|Extract from the project root into `weights/init/`|
|`MoDA_figure_assets.zip`|Recomputing source for figures|Extract from the project root into `figure_source/`|

Place all 20 tar files in `data/archives/`. For testing only, you need `test_00.tar` through `test_04.tar`. The training, validation, and test splits contain 2,389, 448, and 912 videos, respectively, with 48 frames per video. Labels 0–3 correspond to Real, MusePose, MimicMotion, and Animate Anyone, respectively.

Place the required ZIP files in the project root. You can skip the extraction commands if the corresponding files are already in place. The preparation script verifies the data against `data/clips.csv` and extracts the frames to `data/frames/`. You can also set the `MAD_DATA` environment variable to specify the frame directory.

## Testing

```bash
unzip MoDA_weights.zip
python prepare.py --split test
python test.py all
```

## Training

```bash
unzip MoDA_init.zip
python prepare.py
python train.py all --out runs
python test.py all --weights runs
```

|Experiment|Training|Testing|
|---|---|---|
|Main detection|`python train.py full`|`python test.py detect`|
|Cross-generator detection|`python train.py cross`|`python test.py cross`|
|Ablation|`python train.py ablation`|`python test.py ablation`|
|Four-class attribution|`python train.py trace`|`python test.py trace`|


## Video-level results on MAD

All metrics below are percentages except AUC, video counts, and frame counts.

### Main detection

A video is classified as fake if the mean Fake probability across its 48 frames exceeds 0.5. BACC is the mean of Real and Fake recall.

|Input|ACC|BACC|AUC|Real|Fake|MusePose|MimicMotion|Animate Anyone|
|---|---|---|---|---|---|---|---|---|
|Clean|97.81|97.01|0.9959|94.68|99.35|99.51|99.01|99.51|
|PN|97.37|97.45|0.9964|97.67|97.22|97.06|96.55|98.04|
|LIC|97.37|96.86|0.9962|95.35|98.36|98.53|98.03|98.53|
|VE|95.39|96.06|0.9935|98.01|94.11|95.59|91.63|95.10|

### Cross-generator detection · Clean

Each model is trained on real videos and videos from one generator. The video count, ACC, BACC, and AUC cover only real videos and videos from the two unseen generators. The class columns report recall. Recall for unseen generators is weighted by video count.

|Training source|Videos|ACC|BACC|AUC|Real|MusePose|MimicMotion|Animate Anyone|Unseen recall|
|---|---|---|---|---|---|---|---|---|---|
|MusePose|708|92.51|91.89|0.9819|87.71|99.02|93.10|99.02|96.07|
|MimicMotion|709|91.68|90.98|0.9805|86.38|95.10|99.01|96.08|95.59|
|Animate Anyone|708|93.50|93.27|0.9772|91.69|96.57|93.10|97.06|94.84|

### Ablation · Clean

|Model|ACC|BACC|
|---|---|---|
|Spatial-only|96.60|95.10|
|Frequency-only|95.94|95.88|
|Dual-Stream|97.48|96.35|
|Dual-Stream + KRFM|97.70|96.68|
|Dual-Stream + CDFA|97.59|96.77|
|Dual-Stream + CDFA + KRFM|97.04|95.77|
|Full MoDA|97.81|97.01|

### Four-class attribution

Each frame is classified separately, and the class with the most votes wins. Ties are resolved in favor of the lower class ID. The class columns report recall.

|Inference setting|Frames|ACC|Real|MusePose|MimicMotion|Animate Anyone|
|---|---|---|---|---|---|---|
|No added noise|48|93.31|98.67|91.18|93.60|87.25|
|Added noise σ=8|48|91.67|98.34|85.78|92.61|86.76|


## Download Links

* MoDA_weights: https://drive.google.com/file/d/1QjrATlKaIKd2fqOrxN9ng6nUP2FNicID/view?usp=drive_link
* MoDA_init: https://drive.google.com/file/d/1gEUpEqMZdWTe4ateIeR3KQXoMLqGliHV/view?usp=drive_link
* MoDA_figure_assets: https://drive.google.com/file/d/1fvwxa7yMDP3LcBrAySdM0rdo1LJ5tLRJ/view?usp=drive_link
