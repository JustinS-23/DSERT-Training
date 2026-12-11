# VideoMamba Autoencoder for Automotive Perception
It is recommended to run this via an IDE like VSC. Be sure to run all commands via a terminal.


## Files

| File | What it is |
|---|---|
| `dsert_download.py` | Downloads a subset of the total DSERT-RoLL dataset, saved as a "DSERT-RoLL" folder |
| `dsert_test.py` | Hosts the model and all needed code for the experiments |

## Setup
Recommended to have Python 3.14+
Be sure to install huggingface_hub and numpy via pip to run `dsert_download.py`

Run `dsert_download.py` to download DSERT-RoLL's data:
```bash
python dsert_download.py
```

It will download the data in your active folder directory under "DSERT-RoLL". It is best to have AT LEAST 50GB of open space in whichever Drive you are downloading this to.

Make sure to clone the VideoMamba architecture from its Github page ([link](https://github.com/OpenGVLab/VideoMamba)). When running any `dsert_test.py` command, if there is a 'could not import [file]' error, check if the specified folder or file is named differently.

Also be certain that all required files (mamba, data, .py, etc) are in the same directory.

From dsert_test.py, install all required packages using the command below:
```bash
pip install numpy opencv-python-headless einops timm
```
From there, run any of the following scripts detailed below. Be sure you are in the proper directory!

## Scripts

```bash
python -m py_compile dsert_videomamba.py
```
Sanity check for any syntax errors.


```bash
python dsert_videomamba.py --smoke --backbone mamba_ref
```
Smoke test using synthetic data.


```bash
python dsert_test.py --root /path/to/DSERT-RoLL --backbone mamba_ref --max-seq 6 --max-train 200 --max-val 60 --pre-epochs 3 --ft-epochs 5 --workers 0
```
Test run using a small selection of data.


```bash
python python dsert_test.py --root DSERT-RoLL --backbone mamba_ref \
    --height 96 --width 128 --clip-len 2 --frame-step 8 \
    --ref-dim 64 --ref-depth 4 --batch 8 --workers 2 \
    --pre-epochs 20 --ft-epochs 30 --fractions 0.25 1.0 \
    --variants random_init_long weighted_shuffled weighted unweighted \
    --out runs_cpu --resume --seed 0
```
Slower runs for weaker hardware.


```bash
python dsert_videomamba.py --root /path/to/DSERT-RoLL --vm-path ~/VideoMamba --max-train 2000
```
The above script requires a Nvidia GPU to run. You can determine if there is an available GPU with the following command:
```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```