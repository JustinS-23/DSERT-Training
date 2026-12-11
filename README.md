# VideoMamba Autoencoder for Automotive Perception

Self-supervised pretraining for a two-stream (event camera + thermal or RGB)
autoencoder, evaluated by how well the pretrained encoders support 2D object
detection when only a fraction of the labels is available.

The core idea: hide one modality entirely, make the network reconstruct it from
the other, and weight the reconstruction loss by **where the event camera
actually fired**, optionally after removing activity caused by the car's own
motion (ego-motion).

---

## Files

| File | What it is |
|---|---|
| `dsert_download.py` | Downloads a subset of the total DSERT-RoLL dataset, saved under a "split" folder containing test/train data |
| `dsert_test.py` | Hosts the model and all needed code for the experiments |

## Setup
Recommended to have Python 3.14+
Be sure to install huggingface_hub and numpy via pip

Run `dsert_download.py` to download DSERT-RoLL's data:
```bash
python dsert_download.py
```

It will download the data in your active folder directory under "DSERT-RoLL". It is best to have AT LEAST 50GB of open space in whichever Drive you are downloading this to.

Make sure to clone the VideoMamba architecture from its Github page (link). When running any dsert_test.py command, if there is a 'could not import [file]' error, check if the specified folder or file is named differently.