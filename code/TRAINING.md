# Notes on training

The weights of the temporal models are not part of this repository. The attack simulation runs without them. Detection and explanation need `frozen/<plant>/network.pt`: the `state_dict()` of `TemporalModel` in `twin/model.py`. Each plant has its own model, trained on normal data only.

## 1. Data

Request SWaT and WADI from iTrust (Singapore University of Technology and Design). We used `SWaT_Dataset_Normal_v1`, `SWaT_Dataset_Attack_v0`, `WADI_14days_new` and `WADI_attackdataLABLE`.

| step | how |
|---|---|
| rows | sorted by time, duplicates removed; a gap in time starts a new recording, and no window crosses it |
| features | removed if constant over the whole record or without a training value: 45 (SWaT) and 98 (WADI) remain, listed in `frozen/<plant>/features.csv` |
| missing values | last earlier value; the training median at the start |
| split | first 85 % of the normal period for training, last 15 % held out; the attack period is the test |
| scaling | mean and standard deviation of the training rows, with a floor for features that hardly move; clipped at ± 20. Mean and scale of every feature are in `features.csv` and `config.json` |

## 2. Temporal models

| | SWaT: TCN-AE | WADI: TranAD |
|---|---|---|
| window | 60 s | 5 s |
| width | 512 | 512 |
| layers | 4 blocks in the encoder and 4 in the decoder, kernel 3, dilations 1, 2, 4, 8 | 3 encoder layers, 2 decoders with 1 layer each, 8 heads |
| dropout | 0.1 | 0.1 |
| training windows | 7,013, not overlapping | 133,378, not overlapping |
| windows per batch | 48 | 576 |
| epochs, at most | 50 | 100 |
| best epoch, seeds 1 to 4 | 44, 28, 48, 36 | 76, 44, 99, 97 |
| lowest held-out loss, seeds 1 to 4 | 0.0173, 0.0177, 0.0173, 0.0163 | 0.0017, 0.0021, 0.0015, 0.0017 |
| time per epoch on one GPU | 1.2 s | 5.7 s |

The same for both:

- Adam, learning rate 1e-4, halved when the held-out loss has not improved for more than one epoch, not below 1e-6; gradient norm clipped at 5.
- Early stopping after 10 epochs without improvement; the epoch with the lowest held-out loss is kept.
- Loss: mean squared error over the whole window. TranAD reconstructs it twice; in epoch n (from 1) the loss is 1/n of the first plus (1 - 1/n) of the second.
- Seeds 1 to 4. The files in `frozen/` belong to seed 1.

One step, with `x` a batch of scaled windows (batch, seconds, features):

```python
import torch.nn.functional as F
from twin.detector import read_json
from twin.model import TemporalModel

c = read_json("wadi", "config.json")
n = c["network"]
model = TemporalModel(n["encoder"], "wadi", len(c["features"]), n["width"], n["heads"], n["layers"], n["dropout"])

out = model.passes(x)                                     # TCN-AE: 1 reconstruction, TranAD: 2
loss = F.mse_loss(out[-1], x)
if len(out) == 2:
    loss = F.mse_loss(out[0], x) / epoch + (1 - 1 / epoch) * loss
```

Afterwards: `torch.save(model.state_dict(), "frozen/wadi/network.pt")`.

## 3. Scales and thresholds

Other weights give other errors, so the values below have to be made again; those in `frozen/` fit our weights only. They come from the held-out normal data: scales from its first half (H1), thresholds from its second half (H2). No attack is used.

| file, entry | value |
|---|---|
| `scales_plant.json`, `temporal` | of the temporal term on H1: median, and 99.99th percentile minus median |
| `scales_plant.json`, `score` (WADI) | of every feature's 10 s mean error times `unit`, on H1: median, and interquartile range + 0.01. `unit` turns standard deviations into shares of the training range and stays |
| `history_plant.npy` | the fused scores of H2, in order |
| `scales_plant.json`, `thresholds`, `start` | their 99.9th (SWaT) or 99.95th percentile (WADI) |
| `k`, `k_suspicious` (SWaT) | the 99.9th and the 99.5th percentile, each minus the median, divided by 1.4826 × MAD |
| `longest` (WADI) | the longest run of seconds of H2 above `start` |
| `confidence.json`, `highest`, `plant` | false alarms on all held-out normal data, with the threshold lowered in steps of 1 % until there are 50 (SWaT) or 25 (WADI): the highest value each of them reached in agreement and steadiness (`twin/confidence.py`) |
| `scales_twin.json`, `history_twin.npy`, `highest`, `twin` | the same from an attack-free run of the twin as long as the held-out data, for all score terms |

What does not depend on the weights stays as it is: the physics rules and consumer loops in `config.json`, the prediction from all others in `prediction.npz` (ridge regression for readings, logistic regression for states), and the calibrated twin in `twin.json`.
