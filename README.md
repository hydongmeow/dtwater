# Physics-informed, graph-augmented anomaly detection for water systems

Clean implementation for the paper: A Physics-Informed Digital Twin for Passive Anomaly Detection in
Water Treatment and Distribution Systems.
The code covers: an automatically identified process topology, a physics-informed detector
that fuses a shared anomaly-attention encoder with a process-aware graph branch,
standardised MITRE ATT&CK® for ICS evaluation, and a measured explanation layer.

See [User interface](#user-interface) below for a screenshot walkthrough of
the demonstration platform.

---

## Mapping for main techniques:

1. **Plant-agnostic process topology identification** (`twin/topo_ident.py`).

2. **A graph branch fused by gated cross-attention** (`twin/graph_branch.py`).

3. **A composite score whose terms cannot swamp each other**
   (`twin/validation.py`). 

4. **A four-level explanation that is an exact re-partition of the decision**
   (`twin/xai.py`), with fidelity / stability / consistency measured against
   controls (`twin/xai_metrics.py`), and a four-factor decision confidence
   evaluated by selective prediction (`twin/confidence.py`).

5. **Paired MITRE evaluation** (`scripts/evaluate_mitre_compare.py`).

---

## Quick start

```bash

# identify + validate the process topology 
python scripts/identify_topology.py --plants swat wadi --data-dir ../data

# full ablation grid: 5 arms x 5 seeds x 2 plants 
python scripts/run_grid.py --seeds 0 1 2 3 4 --epochs 15 --data-dir ../data

# explainability demonstration
python scripts/xai_demo.py --run checkpoints/A5_full_s0 --plant swat
```

Data should be placed in `../data/` (shared with the base tree). Without it the pipeline
falls back to synthetic data from the twin.

---

## The five ablation arms

| arm | base graph | graph branch | reconstruction loss |
|---|---|---|---|
| `A1_vanilla` | — | no | original (MSE) |
| `A2_graph` | none (topology mask only) | yes | original |
| `A3_graph_corr` | correlation-derived | yes | original |
| `A4_graph_phys` | none | yes | composite (MSE+MAE+PC) |
| `A5_full` | correlation-derived | yes | composite |

---

## User interface

The digital-twin platform comprises the Python packages released in this
repository together with a companion Streamlit UI. The UI itself is **not**
part of this release, only the methods it calls are; but the screenshots
below demonstrate the platform end to end. The UI exposes five functional
groups, each mapped to a stage of the monitoring workflow.

### Process

Displays the plant's process structure (sensors, actuators), and the
dependency relationships between processing stages. This gives an
at-a-glance view of instrumentation and inter-process coupling.

The current prototype targets the public SWaT and WADI testbeds, but the
underlying methods (topology identification, physics-rule derivation) are
plant-agnostic and apply to any industrial control system organized as a
sequence of interdependent processes.

![Process tab](viz/ui_process.png)

### Monitoring

Drives the calibrated digital twin forward in time and scores each new
observation window as it arrives. Alongside the composite anomaly score,
the tab tracks the live state of each process stage individually; the
sub-figure highlighted below, for example, highlights the Raw Water Intake
stage. This supports both temporal drift detection (a stage's residual
trending away from its normal range) and point anomalies within a single
stage.

![Monitoring tab](viz/ui_monitoring.png)

### Validation

Reports per-channel statistics (reconstruction error, R², residual
distribution) computed on held-out normal data, establishing what normal
looks like for each sensor and highlights the outliers.

![Validation tab](viz/ui_validation.png)

### Attack lab

Evaluates detector performance under two complementary threat scenarios:
replay of the testbeds' own recorded attack periods, and injection of
custom or randomized attacks built from the MITRE ATT&CK for ICS framework,
simulated against the calibrated twin with physical consequences propagated
through the process. These characterize detection performance against both
real recorded incidents and a broader, systematically generated attack
surface.

![Attack lab tab](viz/ui_attack_lab.png)

### Detection

Presents an explanation of each detection decision, decomposed across four
levels: (1) feature-level attribution across sensors, (2) the physical
couplings, (3) the temporal evolution of each evidence term leading up to
the decision, and (4) a loss-level summary, namely, the contribution of
each scoring term, the physics rules underlying the physical-constraint
term, and a four-factor decision-confidence estimate.

Every level is a re-partition of the same composite score the alarm
threshold is compared against, so the explanation is guaranteed to sum
exactly to the decision it explains. The example below is a genuine alarm,
triggered by an injected bias attack on LIT301.

![Detection tab](viz/ui_detection.png)
