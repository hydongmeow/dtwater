# Physics-informed, graph-augmented anomaly detection for water systems

Clean implementation for the paper: A Physics-Informed Digital Twin for Passive Anomaly Detection in
Water Treatment and Distribution Systems.
The code covers an automatically identified process topology, a physics-informed detector
that fuses scores of physical rules and temporal consistency,
standardised MITRE ATT&CK® for ICS evaluation, and a measured explanation layer.

See [User interface](#user-interface) below for a screenshot walkthrough of
the demonstration platform.

---

## Mapping for main techniques:

1. **Plant-agnostic process topology identification** (`twin/topology.py`).

2. **Main temporal mdoel** (`twin/model.py`).

3. **Anomaly detection framework with the composite score**
   (`twin/detector.py`). 

4. **A four-level explanation that is an exact re-partition of the decision**
   (`twin/xai.py`) and decision confidence (`twin/confidence.py`).

5. **Paired MITRE evaluation** (`twin/mitreattacks.py`).

---

## Quick start

Read `code/TRAINING.md`, then start from `run.py`.

---

## User interface

The digital-twin platform comprises the Python packages released in this
repository together with a companion Streamlit UI. The UI itself is **not**
part of this release, but the screenshots below demonstrate the platform 
end to end. The UI exposes five functional groups, each mapped to a stage of 
the monitoring workflow.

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

### Detection Explanation

Presents an explanation of each detection decision, decomposed across four
levels: (1) feature-level attribution across sensors, (2) the physical
couplings, (3) the temporal evolution of each evidence term leading up to
the decision, and (4) a loss-level summary, namely, the contribution of
each scoring term, the physics rules underlying the physical-constraint
term, and a four-factor decision-confidence estimate.

The confidence indicates the (un)certainty of the anomaly detection decision. 
Alarms with low confidence should be reviewed by human analysts.

![Detection tab](viz/ui_detection.png)
