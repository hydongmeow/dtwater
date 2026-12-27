"""twin - digital twin, anomaly detection and explanation for SWaT (water treatment) and WADI (water distribution).

    topology.py       sub-stages of both plants
    simulator.py      the plant model, one step per second
    mitreattacks.py   MITRE ATT&CK for ICS techniques and their effects in the plant model
    attacks.py        the calibrated twin, own attacks with eight techniques, random campaigns
    model.py          the temporal models: TCN-AE (SWaT) and TranAD (WADI)
    detector.py       score terms, fusion and thresholds
    xai.py            the explanation on four levels
    confidence.py     the confidence c_t of an alarm
    stream.py         readings -> alarms with their confidence -> explanation
"""
