"""
scripts/identify_topology.py
============================
Run the plant-agnostic topology identification (§IV-1) on one or both plants and
report how well it recovers the documented layout.

    python scripts/identify_topology.py --plants swat wadi --data-dir ../data

The identification is deterministic given the data, so the result is cached
under ``--cache`` and reused by every training run.  Delete the cache after
changing anything in ``twin/topo_ident.py`` or ``twin/assoc.py``.

Reported per plant
------------------
    method / field      which tag field (or fallback) produced the partition
    modularity, z       how much better than a random relabelling of the same
                        shape — the admission test
    ARI / NMI           agreement with the published stage assignment.  This is
                        a VALIDATION number, never an input: nothing in the
                        identification path may import ``documented_stage_ids``.
    order confidence    mean |lead-lag vote| between units
    mask density        what fraction of sensor pairs the identified topology
                        allows the graph learner to connect
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np                                                       # noqa: E402

from twin.data import load_plant                                         # noqa: E402
from twin.topo_ident import (DEFAULT_TOPO_CACHE, documented_stage_ids,   # noqa: E402
                             load_or_identify)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plants", nargs="+", default=["swat", "wadi"])
    ap.add_argument("--data-dir", default="../data")
    ap.add_argument("--cache", default=DEFAULT_TOPO_CACHE)
    ap.add_argument("--max-rows", type=int, default=200_000)
    ap.add_argument("--out", default="reports/topology.json")
    a = ap.parse_args()

    summary = {}
    for plant in a.plants:
        pd_ = load_plant(plant, a.data_dir, 0.15, verbose=False, allow_synthetic=False)
        sub = pd_.train[:: max(1, len(pd_.train) // a.max_rows)]
        print("=" * 78)
        print(f"{plant.upper()}  clean normal rows used: {sub.shape}")
        topo = load_or_identify(plant, sub, pd_.features, a.cache, verbose=True)

        ref = documented_stage_ids(pd_.features, plant)
        agree = topo.agreement_with(ref)
        im = topo.intra_mask().numpy()
        om = topo.inter_mask(1).numpy()
        p = topo.provenance
        print(f"  agreement with documented layout : ARI {agree['ari']:.3f}  "
              f"NMI {agree['nmi']:.3f}   (documented units {sorted(set(ref.tolist()))})")
        print(f"  identified unit adjacency        : "
              f"{sorted((topo.label(u), topo.label(v)) for u, v in topo.unit_adj)}")
        print(f"  mask density                     : intra {im.mean():.1%}  "
              f"inter(hop1) {om.mean():.1%}  allowed {((im + om) > 0).mean():.1%}")
        print(f"  candidate fields (top 5)         : {p['top_candidates']}")
        summary[plant] = {
            "d": topo.d, "n_units": len(topo.processes), "method": p["method"],
            "field": p["field"], "modularity": p["modularity"],
            "symbolic_z": p["symbolic_z"], "coverage": p["coverage"],
            "community_modularity": p["community_modularity"],
            "order_confidence": p["order_confidence"],
            "ari": agree["ari"], "nmi": agree["nmi"],
            "intra_density": float(im.mean()), "inter_density": float(om.mean()),
            "allowed_density": float(((im + om) > 0).mean()),
            "units": {topo.label(u): int((topo.process_ids == u).sum())
                      for u in topo.processes},
            "rank": {topo.label(u): topo.rank.get(u, -1) for u in topo.processes},
            "warnings": p["warnings"],
        }

    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(summary, f, indent=2, default=float)
    print(f"\n[saved] {a.out}")


if __name__ == "__main__":
    main()
