"""Adapted from LinePilot 2.17.1, Digitizer/PointPlacer.py (Apache-2.0).
https://github.com/RayanA07/LinePilot
Changes: accept NumPy RGB arrays, omit Qt and interpolation, add paired
comparison on the same plot crop. See LICENSE-LinePilot and CITATION.cff.
"""
from typing import List, Optional, Tuple
import numpy as np

_RUN_BRIDGE_PX = 32

def _split_runs(ys: List[int]) -> List[Tuple[int, int]]:
    """Group sorted pixel rows into contiguous runs, bridging small gaps."""
    runs: list[Tuple[int, int]] = []
    start = prev = ys[0]
    for y in ys[1:]:
        if y - prev > _RUN_BRIDGE_PX + 1:
            runs.append((start, prev))
            start = y
        prev = y
    runs.append((start, prev))
    return runs


def _pick_run_mid(runs: List[Tuple[int, int]], prev_y: Optional[float]) -> float:
    """Midpoint of the best run: largest first, then nearest the previous column's
    point (curve continuity), then topmost - deterministic on full ties."""
    best_key = None
    best_mid = 0.0
    for start, end in runs:
        mid = (start + end) / 2.0
        dist = abs(mid - prev_y) if prev_y is not None else 0.0
        key = (-(end - start), dist, mid)
        if best_key is None or key < best_key:
            best_key = key
            best_mid = mid
    return best_mid



def compare(rgb,series,axes,masks=()):
    """Compare only observed columns, on unfiltered image data at 4 px/pt."""
    h,w=rgb.shape[:2]
    _,_,lo,hi=axes
    arr=rgb.astype(np.int16)
    tol=40
    for s in series:
        if len(s['points'])!=w:
            raise ValueError('Inconsistent crop width')
        target_rgb=tuple(bytes.fromhex(s['color'][1:]))
        mask=np.all(np.abs(arr-np.asarray(target_rgb,dtype=np.int16))<=tol,axis=2)
        for left,top,right,bottom in masks:
            mask[max(0,top):bottom+1,max(0,left):right+1]=False
        prev_y=None
        errors=[]
        cols=np.nonzero(mask.any(axis=0))[0]
        for x in cols:
            ys=np.nonzero(mask[:,x])[0]
            prev_y=_pick_run_mid(_split_runs(ys.tolist()),prev_y)
            y=s['points'][x][1]
            if y is not None:
                errors.append(abs(prev_y-(h-1)*(hi-y)/(hi-lo)))
        s['check']=dict(engine='LinePilot',columns=len(cols),shared=len(errors),
                        p95_px=round(float(np.percentile(errors,95)),2) if errors else None,
                        within3=sum(int(e<=3) for e in errors))
