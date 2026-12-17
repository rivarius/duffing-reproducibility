#!/usr/bin/env python3
"""Independent integrity and publication-data checks; no stale PASS reports."""
from pathlib import Path
import csv, hashlib, io, json, subprocess, sys, zipfile
import numpy as np

ROOT=Path(__file__).resolve().parents[1]

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    rows=list(csv.DictReader((ROOT/'FILE_MANIFEST.csv').open()))
    assert rows
    for r in rows:
        p=ROOT/r['path']
        assert p.is_file() and p.stat().st_size==int(r['size_bytes']) and sha(p)==r['sha256'],r['path']
    sums=(ROOT/'SHA256SUMS.txt').read_text().splitlines()
    assert len(sums)==len(rows)
    assert set(sums)=={f"{r['sha256']}  {r['path']}" for r in rows}
    raw=list(csv.DictReader((ROOT/'03_raw_lyapunov/RAW_DATA_MANIFEST.csv').open()))
    assert len(raw)==6
    for r in raw: assert sha(ROOT/'03_raw_lyapunov'/r['raw_zip'])==r['sha256']
    subprocess.run([sys.executable,str(ROOT/'04_matrix_builder/reconstruct_base_window.py')],check=True)
    zip_path=ROOT/'08_basin_omega2/precomputed/salidas_cuencaOmega2_un_dia.zip'
    with zipfile.ZipFile(zip_path) as z:
        assert z.testzip() is None
        def array(n): return np.load(io.BytesIO(z.read('salidas_cuencaOmega2_un_dia/'+n)),allow_pickle=False)
        md=json.loads(z.read('salidas_cuencaOmega2_un_dia/metadata.json'))
        assert sha(ROOT/'08_basin_omega2/cuencaOmega2UnDia.py')==md['script_sha256']
        Z=array('cuenca_tipos.npy'); P=array('cuenca_periodos.npy'); E=array('estado_integracion.npy')
        assert Z.shape==(501,501) and np.array_equal(np.unique(Z,return_counts=True)[1],[134331,116670])
        assert set(np.unique(Z))=={1,3} and np.all(P[Z==1]==3) and np.all(E==0)
        for n in ['malla_x0.npy','malla_y0.npy']:
            q=array(n); assert q.shape==(501,) and q[0]==-4 and q[-1]==4
    Z=np.load(ROOT/'09_basin_P4P4/precomputed/cuenca_corregida_codigos.npy',allow_pickle=False)
    assert Z.shape==(501,501)
    assert dict(zip(*np.unique(Z,return_counts=True)))=={1:125114,2:125887}
    r=json.loads((ROOT/'10_floquet_symmetry/p4_isospectral_verification.json').read_text())
    assert abs(r['hausdorff_cycle_separation']-3.93833)<1e-4
    assert r['hausdorff_symmetry_map_error']<1e-9 and r['max_modulus_spectrum_difference']<1e-8
    for p in ROOT.rglob('*.py'):
        compile(p.read_bytes(),str(p),'exec')
    print(f'PASS: {len(rows)} manifest entries, 600600 matrix nodes, both 501x501 basin arrays, historical source fingerprint and Python syntax.')
    print('The recorded P4 audit satisfies the thresholds; quick_replay.py reruns that calculation.')
if __name__=='__main__': main()
