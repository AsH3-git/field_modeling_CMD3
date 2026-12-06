#!/usr/bin/env python3
"""Diagnostic rerun of v4 electrostatics, without rebuilding the mesh.

Usage: python3 rerun_weighting_field.py [workdir]
Only for the source-free v4 electrostatic case; output is numerically normalized.
"""
import argparse
from pathlib import Path
import re
import shutil
import subprocess
import os
import sys


def replace_once(s, key, value):
    pattern = rf'(?mi)^(\s*{re.escape(key)}\s*=)[^\r\n]*$'
    s, n = re.subn(pattern, lambda m: m.group(1) + ' ' + value, s)
    if n != 1:
        raise ValueError(f'Expected one {key!r}, found {n}')
    return s


def make_sif(s):
    # Do not apply the normalization blindly to an unrelated SIF with loads.
    if re.search(r'(?mi)^\s*(?:Body Force(?:\s+\d+)?|Charge Density|Surface Charge Density|Electric Flux|Layer Charge Density)\s*(?:=|$)', s):
        raise ValueError('Source/flux found: this normalization is for source-free v4 only')
    for name in ('Relative Permittivity', 'Electric Infinity BC', 'Potential'):
        if not re.search(rf'(?mi)^\s*{name}\s*=', s):
            raise ValueError(f'Missing expected v4 keyword: {name}')
    s = replace_once(s, 'Permittivity Of Vacuum', 'Real 1.0')
    s = replace_once(s, 'Linear System Convergence Tolerance', '1.0e-12')
    s = replace_once(s, 'Linear System Max Iterations', '5000')
    s = replace_once(s, 'Linear System Residual Output', '10')
    s = replace_once(s, 'Output File', '"case_zcheck.result"')
    s = replace_once(s, 'Post File', '"case_zcheck.vtu"')
    if re.search(r'(?mi)^\s*Linear System Scaling\s*=', s):
        s = replace_once(s, 'Linear System Scaling', 'Logical True')
    else:
        s = replace_once(s, 'Linear System Solver', 'Iterative\n  Linear System Scaling = Logical True')
    return '! Diagnostic normalized source-free potential solve; physical epsilon_r unchanged.\n' + s


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('workdir', nargs='?', type=Path, default=Path.home()/'fem_detector_v4')
    p.add_argument('--prepare-only', action='store_true')
    a = p.parse_args(); root = a.workdir.expanduser().resolve()
    for name in ('mesh.header','mesh.nodes','mesh.elements','mesh.boundary'):
        if not (root/'elmer_mesh'/name).is_file():
            raise FileNotFoundError(root/'elmer_mesh'/name)
    sif = root/'case_zcheck.sif'
    sif.write_text(make_sif((root/'case.sif').read_text()), encoding='ascii')
    print(f'[INFO] {sif}', flush=True)
    if a.prepare_only: return
    solver = shutil.which('ElmerSolver')
    if not solver: raise RuntimeError('ElmerSolver not found in PATH')
    def snapshot():
        return {f:(f.stat().st_mtime_ns,f.stat().st_size) for f in root.rglob('case_zcheck*.vtu')}
    before = snapshot()
    env = os.environ.copy(); env.setdefault('OMP_NUM_THREADS','8'); env.setdefault('OMP_DYNAMIC','FALSE'); env.setdefault('OMP_PLACES','cores'); env.setdefault('OMP_PROC_BIND','close')
    start = root/'ELMERSOLVER_STARTINFO'; old = start.read_bytes() if start.exists() else None
    log = root/'elmersolver_zcheck.log'
    try:
        start.write_text(sif.name+'\n1\n',encoding='ascii')
        with log.open('w') as f, subprocess.Popen([solver,sif.name],cwd=root,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace',bufsize=1) as proc:
            for line in proc.stdout:
                print(line,end='',flush=True); f.write(line); f.flush()
            code = proc.wait()
        if code: raise RuntimeError(f'ElmerSolver exit code {code}; see {log}')
    finally:
        if old is None: start.unlink(missing_ok=True)
        else: start.write_bytes(old)
    if re.search(r'(?mi)^\s*(?:ERROR\s*::|FATAL\b|forrtl:\s*severe)',log.read_text()):
        raise RuntimeError(f'Elmer reported error; see {log}')
    new = [f for f,v in snapshot().items() if v[1]>0 and before.get(f)!=v]
    if not new: raise RuntimeError(f'No new diagnostic VTU; see {log}')
    for f in sorted(new):
        with f.open('rb') as stream: head=stream.read(8192)
        if b'<VTKFile' not in head or b'UnstructuredGrid' not in head: raise RuntimeError(f'Invalid VTU header: {f}')
        print(f'[SUCCESS] {f}',flush=True)

if __name__=='__main__':
    try: main()
    except (OSError,ValueError,RuntimeError) as exc:
        print(f'[ERROR] {exc}',file=sys.stderr); sys.exit(1)
