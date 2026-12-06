#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Re-solve the existing v7 mesh using preconditioned CG, with a residual gate.

Does not modify the mesh, geometry, material constants or boundary conditions.
Usage: python3 strip_elmer_cg_repair.py ~/fem_detector_v7_40M
"""
import argparse
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

TOL = 1.0e-10
FLOAT = r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?'
ITER = re.compile(r'^\s*(\d+)\s+(' + FLOAT + r')\s*$', re.M)


def set_key(text, key, value, *, required=True):
    pat = rf'(?mi)^([ \t]*{re.escape(key)}[ \t]*=)[^\r\n]*$'
    text, n = re.subn(pat, lambda m: m.group(1) + ' ' + value, text)
    if n > 1 or (required and n != 1):
        raise ValueError(f'Expected exactly one {key!r}; found {n}')
    return text, n


def make_sif(original, prefix, preconditioner, tol, max_iters):
    # Work from the physical (not normalized) original case.sif.
    if not re.search(r'(?mi)^\s*Procedure\s*=\s*"StatElecSolve"\s+"StatElecSolver"\s*$', original):
        raise ValueError('Expected StatElecSolver configuration')
    pat = re.compile(r'(?mis)^Solver[ \t]+1[ \t]*\r?\n.*?^End[ \t]*$')
    matches = list(pat.finditer(original))
    if len(matches) != 1:
        raise ValueError('Expected exactly one Solver 1 block')
    block = matches[0].group()
    keys = {
        'Linear System Solver': 'Iterative',
        'Linear System Iterative Method': 'CG',
        'Linear System Preconditioning': 'ILU0' if preconditioner == 'ilu0' else 'Diagonal',
        'Linear System Symmetric': 'Logical True',
        'Linear System Symmetric ILU': 'Logical True' if preconditioner == 'ilu0' else 'Logical False',
        'Linear System Scaling': 'Logical True',
        'Linear System Convergence Tolerance': f'{tol:.12g}',
        'Linear System Max Iterations': str(max_iters),
        'Linear System Residual Output': '10',
        'Linear System Abort Not Converged': 'Logical True',
    }
    for key, value in keys.items():
        block, n = set_key(block, key, value, required=False)
        if not n:
            block = re.sub(r'(?mi)^End[ \t]*$', f'  {key} = {value}\nEnd', block)
    # Refuse a non-default stopping criterion that would change log semantics.
    for key in ('Linear System Componentwise Backward Error', 'Linear System Normwise Backward Error', 'Linear System Robust'):
        if re.search(rf'(?mi)^\s*{re.escape(key)}\s*=\s*(?:Logical\s+)?True\s*$', block):
            raise ValueError(f'Unexpected active {key}')
    result = original[:matches[0].start()] + block + original[matches[0].end():]
    result, _ = set_key(result, 'Max Output Level', '15')
    result, _ = set_key(result, 'Output File', f'"{prefix}.result"')
    result, _ = set_key(result, 'Post File', f'"{prefix}.vtu"')
    return result


def check_residual(log, tol):
    # Only use iterations of the electrostatic solve, not result export.
    start = re.search(r'(?mi)^\s*StatElecSolver:.*Assembly\s*\(s\)', log)
    if not start:
        raise RuntimeError('No StatElecSolver assembly completion in log')
    chunk = log[start.end():]
    end = re.search(r'(?mi)^\s*(?:ComputeChange:|StatElecSolver:\s*Solve\s*\(s\))', chunk)
    if end:
        chunk = chunk[:end.start()]
    rows = [(int(m.group(1)), float(m.group(2).replace('D','E').replace('d','e'))) for m in ITER.finditer(chunk)]
    if not rows:
        raise RuntimeError('No numeric CG residual found before completion of linear solve')
    n, res = rows[-1]
    if not math.isfinite(res) or res < 0 or res > tol:
        raise RuntimeError(f'Linear solve NOT accepted: iter={n}, printed residual={res:.6e}, tolerance={tol:.6e}')
    # If the diagnostic output explicitly indicates a nonconvergent return,
    # do not accept even a small printed residual.
    if re.search(r'(?mi)^\s*(?:WARNING\s*::\s*)?IterSolve[r]?:.*(?:Returned return code|did not converge|Iteration halted)', log):
        raise RuntimeError('IterSolve reported an abnormal return; inspect log')
    return n, res


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('workdir', nargs='?', type=Path, default=Path.home()/'fem_detector_v7_40M')
    p.add_argument('--preconditioner', choices=('ilu0','diagonal'), default='diagonal')
    p.add_argument('--threads', type=int, default=int(os.environ.get('OMP_NUM_THREADS','8')))
    p.add_argument('--tolerance', type=float, default=TOL)
    p.add_argument('--max-iters', type=int, default=5000)
    p.add_argument('--prepare-only', action='store_true')
    a = p.parse_args()
    if a.threads < 1 or a.max_iters < 1 or not (0 < a.tolerance < 1):
        p.error('Invalid threads, iterations or tolerance')
    root = a.workdir.expanduser().resolve()
    for name in ('mesh.header','mesh.nodes','mesh.elements','mesh.boundary'):
        f = root/'elmer_mesh'/name
        if not f.is_file() or f.stat().st_size == 0:
            raise FileNotFoundError(f)
    original = (root/'case.sif').read_text(encoding='ascii')
    base = f'case_cg_{a.preconditioner}_omp{a.threads}'
    prefix = base
    i = 1
    while (root/f'{prefix}.sif').exists() or any((root/'elmer_mesh').glob(f'{prefix}*.vtu')):
        i += 1
        prefix = f'{base}_{i}'
    sif = root/f'{prefix}.sif'
    sif.write_text(make_sif(original,prefix,a.preconditioner,a.tolerance,a.max_iters), encoding='ascii')
    print(f'[INFO] {sif}',flush=True)
    print(f'[INFO] CG, {a.preconditioner}, {a.threads} threads; tolerance={a.tolerance:g}',flush=True)
    if a.prepare_only:
        return
    solver = shutil.which('ElmerSolver')
    if not solver:
        raise RuntimeError('ElmerSolver not found in PATH')
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS=str(a.threads), OMP_DYNAMIC='FALSE')
    env.setdefault('OMP_PLACES','cores')
    env.setdefault('OMP_PROC_BIND','close')
    start = root/'ELMERSOLVER_STARTINFO'
    previous = start.read_bytes() if start.exists() else None
    logfile = root/f'{prefix}.log'
    print(f'[LOG] {logfile}',flush=True)
    try:
        start.write_text(sif.name+'\n1\n',encoding='ascii')
        with logfile.open('w',encoding='utf-8') as out, subprocess.Popen(
            [solver,sif.name],cwd=root,env=env,stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,text=True,errors='replace',bufsize=1) as proc:
            for line in proc.stdout:
                print(line,end='',flush=True)
                out.write(line); out.flush()
            code = proc.wait()
        if code:
            raise RuntimeError(f'ElmerSolver exit status {code}; see {logfile}')
    finally:
        if previous is None:
            start.unlink(missing_ok=True)
        else:
            start.write_bytes(previous)
    log = logfile.read_text(encoding='utf-8')
    if re.search(r'(?mi)^\s*(?:ERROR\s*::|FATAL\b|forrtl:\s*severe)',log):
        raise RuntimeError(f'Elmer reported an error; see {logfile}')
    n,res = check_residual(log,a.tolerance)
    print(f'[PASS] Logged final linear residual: {res:.6e}, iterations={n}',flush=True)
    files = sorted(f for f in root.rglob(f'{prefix}*.vtu') if f.is_file() and f.stat().st_size > 0)
    if not files:
        raise RuntimeError('No new VTU produced')
    for f in files:
        with f.open('rb') as stream:
            head=stream.read(8192)
        if b'<VTKFile' not in head or b'UnstructuredGrid' not in head:
            raise RuntimeError(f'Invalid VTU: {f}')
        print(f'[SUCCESS] {f}',flush=True)
    print('[INFO] Residual check passed; validate the field profile separately.',flush=True)


if __name__ == '__main__':
    try:
        main()
    except (OSError,ValueError,RuntimeError) as exc:
        print(f'[ERROR] {exc}',file=sys.stderr,flush=True)
        sys.exit(1)
