#!/usr/bin/env python3
"""Run v4 40M CG/Diagonal solve and readable field export, or export an existing VTU."""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

TARGET = 40_000_000
MIN_TETS = 36_000_000
MAX_TETS = 44_000_000

# Execute the original v4 modules with explicitly redirected paths. Separate
# processes release Gmsh memory before conversion and ElmerSolver.
CHILD = r'''
import importlib.util, shutil, sys
from pathlib import Path
mode, filename, workdir = sys.argv[1:]
root = Path(workdir)
spec = importlib.util.spec_from_file_location('strip_v4_stage', filename)
m = importlib.util.module_from_spec(spec)
sys.path.insert(0, str(Path(filename).parent))
spec.loader.exec_module(m)
m.ROOT = root
if mode == 'mesh':
    m.main()
elif mode == 'convert':
    m.MSH = root / 'mesh_hybrid.msh'
    m.MESH = root / 'elmer_mesh'
    m.SIF = root / 'case.sif'
    # The v4 run_logged default cwd is bound at import time, so override it.
    original = m.run_logged
    m.run_logged = lambda cmd, log, cwd=root: original(cmd, log, cwd=cwd)
    expected = m.prepare_msh()
    m.convert_mesh(shutil.which('ElmerGrid'), expected)
    # Do NOT call m.main(): it would start the old BiCGStab solver.
else:
    raise SystemExit('Unknown stage')
'''


def run(cmd, cwd, env, log):
    print(f'[STAGE] {log.name}', flush=True)
    with log.open('w', encoding='utf-8') as out, subprocess.Popen(
        [str(x) for x in cmd], cwd=cwd, env=env, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, errors='replace', bufsize=1,
    ) as proc:
        for line in proc.stdout:
            print(line, end='', flush=True)
            out.write(line)
            out.flush()
        code = proc.wait()
    if code:
        raise RuntimeError(f'Exit status {code}; see {log}')


def find_vtu(dst, threads, explicit=None):
    if explicit is not None:
        vtu = explicit.expanduser().resolve()
        if not vtu.is_file():
            raise FileNotFoundError(vtu)
        return vtu
    vtu = sorted((dst/'elmer_mesh').glob(f'case_cg_diagonal_omp{threads}*_t0001.vtu'))
    if len(vtu) != 1:
        raise RuntimeError(f'Expected one CG VTU, found {len(vtu)}; use --vtu to select it')
    return vtu[0]


def export_report(a, scripts, dst, vtu, env):
    exporter = scripts/'export_weighting_field.py'
    pv = shutil.which('pvpython')
    if not pv or not exporter.is_file():
        raise RuntimeError('Readable export requires pvpython and export_weighting_field.py')
    report = (a.report_output or dst/'field_report').expanduser().resolve()
    log = report.parent/(report.name+'_export.log')
    if report.exists() or log.exists():
        raise RuntimeError(f'Report or log exists; choose new --report-output: {report}')
    report.parent.mkdir(parents=True, exist_ok=True)
    cmd = [pv, exporter, vtu, '--output', report, '--step', str(a.report_step)]
    if a.report_profiles_only: cmd += ['--profiles-only']
    if a.report_full_grid: cmd += ['--full-grid']
    if a.report_box: cmd += ['--box', *map(str, a.report_box)]
    if a.report_allow_huge: cmd += ['--allow-huge']
    run(cmd, dst, env, log)
    print(f'[SUCCESS] Readable field report: {report}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=Path.home()/'fem_detector_v4')
    p.add_argument('--output', type=Path, default=Path.home()/'fem_detector_v4_40M')
    p.add_argument('--scripts-dir', type=Path, default=Path(__file__).resolve().parent)
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--attempts', type=int, default=3)
    p.add_argument('--factor', type=float, help='Override the estimated initial mesh size factor')
    p.add_argument('--skip-profile', action='store_true')
    p.add_argument('--report-only', action='store_true', help='Use existing CG VTU; do not generate or solve')
    p.add_argument('--vtu', type=Path, help='Explicit existing VTU for --report-only')
    p.add_argument('--skip-report', action='store_true')
    p.add_argument('--report-output', type=Path)
    p.add_argument('--report-step', type=float, default=.1)
    p.add_argument('--report-profiles-only', action='store_true')
    g = p.add_mutually_exclusive_group()
    g.add_argument('--report-full-grid', action='store_true')
    g.add_argument('--report-box', type=float, nargs=6, metavar=('XMIN','XMAX','YMIN','YMAX','ZMIN','ZMAX'))
    p.add_argument('--report-allow-huge', action='store_true')
    a = p.parse_args()
    src, dst, scripts = [x.expanduser().resolve() for x in (a.source, a.output, a.scripts_dir)]
    if a.threads < 1 or a.attempts < 1 or (a.factor is not None and not 0 < a.factor < 100):
        p.error('Invalid threads, attempts or size factor')
    if not math.isfinite(a.report_step) or not .001 <= a.report_step <= .1:
        p.error('Report step must be between 0.001 and 0.1 mm')
    if a.vtu and not a.report_only:
        p.error('--vtu requires --report-only')
    if a.report_only:
        if a.skip_report: p.error('--report-only conflicts with --skip-report')
        vtu = find_vtu(dst, a.threads, a.vtu)
        # For an explicit VTU, keep the default report beside that calculation.
        if a.vtu and a.report_output is None: a.report_output = vtu.parent.parent/'field_report'
        export_report(a, scripts, vtu.parent.parent if a.vtu else dst, vtu, os.environ.copy())
        return
    if not a.skip_report:
        if not shutil.which('pvpython') or not (scripts/'export_weighting_field.py').is_file():
            raise RuntimeError('Install/locate pvpython and put export_weighting_field.py beside the launcher, or use --skip-report')
    if dst.exists() or src in dst.parents or dst in src.parents:
        raise RuntimeError('Output must be a NEW directory separate from the 30M calculation')
    if not dst.parent.is_dir():
        raise RuntimeError(f'Output parent does not exist: {dst.parent}')
    names = ['strip_mesh.py', 'strip_elmer.py', 'strip_elmer_cg_repair.py']
    for name in names:
        if not (scripts/name).is_file():
            raise FileNotFoundError(scripts/name)
    for name in ['ElmerGrid','ElmerSolver']:
        if not shutil.which(name):
            raise RuntimeError(f'{name} not found in PATH')
    geometry = json.loads((src/'geometry.json').read_text())
    old = json.loads((src/'mesh_manifest.json').read_text())
    if geometry.get('schema') != 4 or old.get('schema') != 4 or old.get('geometry') != geometry:
        raise RuntimeError('Expected the unchanged v4 geometry and matching 30M manifest')
    if not math.isclose(geometry['strip_thickness'], 0.015, rel_tol=0, abs_tol=1e-10):
        raise RuntimeError('Expected the 15 micrometre geometry')
    if not (src/'case.sif').is_file():
        raise FileNotFoundError(src/'case.sif')
    if not 0 < old['tets'] or not 0 < old['factor'] < 100:
        raise RuntimeError('Invalid baseline mesh manifest')
    factor = a.factor if a.factor is not None else old['factor']*(old['tets']/TARGET)**(1/3)
    dst.mkdir()
    for name in ('geometry.json','case.sif','geometry_hybrid.FCStd'):
        if (src/name).is_file():
            shutil.copy2(src/name, dst/name)
    shutil.copy2(src/'mesh_manifest.json', dst/'baseline_30M_manifest.json')
    # Save the baseline SIF only; the verified CG helper will write a separate SIF.
    env = os.environ.copy()
    env.update(STRIP_TARGET_TETS=str(TARGET), STRIP_MAX_TETS=str(MAX_TETS),
               STRIP_MESH_ATTEMPTS=str(a.attempts), STRIP_MESH_FACTOR=str(factor),
               STRIP_GMSH_THREADS=str(a.threads), OMP_NUM_THREADS=str(a.threads),
               OMP_DYNAMIC='FALSE', OMP_PROC_BIND='close', OMP_PLACES='cores')
    print(f'[INFO] Source: {src}\n[INFO] Output: {dst}', flush=True)
    print(f'[INFO] Baseline: {old["tets"]:,} tetrahedra, factor={old["factor"]:.6g}', flush=True)
    print(f'[INFO] New target: {TARGET:,}; first factor={factor:.6g}; threads={a.threads}', flush=True)
    run([sys.executable,'-u','-c',CHILD,'mesh',scripts/'strip_mesh.py',dst], dst, env, dst/'gmsh_40M.log')
    manifest = json.loads((dst/'mesh_manifest.json').read_text())
    n = manifest['tets']
    if manifest.get('geometry') != geometry or not MIN_TETS <= n <= MAX_TETS:
        raise RuntimeError(f'Mesh not accepted: {n:,} tetrahedra; expected {MIN_TETS:,}..{MAX_TETS:,}')
    print(f'[PASS] Mesh accepted: {n:,} tetrahedra', flush=True)
    run([sys.executable,'-u','-c',CHILD,'convert',scripts/'strip_elmer.py',dst], dst, env, dst/'conversion_40M.log')
    run([sys.executable,'-u',scripts/'strip_elmer_cg_repair.py',dst,
         '--threads',str(a.threads),'--preconditioner','diagonal','--tolerance','1e-10','--max-iters','5000'],
        dst, env, dst/'cg_40M.log')
    vtu = sorted((dst/'elmer_mesh').glob(f'case_cg_diagonal_omp{a.threads}*_t0001.vtu'))
    if len(vtu) != 1:
        raise RuntimeError(f'Expected one CG VTU, found {len(vtu)}')
    print(f'[SUCCESS] {vtu[0]}', flush=True)
    checker = scripts/'check_weighting_field.py'
    pv = shutil.which('pvpython')
    if not a.skip_profile and checker.is_file() and pv:
        run([pv,checker,vtu[0]],dst,env,dst/'profile_40M.log')
        print(f'[INFO] Profile: {dst / "weighting_field_z.csv"}', flush=True)
    else:
        print('[INFO] Profile not run (disabled or pvpython/checker unavailable).', flush=True)
    if not a.skip_report:
        export_report(a, scripts, dst, vtu[0], env)
    print('[DONE] Baseline preserved. Compare the field profiles before accepting mesh convergence.', flush=True)


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError) as e:
        print(f'[ERROR] {e}', file=sys.stderr, flush=True)
        sys.exit(1)
