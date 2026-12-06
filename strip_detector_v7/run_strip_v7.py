#!/usr/bin/env python3
"""Build v7 geometry, mesh, audit, CG+Diagonal solve and export. No overwrite."""
import argparse, json, math, os, shutil, subprocess, sys
from pathlib import Path
from strip_geometry import geometry

HERE=Path(__file__).resolve().parent
CONVERT='''import strip_elmer as e, shutil
expected=e.prepare_msh()
e.convert_mesh(shutil.which('ElmerGrid'),expected)
e.write_sif()
'''

def run(cmd,cwd,env,log):
    print('[CMD]', ' '.join(map(str,cmd)),flush=True)
    with log.open('w',encoding='utf-8') as f,subprocess.Popen(list(map(str,cmd)),cwd=cwd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace',bufsize=1) as proc:
        for line in proc.stdout:print(line,end='',flush=True);f.write(line);f.flush()
        rc=proc.wait()
    if rc:raise RuntimeError(f'Process failed ({rc}): {log}')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=Path.home()/'fem_detector_v7_40M');p.add_argument('--threads',type=int,default=8);p.add_argument('--target',type=int,default=40_000_000);p.add_argument('--factor',type=float,default=1.0);p.add_argument('--attempts',type=int,default=4);p.add_argument('--periods-x',type=int,default=73);p.add_argument('--periods-y',type=int,choices=[1],default=1);p.add_argument('--x-margin',type=float,default=100.);p.add_argument('--y-margin',type=float,choices=[0.],default=0.);p.add_argument('--no-cad',action='store_true',help='Generate exact JSON without FreeCAD; Gmsh uses JSON');p.add_argument('--skip-report',action='store_true');p.add_argument('--report-only',action='store_true');p.add_argument('--vtu',type=Path);p.add_argument('--report-output',type=Path);p.add_argument('--table',choices=['grid','nodes','none'],default='grid');p.add_argument('--step',type=float,default=.1);p.add_argument('--box',nargs=6,type=float);p.add_argument('--map-step',type=float,default=.25);p.add_argument('--zoom-step',type=float,default=.1);p.add_argument('--batch',type=int,default=200000);p.add_argument('--surface',action=argparse.BooleanOptionalAction,default=True);p.add_argument('--allow-ultra-grid',action='store_true');a=p.parse_args()
    if min(a.threads,a.target,a.attempts,a.batch)<1 or not 0<a.factor<100:p.error('Invalid calculation parameters')
    if not .001<=a.step<=.1 or not all(.001<=s<=10 for s in (a.map_step,a.zoom_step)):p.error('Invalid sampling steps')
    if a.report_only and a.skip_report:p.error('Conflicting report options')
    if a.box and a.table!='grid':p.error('--box requires grid table')
    if a.vtu and not a.report_only:p.error('--vtu requires --report-only')
    root=a.output.expanduser().resolve();report=(a.report_output or root/'field_report').expanduser().resolve()
    if not a.skip_report:
        if not shutil.which('pvpython'):raise RuntimeError('pvpython not found; use --skip-report or install ParaView')
        subprocess.run([sys.executable,'-c','import numpy, matplotlib'],check=True)
        if report.exists():raise FileExistsError(report)
    env=os.environ.copy();env.update(STRIP_ROOT=str(root),STRIP_PERIODS_X=str(a.periods_x),STRIP_PERIODS_Y=str(a.periods_y),STRIP_X_MARGIN=str(a.x_margin),STRIP_Y_MARGIN=str(a.y_margin),STRIP_TARGET_TETS=str(a.target),STRIP_MAX_TETS=str(int(a.target*1.1)),STRIP_MESH_FACTOR=str(a.factor),STRIP_MESH_ATTEMPTS=str(a.attempts),STRIP_GMSH_THREADS=str(a.threads),OMP_NUM_THREADS=str(a.threads),OMP_DYNAMIC='FALSE',OMP_PROC_BIND='close',OMP_PLACES='cores',PYTHONPATH=str(HERE)+os.pathsep+env.get('PYTHONPATH',''))
    if not a.report_only:
        g=geometry(a.periods_x,a.periods_y,a.x_margin,a.y_margin)
        for cmd in ('ElmerGrid','ElmerSolver')+(() if a.no_cad else ('freecadcmd',)):
            if not shutil.which(cmd):raise RuntimeError(f'{cmd} not in PATH')
        subprocess.run([sys.executable,'-c','import gmsh, numpy'],check=True)
        root.mkdir(parents=True,exist_ok=False)
        run([sys.executable,HERE/'strip_geometry.py','--json-only'] if a.no_cad else ['freecadcmd',HERE/'strip_geometry.py'],root,env,root/'geometry.log')
        if json.loads((root/'geometry.json').read_text())!=g:raise RuntimeError('Generated geometry does not match requested geometry')
        run([sys.executable,'-u',HERE/'strip_mesh.py'],root,env,root/'gmsh.log')
        m=json.loads((root/'mesh_manifest.json').read_text())
        if m['geometry']!=g or not .9*a.target<=m['tets']<=1.1*a.target:raise RuntimeError('Mesh outside target range; inspect gmsh.log and choose a fresh output / new factor')
        run([sys.executable,'-u','-c',CONVERT],root,env,root/'conversion.log')
        run([sys.executable,'-u',HERE/'audit_strip_v7.py',root],root,env,root/'audit.log')
        run([sys.executable,'-u',HERE/'strip_elmer_cg_repair.py',root,'--threads',a.threads,'--preconditioner','diagonal','--tolerance','1e-10','--max-iters','5000'],root,env,root/'cg.log')
    if a.skip_report:return
    if a.vtu:vtu=a.vtu.expanduser().resolve()
    else:
        files=sorted((root/'elmer_mesh').glob('case_cg_diagonal_omp*_t0001.vtu'))
        if len(files)!=1:raise RuntimeError(f'Expected exactly one CG VTU; found {len(files)}; use --vtu')
        vtu=files[0]
    if not vtu.is_file():raise FileNotFoundError(vtu)
    # A report-only rerun must use a previously accepted solve, not an arbitrary stale VTU.
    if a.report_only:
        from strip_elmer_cg_repair import check_residual
        prefix=vtu.stem.rsplit('_t',1)[0]
        log=root/(prefix+'.log')
        if not log.is_file():raise FileNotFoundError(f'Cannot verify CG residual: {log}')
        check_residual(log.read_text(errors='replace'),1e-10)
    gp=root/'geometry.json';g=json.loads(gp.read_text());
    if g.get('schema')!=7:raise RuntimeError('Expected v7 geometry; set --output to the matching calculation directory')
    from strip_geometry import validate
    validate(g)
    report.parent.mkdir(parents=True,exist_ok=True)
    cmd=['pvpython',HERE/'export_field_v7.py',vtu,'--geometry',gp,'--output',report,'--table',a.table,'--step',a.step,'--map-step',a.map_step,'--zoom-step',a.zoom_step,'--batch',a.batch,'--plot-python',sys.executable]
    # Default ROI is already defined by export_field_v7.py. Do not send
    # bare negative arguments through ParaView's vtkCLIOptions parser.
    if a.table=='grid' and a.box is not None:
        cmd+=['--box-spec','bounds:'+','.join(map(str,a.box))]
    if a.allow_ultra_grid:cmd+=['--allow-ultra-grid']
    cmd+=['--surface' if a.surface else '--no-surface']
    # Maps and plots are finished before the long table export.
    run(cmd,root,env,report.parent/(report.name+'_export.log'))
    print('[DONE]',report,flush=True)

if __name__=='__main__':main()
