#!/usr/bin/env python3
"""pvpython: inspect native cell seams, mirror symmetry and reconstruct field.
Exit 0 = sampled checks pass; 2 = fail; 3 = insufficient coverage.
The reconstruction is not an independent FEM solution.
"""
import argparse, csv, json, math, sys, re
from pathlib import Path
import numpy as np
from sampling_base import Sampler, axis, cartesian_batches
from periodic_sampling import PeriodicSampler
from export_field_v7 import table_axes, sample_plane
from strip_geometry import validate
from strip_elmer_cg_repair import check_residual
from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy
from vtkmodules.vtkCommonDataModel import vtkRectilinearGrid
from vtkmodules.vtkIOXML import vtkXMLRectilinearGridWriter


def evaluate(raw, periodic, step=.1, field_abs=.1, field_rel=.05, voltage_abs=1e-4, h=.02):
    g=periodic.geometry; H=g['pitch']/2
    # Full X sampled more coarsely, central X at the requested diagnostic step.
    b=np.array(raw.bounds).reshape(3,2); x=np.unique(np.r_[axis(*b[0],max(step,1.)),axis(max(-10,b[0,0]),min(10,b[0,1]),step)])
    z=axis(b[2,0]+.001,b[2,1]-.001,step)
    # Nodal field is averaged across material interfaces. Sample bulk, not interfaces.
    interfaces=np.unique(np.r_[g['z_top'],g['z_bottom'],g['z_fr4']]); z=z[np.min(np.abs(z[:,None]-interfaces),axis=1)>.03]
    X,Z=np.meshgrid(x,z); x=X.ravel();z=Z.ravel()
    def points(y):return np.column_stack((x,np.full(len(x),y),z))
    def sample(y):return raw.sample(points(y))
    a,b0=sample(-H),sample(H); am,bm=sample(-H+h),sample(H-h); am2,bm2=sample(-H+2*h),sample(H-2*h)
    # Do not silently drop invalid dielectric probes; separately count expected PEC.
    expected=~periodic.interior(points(-H)) & ~periodic.interior(points(H))
    valid=expected & np.logical_and.reduce([r[:,8]>0 for r in (a,b0,am,bm,am2,bm2)])
    # At exact dielectric/PEC sides, skip invalid rather than treat as zero; coverage gate.
    idx=np.flatnonzero(valid); n=len(idx); expected_n=int(expected.sum()); coverage=n/max(1,expected_n)
    if n==0: return {'status':'INCONCLUSIVE','coverage':coverage,'expected':expected_n,'valid':0},np.empty((0,14))
    a,b0,am,bm,am2,bm2=[r[idx] for r in (a,b0,am,bm,am2,bm2)]
    # Compare independent native traces BEFORE folding. Vector components in the same Cartesian frame.
    scale=np.maximum(a[:,7],b0[:,7]); e_tol=field_abs+field_rel*scale
    dv=a[:,3]-b0[:,3]; dex=a[:,4]-b0[:,4]; dey=a[:,5]-b0[:,5]; dez=a[:,6]-b0[:,6]
    # In a reflection-symmetric periodic cell, Ey=0 at both mid-strip cuts.
    # Second-order one-sided derivative of the independently sampled potential (V/mm -> V/m).
    fd_l=-1000*(-3*a[:,3]+4*am[:,3]-am2[:,3])/(2*h)
    fd_r=-1000*(3*b0[:,3]-4*bm[:,3]+bm2[:,3])/(2*h)
    # Interior mirror pair: potential/Ex/Ez even, Ey odd. Use multiple positions.
    checks={}
    def metric(name,diff,tol):
        q=np.abs(diff); t=np.broadcast_to(tol,q.shape)
        checks[name]={'max_abs':float(q.max()),'rms':float(np.sqrt(np.mean(q*q))), 'failed':int(np.count_nonzero(q>t)), 'samples':int(len(q)), 'max_ratio':float(np.max(q/t))}
    metric('seam_V',dv,voltage_abs); metric('seam_Ex_Vm',dex,e_tol);metric('seam_Ey_Vm',dey,e_tol);metric('seam_Ez_Vm',dez,e_tol)
    metric('left_Ey_Vm',a[:,5],e_tol);metric('right_Ey_Vm',b0[:,5],e_tol)
    metric('left_Ey_from_potential_Vm',fd_l,e_tol);metric('right_Ey_from_potential_Vm',fd_r,e_tol)
    mirror_coverage=[]
    for y in (.2,.6,1.0,H-h):
        l,r=sample(-y),sample(y); expected_m=~periodic.interior(points(-y))&~periodic.interior(points(y)); m=expected_m&(l[:,8]>0)&(r[:,8]>0)
        mirror_coverage.append(float(m.sum()/max(1,expected_m.sum())))
        if not m.any():continue
        l,r=l[m],r[m]; t=field_abs+field_rel*np.maximum(l[:,7],r[:,7]); tag=f'mirror_y{y:g}'
        metric(tag+'_V',l[:,3]-r[:,3],voltage_abs)
        for k,name,sign in [(4,'Ex',1),(5,'Ey',-1),(6,'Ez',1)]:metric(tag+'_'+name+'_Vm',l[:,k]-sign*r[:,k],t)
    # Include the potential range and check no silent acceptance of invalid samples.
    failed=sum(v['failed'] for v in checks.values()); status='FAIL' if failed else ('PASS' if min([coverage]+mirror_coverage)>=.99 else 'INCONCLUSIVE')
    rows=np.column_stack((x[idx],z[idx],a[:,3],b0[:,3],dv,a[:,4],b0[:,4],a[:,5],b0[:,5],a[:,6],b0[:,6],fd_l,fd_r,e_tol))
    return dict(status=status,coverage=coverage,expected=expected_n,valid=n,mirror_coverage=mirror_coverage,thresholds=dict(potential_V=voltage_abs,field_abs_Vm=field_abs,field_relative=field_rel,derivative_step_mm=h),metrics=checks,scope='sampled bulk traces and mirror symmetry, not full physical validation'),rows


def electrode_checks(raw,g):
    """Check accepted nodal VTU, independent of the periodic wrapping/probe."""
    xyz=vtk_to_numpy(raw.grid.GetPoints().GetData());pd=raw.grid.GetPointData()
    v=vtk_to_numpy(pd.GetArray(raw.names['potential'])).reshape(-1)
    e=vtk_to_numpy(pd.GetArray(raw.names['electric field']))
    finite=bool(np.isfinite(v).all() and np.isfinite(e).all())
    if not finite:return {'pass':False,'finite':False,'electrodes':[]}
    tol=2e-6 # mm: allow single precision VTU coordinate rounding near the active cluster
    top=g['z_top'][1]; q=np.abs(xyz[:,2]-top)<=tol
    xx=xyz[q,0]; yy=xyz[q,1]; vv=v[q]; checks=[]
    for spec in g['solids']:
        if not spec['name'].startswith('top_') or spec['strip_index'] not in (-2,-1,0,1,2):continue
        a,b,c,dx,dy,dz=spec['box']; m=(xx>=a-tol)&(xx<=a+dx+tol)&(yy>=b-tol)&(yy<=b+dy+tol)
        n=int(m.sum()); err=float(np.max(np.abs(vv[m]-spec['potential_V']))) if n else None
        checks.append({'name':spec['name'],'expected_V':spec['potential_V'],'nodes_on_top_face':n,'max_error_V':err,'pass':bool(n and err<=1e-5)})
    rng=[float(v.min()),float(v.max())]
    return {'pass':bool(len(checks)==5 and all(c['pass'] for c in checks) and rng[0]>=-1e-5 and rng[1]<=1.00001),'finite':True,'potential_range_V':rng,'electrodes':checks,'tolerance_V':1e-5}


def reconstruct(s,g,path,step,batch):
    bb=np.array(s.bounds).reshape(3,2); axes=table_axes(g,bb,step); n=math.prod(map(len,axes))
    if n>60_000_000:raise ValueError(f'{n:,} points; increase --reconstruct-step (limit 60 million)')
    print(f'[RECONSTRUCT] {n:,} points, step <= {step:g} mm',flush=True)
    # Rectilinear VTK grid, not a copied tetrahedral mesh; native and repeated points distinguishable.
    phi=np.empty(n,np.float64); E=np.empty((n,3),np.float64); mag=np.empty(n,np.float64); valid=np.empty(n,np.uint8); pec=np.empty(n,np.uint8); native=np.empty(n,np.uint8)
    j=0
    for p in cartesian_batches(axes,batch):
        r=s.sample(p); k=j+len(p); phi[j:k]=r[:,3]; E[j:k]=r[:,4:7];mag[j:k]=r[:,7];valid[j:k]=r[:,8];pec[j:k]=r[:,9];native[j:k]=np.abs(p[:,1])<=g['pitch']/2+1e-9;j=k
        if j==n or j//2_000_000!=(j-len(p))//2_000_000:print(f'[RECONSTRUCT] {j:,}/{n:,}',flush=True)
    if j!=n:raise RuntimeError('Incomplete reconstruction')
    grid=vtkRectilinearGrid();grid.SetDimensions(*map(len,axes))
    for method,arr in zip((grid.SetXCoordinates,grid.SetYCoordinates,grid.SetZCoordinates),axes):method(numpy_to_vtk(np.ascontiguousarray(arr),deep=True))
    pd=grid.GetPointData()
    # Keep NumPy owners alive through Write, avoid double copying the large arrays.
    for name,val in [('potential_V',phi),('electric_field_V_per_m',E),('E_magnitude_V_per_m',mag),('valid_FEM_or_periodic',valid),('inside_PEC',pec),('native_cell',native)]:
        a=numpy_to_vtk(val,deep=False);a.SetName(name);pd.AddArray(a)
    pd.SetActiveScalars('potential_V');pd.SetActiveVectors('electric_field_V_per_m')
    tmp=path.with_name(path.stem+'.part.vtr')
    w=vtkXMLRectilinearGridWriter();w.SetFileName(str(tmp));w.SetInputData(grid);w.SetDataModeToAppended();w.SetCompressorTypeToZLib()
    if w.Write()!=1:raise RuntimeError(f'Failed to write {path}')
    tmp.replace(path)
    return {'path':str(path),'points':n,'axis_counts':list(map(len,axes)),'bounds_mm':bb.tolist(),'step_mm':step,'units':'coordinates mm; potential V; electric field V/m','interpretation':'periodic continuation; not independent FEM outside native cell'}


def compare_reference(s, path, step=.2, batch=200000):
    """Optional independent wider-cell VTU, same physics/units, sampled over overlap."""
    ref=Sampler(path,None); b=np.array(ref.bounds).reshape(3,2); native=np.array(s.base.bounds).reshape(3,2)
    if not np.allclose(b[[0,2]],native[[0,2]],atol=2e-5,rtol=0) or b[1,0]>=-s.pitch/2 or b[1,1]<=s.pitch/2:raise ValueError('Reference must span more than one Y cell, with same X/Z bounds')
    bounds=np.array([[-10,10],[max(b[1,0],s.bounds[2]),min(b[1,1],s.bounds[3])],native[2]])
    axes=[axis(*q,step) for q in bounds]; total=math.prod(map(len,axes));
    if total>20_000_000:raise ValueError('Reference comparison too large; increase --reference-step')
    ss=np.zeros(4); mx=np.zeros(4); n=expected=0
    for p in cartesian_batches(axes,batch):
        a=s.sample(p);r=ref.sample(p);m=(a[:,8]>0)&(r[:,8]>0);expected+=int((a[:,8]>0).sum()); d=a[m,3:7]-r[m,3:7]
        if len(d):ss+=np.sum(d*d,axis=0);mx=np.maximum(mx,np.max(np.abs(d),axis=0));n+=len(d)
    return {'reference':str(path),'valid_pairs':n,'expected_pairs':expected,'coverage':n/max(1,expected),'rms_V_and_Vm':(np.sqrt(ss/n).tolist() if n else None),'max_abs_V_and_Vm':mx.tolist() if n else None,'note':'Independent comparison only if reference actually solves the same physics; no automatic equivalence verdict.'}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path,nargs='?',default=Path.home()/'fem_detector_v7_40M');p.add_argument('--vtu',type=Path);p.add_argument('--output',type=Path);p.add_argument('--step',type=float,default=.1);p.add_argument('--field-abs',type=float,default=.1);p.add_argument('--field-rel',type=float,default=.05);p.add_argument('--voltage-abs',type=float,default=1e-4);p.add_argument('--derivative-step',type=float,default=.02);p.add_argument('--reconstruct-step',type=float,default=.5);p.add_argument('--y-range',type=float,nargs=2,default=[-100.,100.]);p.add_argument('--no-reconstruct',action='store_true');p.add_argument('--reconstruct-on-fail',action='store_true');p.add_argument('--batch',type=int,default=200000);p.add_argument('--reference-vtu',type=Path);p.add_argument('--reference-step',type=float,default=.2)
    # Same pvpython CLI issue for custom negative --y-range values.
    argv=[v[1:] if re.fullmatch(r'--(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?',v) else v for v in sys.argv[1:]]
    a=p.parse_args(argv)
    if not all(math.isfinite(v) and v>0 for v in (a.step,a.field_abs,a.field_rel,a.voltage_abs,a.derivative_step,a.reconstruct_step,a.reference_step)) or a.step<.01 or a.derivative_step>=.2 or a.batch<1 or not all(math.isfinite(v) for v in a.y_range) or not a.y_range[0]<a.y_range[1]:p.error('Invalid diagnostic parameters')
    root=a.root.expanduser().resolve();g=json.loads((root/'geometry.json').read_text());validate(g)
    files=sorted((root/'elmer_mesh').glob('case_cg_diagonal_omp*_t0001.vtu'))
    vtu=a.vtu or (files[0] if len(files)==1 else None)
    if vtu is None:p.error('Expected exactly one accepted VTU; use --vtu')
    vtu=vtu.expanduser().resolve();log=root/(vtu.stem.rsplit('_t',1)[0]+'.log');n,res=check_residual(log.read_text(errors='replace'),1e-10)
    raw=Sampler(vtu,g);s=PeriodicSampler(raw,g,a.y_range)
    out=(a.output or root/'periodicity_check').expanduser().resolve();out.mkdir(parents=True,exist_ok=False)
    result,rows=evaluate(raw,s,a.step,a.field_abs,a.field_rel,a.voltage_abs,a.derivative_step);result.update(vtu=str(vtu),linear_iterations=n,linear_residual=res)
    result['electrode_checks']=electrode_checks(raw,g)
    if not result['electrode_checks']['pass']:result['status']='FAIL'
    np.savetxt(out/'seam_comparison.csv',rows,delimiter=',',header='x_mm,z_mm,V_left,V_right,dV,Ex_left,Ex_right,Ey_left,Ey_right,Ez_left,Ez_right,Ey_left_from_V,Ey_right_from_V,E_tolerance_Vm',comments='',fmt='%.10e')
    def save(): (out/'periodicity_report.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    save();print(json.dumps(result,indent=2),flush=True)
    if a.reference_vtu:result['independent_reference']=compare_reference(s,a.reference_vtu,a.reference_step,a.batch);save()
    if not a.no_reconstruct and (result['status']=='PASS' or a.reconstruct_on_fail):
        result['reconstruction']=reconstruct(s,g,out/'periodic_field.vtr',a.reconstruct_step,a.batch);save()
    elif not a.no_reconstruct: print('[WARNING] Reconstruction skipped because checks did not pass; use --reconstruct-on-fail for diagnostic visualization only.',flush=True)
    print('[PERIODICITY]',result['status'],flush=True)
    return {'PASS':0,'FAIL':2,'INCONCLUSIVE':3}[result['status']]

if __name__=='__main__':sys.exit(main())
