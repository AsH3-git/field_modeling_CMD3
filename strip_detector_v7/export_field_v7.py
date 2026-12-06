#!/usr/bin/env python3
"""Run with pvpython: one compressed CSV and sampled coordinate-plane maps."""
import argparse, gzip, json, math, shutil, time, subprocess, re, sys
from pathlib import Path
import numpy as np
from vtkmodules.util.numpy_support import vtk_to_numpy
from sampling_base import Sampler, axis, cartesian_batches, profile_plot
from periodic_sampling import PeriodicSampler

HEADER='x_mm,y_mm,z_mm,potential_V,Ex_V_per_m,Ey_V_per_m,Ez_V_per_m,E_magnitude_V_per_m,valid_FEM,inside_PEC'
FMT=['%.9f']*3+['%.9e']*5+['%d','%d']


def write_table(sampler,path,axes,mode,batch):
    if mode=='grid':
        n=math.prod(map(len,axes)); batches=(sampler.sample(p) for p in cartesian_batches(axes,batch))
    else:
        n=sampler.grid.GetNumberOfPoints()
        xyz=vtk_to_numpy(sampler.grid.GetPoints().GetData()); pd=sampler.grid.GetPointData()
        pot=vtk_to_numpy(pd.GetArray(sampler.names['potential'])).reshape(-1)
        field=vtk_to_numpy(pd.GetArray(sampler.names['electric field']))
        def node_batches():
            for i in range(0,n,batch):
                sl=slice(i,min(i+batch,n)); e=field[sl].astype(np.float64)*1000
                p=pot[sl].astype(np.float64); valid=np.isfinite(p)&np.isfinite(e).all(1)
                p[~valid]=np.nan; e[~valid]=np.nan
                yield np.column_stack((xyz[sl],p,e,np.linalg.norm(e,axis=1),valid,np.zeros(len(p))))
        batches=node_batches()
    free=shutil.disk_usage(path.parent).free
    # Conservative disk headroom: estimate of uncompressed text, not a promise of gzip size.
    print(f'[TABLE] {mode}: {n:,} rows; free {free/1e9:.1f} GB; text estimate ~{n*155/1e9:.1f} GB before gzip',flush=True)
    if free < n*155+100_000_000:
        print('[WARNING] Less space than conservative uncompressed estimate; gzip size is data-dependent.',flush=True)
    tmp=path.with_name(path.name+'.part'); done=valid_count=pec_count=0; last=time.monotonic()
    with gzip.open(tmp,'wt',encoding='ascii',newline='',compresslevel=1) as f:
        f.write(HEADER+',native_cell\n')
        for rows in batches:
            native=(np.abs(rows[:,1])<=sampler.pitch/2+1e-9) if mode=='grid' and hasattr(sampler,'pitch') else np.ones(len(rows),bool)
            np.savetxt(f,np.column_stack((rows,native)),delimiter=',',fmt=FMT+['%d'])
            done+=len(rows); valid_count+=int(rows[:,8].sum()); pec_count+=int((rows[:,9]==1).sum())
            if time.monotonic()-last>=15 or done==n:
                print(f'[TABLE] {done:,}/{n:,} ({100*done/n:.2f}%)',flush=True);last=time.monotonic()
    if done!=n: raise RuntimeError(f'Table incomplete: {done} != {n}')
    tmp.replace(path)
    return dict(file=path.name,rows=n,valid_FEM=valid_count,inside_PEC=pec_count,bytes=path.stat().st_size,mode=mode)


def sample_plane(sampler,bounds,dim1,dim2,fixed,step,zoom,batch):
    dim3=3-dim1-dim2
    vals=[]
    for i in (dim1,dim2):
        lo,hi=bounds[i]
        if zoom and i<2: lo,hi=max(lo,-zoom),min(hi,zoom)
        vals.append(axis(lo,hi,step))
    u,v=vals; n=len(u)*len(v)
    if n>20_000_000:raise ValueError(f'Map too large: {n:,} samples; increase --map-step / --zoom-step')
    data=np.empty((n,5),np.float64); valid=np.empty(n,bool)
    for i in range(0,n,batch):
        ids=np.arange(i,min(i+batch,n)); xyz=np.empty((len(ids),3)); xyz[:,dim1]=u[ids%len(u)];xyz[:,dim2]=v[ids//len(u)];xyz[:,dim3]=fixed
        rows=sampler.sample(xyz); data[i:i+len(ids)]=rows[:,3:8];valid[i:i+len(ids)]=rows[:,8]>0
    return u,v,data.reshape(len(v),len(u),5),valid.reshape(len(v),len(u))


def make_maps(sampler,bounds,out,step,zoom_step,batch):
    out.mkdir(); maps=[]
    specs=[(0,2,0.),(1,2,0.),(0,2,1.35),(1,2,1.35),(1,2,2.7),(1,2,5.4)]+[(0,1,z) for z in (-10.,-5.,-1.,-.85,.02,.1,1.,5.,10.)]
    for i,j,fixed in specs:
        k=3-i-j
        if not bounds[k,0]<=fixed<=bounds[k,1]:continue
        for label,zoom,h in [('full',None,step),('central',10.,zoom_step)]:
            name=f'{"XYZ"[i]}{"XYZ"[j]}_{"XYZ"[k]}_{fixed:g}mm_{label}' + ('_periodic' if 1 in (i,j) or (k==1 and abs(fixed)>1.35) else '_native')
            u,v,data,valid=sample_plane(sampler,bounds,i,j,fixed,h,zoom,batch)
            np.savez_compressed(out/(name+'.npz'),u=u,v=v,data=data,valid=valid,axes=np.array([i,j,k]),fixed=fixed,step=h)
            maps.append(dict(name=name,rows=int(data.shape[0]*data.shape[1]),valid=int(valid.sum()),step_mm=h))
            print(f'[MAP] {name}: {data.shape[:2]}',flush=True)
    return maps


def table_axes(g,bb,step):
    axes=[axis(lo,hi,step) for lo,hi in bb]
    # Include thin metal layers explicitly: 0.1 mm by itself misses the lower layer.
    extra_z=[]
    for name in ('z_top','z_bottom','z_fr4'):
        if name in g:
            lo,hi=g[name];extra_z.extend((lo,hi))
            if name!='z_fr4':extra_z.append((lo+hi)/2)
    for z0 in sorted(set(extra_z)):
        if bb[2,0]<=z0<=bb[2,1] and np.min(np.abs(axes[2]-z0))>1e-9:axes[2]=np.sort(np.r_[axes[2],z0])
    return axes

def parse_box_spec(value):
    """Use a non-option-looking token to transport negative coordinates."""
    if not value.startswith('bounds:'):
        raise argparse.ArgumentTypeError('Expected bounds:xmin,xmax,ymin,ymax,zmin,zmax')
    try:
        result = [float(v) for v in value[7:].split(',')]
    except ValueError as exc:
        raise argparse.ArgumentTypeError('Invalid numeric box coordinates') from exc
    if len(result) != 6 or not all(math.isfinite(v) for v in result):
        raise argparse.ArgumentTypeError('Expected six finite box coordinates')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('vtu',type=Path);p.add_argument('--geometry',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--step',type=float,default=.1);p.add_argument('--table',choices=['grid','nodes','none'],default='grid');box_group=p.add_mutually_exclusive_group();box_group.add_argument('--box',nargs=6,type=float);box_group.add_argument('--box-spec',type=parse_box_spec,dest='box_spec',help='bounds:xmin,xmax,ymin,ymax,zmin,zmax (pvpython-safe)');p.add_argument('--map-step',type=float,default=.25);p.add_argument('--zoom-step',type=float,default=.1);p.add_argument('--batch',type=int,default=200000);p.add_argument('--skip-maps',action='store_true');p.add_argument('--allow-ultra-grid',action='store_true');p.add_argument('--plot-python',help='System Python with matplotlib; render before table');p.add_argument('--surface',action=argparse.BooleanOptionalAction,default=True)
    # Some ParaView versions rewrite -10 as --10 before Python sees it.
    # Repair only tokens consisting entirely of a signed numeric literal.
    argv=[v[1:] if re.fullmatch(r'--(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?',v) else v for v in sys.argv[1:]]
    a=p.parse_args(argv)
    if a.box_spec is not None: a.box=a.box_spec
    if not all(math.isfinite(s) and .001<=s<=10 for s in (a.step,a.map_step,a.zoom_step)) or a.step>.1 or a.batch<1: p.error('Table step 0.001..0.1 mm; map steps 0.001..10 mm; batch > 0')
    if a.box and a.table!='grid':p.error('--box requires --table grid')
    g=json.loads(a.geometry.read_text()); raw=Sampler(a.vtu,g);s=PeriodicSampler(raw,g);bounds=np.array(s.bounds).reshape(3,2)
    bb=np.array(a.box).reshape(3,2) if a.box else (np.array([[max(-10,bounds[0,0]),min(10,bounds[0,1])],[max(-5,bounds[1,0]),min(5,bounds[1,1])],bounds[2]]) if a.table=='grid' else bounds)
    if not np.isfinite(bb).all() or (bb[:,0]>=bb[:,1]).any() or (bb[:,0]<bounds[:,0]-2e-5).any() or (bb[:,1]>bounds[:,1]+2e-5).any():p.error('ROI must be inside reconstructed bounds')
    # Guard before allocating enormous coordinate arrays or writing anything.
    approx=math.prod(int(math.ceil((hi-lo)/a.step))+2 for lo,hi in bb)
    if a.table=='grid' and approx>3_000_000_000 and not a.allow_ultra_grid:p.error(f'~{approx:,} samples; restrict --box or explicitly pass --allow-ultra-grid')
    axes=table_axes(g,bb,a.step)
    out=a.output;out.mkdir(parents=True,exist_ok=False)
    meta=dict(status='IN_PROGRESS',vtu=str(a.vtu.resolve()),geometry=str(a.geometry.resolve()),bounds_mm=bounds.tolist(),native_FEM_bounds_mm=np.array(raw.bounds).reshape(3,2).tolist(),y_continuation='translation modulo 2.7 mm; not independently solved outside native cell',table_bounds_mm=bb.tolist(),step_mm=a.step,field_factor=1000,units='coordinates mm; potential V; fields V/m',table_order='X fastest, then Y, then Z; exact endpoints and metal layer faces/centers inserted along Z; native node order for nodes mode',valid_FEM='1=finite native or periodically continued value; 0=undefined',native_cell='1=within original FEM interval; 0=periodically continued (not independently solved)',inside_PEC='1=conductor interior excluded from solve; fields and potential NaN there; 0=not interior',notes='Periodic continuation is provisional until separate seam checks pass. Elmer nodal field may be averaged at interfaces. Interpolation step is not FEM resolution. For |y| > 1.35 mm grid rows and maps are periodic continuation, not independent FEM. Nodes mode contains only native cell.')
    def save(): (out/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    save()
    # Basic independent field sanity check; not a substitute for a convergence study.
    pd=s.grid.GetPointData(); pot=vtk_to_numpy(pd.GetArray(s.names['potential']));pmin,pmax=float(np.nanmin(pot)),float(np.nanmax(pot))
    if not np.isfinite(pot).all():raise RuntimeError('Nonfinite VTU potential')
    if pmin < -1e-5 or pmax > 1.00001:print(f'[WARNING] Potential outside [0,1] V: {pmin}, {pmax}',flush=True)
    meta['potential_range_V']=[pmin,pmax]
    # Spot-check all four 1 V electrodes and central 0 V strip at top-face centers.
    electrodes=[s0 for s0 in g['solids'] if s0['role']=='signal' or (s0.get('name','').startswith('top_') and s0.get('strip_index')==0)]
    if electrodes:
        samples=[]
        for el in electrodes:
            b=el['box'];samples.append([b[0]+b[3]/2,b[1]+b[4]/2,b[2]+b[5]])
        checks=raw.sample(np.asarray(samples));meta['electrode_surface_checks']=[]
        for el,r in zip(electrodes,checks):
            meta['electrode_surface_checks'].append(dict(name=el.get('name','signal'),expected_V=el['potential_V'],valid=bool(r[8]),potential_V=float(r[3]) if r[8] else None))
            if r[8] and abs(r[3]-el['potential_V'])>1e-5:raise RuntimeError(f'Wrong potential on {el.get("name","signal")}: {r[3]} V')
            if not r[8]:print(f'[WARNING] Exact surface probe invalid for {el.get("name","signal")}; inspect the mesh audit',flush=True)

    z=np.array([-10.,-5.,-1.,.1,1.,5.,10.]);z=z[(z>=bounds[2,0])&(z<=bounds[2,1])];points=np.column_stack((np.zeros(len(z)),np.zeros(len(z)),z))
    if len(z):
        key=s.sample(points)
        summary=['X=Y=0 (grounded top strip, bottom gap); field in V/m',HEADER]+[','.join(f'{x:.9g}' for x in r) for r in key]
        (out/'summary.txt').write_text('\n'.join(summary)+'\n',encoding='utf-8'); print('\n'.join(summary),flush=True)
    # Maps and profiles first, so they are available even during large CSV export.
    if not a.skip_maps:
        meta['maps']=make_maps(s,bounds,out/'map_data',a.map_step,a.zoom_step,a.batch)
        profiles=out/'profiles';profiles.mkdir()
        for i in range(3):
            coords=axis(*bounds[i],a.step);xyz=np.zeros((len(coords),3));xyz[:,i]=coords
            rows=np.concatenate([s.sample(xyz[k:k+a.batch]) for k in range(0,len(xyz),a.batch)])
            profile_plot(profiles/f'axis_{"XYZ"[i]}.svg',rows,i,f'{"XYZ"[i]} axis, other coordinates zero')
        save()
        if a.plot_python:
            subprocess.run([a.plot_python,str(Path(__file__).resolve().with_name('plot_field_maps.py')),str(out)]+(['--surface'] if a.surface else []),check=True)
    if a.table!='none':meta['table']=write_table(s,out/'field_all.csv.gz',axes,a.table,a.batch)
    meta['grid_axis_counts']=[len(v) for v in axes] if a.table=='grid' else None
    meta['status']='COMPLETE';save();print(f'[SUCCESS] {out}',flush=True)

if __name__=='__main__':main()
