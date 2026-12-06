#!/usr/bin/env python3
"""Export Elmer v4 VTU as readable SI field tables, profiles and sections.
Run with pvpython. Coordinates in the original v4 VTU are in mm.
"""
import argparse
import gzip
import json
import math
from pathlib import Path
import shutil
import sys
import time
from xml.sax.saxutils import escape

import numpy as np
from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkPolyData, vtkStaticCellLocator, vtkCellLocatorStrategy
from vtkmodules.vtkFiltersCore import vtkProbeFilter
from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridReader

HEADER = 'x_mm,y_mm,z_mm,potential_V,Ex_V_per_m,Ey_V_per_m,Ez_V_per_m,E_magnitude_V_per_m,valid,inside_PEC'
FMT = ['%.9f']*3 + ['%.12e']*5 + ['%d','%d']
AXES = 'XYZ'


def axis(lo, hi, step):
    """Zero-anchored grid plus exact endpoints; no interval exceeds step."""
    k0 = math.ceil((lo-1e-10)/step)
    k1 = math.floor((hi+1e-10)/step)
    values = np.arange(k0, k1+1, dtype=np.float64)*step
    values = values[(values > lo+1e-9) & (values < hi-1e-9)]
    return np.r_[lo, values, hi] if hi > lo else np.array([lo])


def normalized(name):
    return ' '.join(name.lower().split())


class Sampler:
    def __init__(self, path, geometry):
        self.reader = vtkXMLUnstructuredGridReader()
        self.reader.SetFileName(str(path)); self.reader.UpdateInformation()
        for sel in (self.reader.GetPointDataArraySelection(), self.reader.GetCellDataArraySelection()):
            for i in range(sel.GetNumberOfArrays()):
                name = sel.GetArrayName(i)
                if normalized(name) in ('potential', 'electric field'):
                    sel.EnableArray(name)
                else:
                    sel.DisableArray(name)
        self.reader.Update()
        self.grid = self.reader.GetOutput()
        if not self.grid.GetNumberOfCells():
            raise RuntimeError('Empty VTU or reader failure')
        pd = self.grid.GetPointData()
        self.names = {normalized(pd.GetArrayName(i)): pd.GetArrayName(i) for i in range(pd.GetNumberOfArrays()) if pd.GetArrayName(i)}
        for name, n in [('potential',1),('electric field',3)]:
            if name not in self.names or pd.GetArray(self.names[name]).GetNumberOfComponents() != n:
                raise RuntimeError(f'Missing nodal {name!r} ({n} components). Found {self.names}')
        self.bounds = tuple(self.grid.GetBounds())
        self.pec = []
        if geometry is not None:
            if geometry.get('schema') != 4:
                raise ValueError('Expected v4 geometry.json')
            b = geometry['outer']; expected = np.array([[b[i],b[i]+b[i+3]] for i in range(3)]).ravel()
            if not np.allclose(expected, self.bounds, rtol=0, atol=2e-5):
                raise ValueError('VTU bounds differ from geometry.json')
            for s in geometry['solids']:
                if s['role'] in ('signal','ground'):
                    b = np.array(s['box']); self.pec.append((b[:3], b[:3]+b[3:]))
        print(f'[INFO] VTU points={self.grid.GetNumberOfPoints():,}, cells={self.grid.GetNumberOfCells():,}; bounds={self.bounds}',flush=True)
        print('[INFO] Building reusable VTK spatial locator...',flush=True)
        self.locator = vtkStaticCellLocator(); self.locator.SetDataSet(self.grid); self.locator.BuildLocator()
        self.strategy = vtkCellLocatorStrategy(); self.strategy.SetCellLocator(self.locator)
        self.probe = vtkProbeFilter(); self.probe.SetSourceData(self.grid)
        self.probe.SetFindCellStrategy(self.strategy)
        self.probe.SetComputeTolerance(False); self.probe.SetTolerance(1e-7)
        if hasattr(self.probe,'SetSnapToCellWithClosestPoint'):
            self.probe.SetSnapToCellWithClosestPoint(False)
        self.poly = vtkPolyData(); self.probe.SetInputData(self.poly)

    def sample(self, xyz):
        xyz = np.ascontiguousarray(xyz, dtype=np.float64)
        points = vtkPoints(); points.SetData(numpy_to_vtk(xyz,deep=True)); self.poly.SetPoints(points); self.poly.Modified()
        self.probe.Update()
        pd = self.probe.GetOutput().GetPointData()
        mask = pd.GetArray('vtkValidPointMask')
        if mask is None:
            raise RuntimeError('No vtkValidPointMask')
        valid = vtk_to_numpy(mask).astype(bool)
        p = vtk_to_numpy(pd.GetArray(self.names['potential'])).reshape(-1).astype(np.float64,copy=True)
        e = vtk_to_numpy(pd.GetArray(self.names['electric field'])).reshape(-1,3).astype(np.float64,copy=True)*1000.0
        inside = np.zeros(len(xyz),dtype=bool)
        for lo,hi in self.pec:
            inside |= np.all((xyz > lo+1e-8)&(xyz < hi-1e-8),axis=1)
        valid &= ~inside & np.isfinite(p) & np.all(np.isfinite(e),axis=1)
        p[~valid] = np.nan; e[~valid] = np.nan
        return np.column_stack((xyz,p,e,np.linalg.norm(e,axis=1),valid,inside.astype(int) if self.pec else np.full(len(xyz),-1)))


def dump_rows(f, rows):
    np.savetxt(f,rows,delimiter=',',fmt=FMT)


def write_csv(path, rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        f.write(HEADER+'\n'); dump_rows(f,rows)


def profile_plot(path, rows, dim, title):
    """Standalone vector charts, no matplotlib or Qt dependency."""
    x = rows[:,dim]; width=1000; left=95; right=970; panel=245; top=64
    colors = ['#1765ad','#d34b35','#27824e','#7950a1']
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{top+3*panel+45}" viewBox="0 0 {width} {top+3*panel+45}">', '<rect width="100%" height="100%" fill="white"/>',f'<text x="{width/2}" y="28" text-anchor="middle" font-size="20" font-weight="bold">{escape(title)}</text>']
    xmin,xmax=float(x.min()),float(x.max())
    def X(v):return left+(v-xmin)/(xmax-xmin or 1)*(right-left)
    configs=[('Potential (V)',[(rows[:,3],'Potential',colors[0])],False),('Electric field (V/m)',[(rows[:,j],n,c) for j,n,c in zip(range(4,8),['Ex','Ey','Ez','|E|'],colors)],False),('Field magnitude (V/m), log scale',[(rows[:,7],'|E|',colors[3])],True)]
    for i,(label,series,log) in enumerate(configs):
        ytop=top+i*panel+30; ybottom=ytop+165
        transformed=[]
        for vals,name,c in series:
            vals=vals.copy()
            if log:
                vals[vals<=0]=np.nan
                with np.errstate(invalid='ignore',divide='ignore'): vals=np.log10(vals)
            transformed.append((vals,name,c))
        allv=np.concatenate([v[np.isfinite(v)] for v,_,_ in transformed]); lo,hi=(float(allv.min()),float(allv.max())) if allv.size else (0.,1.)
        if lo==hi: lo-=max(abs(lo)*.05,.01);hi+=max(abs(hi)*.05,.01)
        pad=.05*(hi-lo);lo-=pad;hi+=pad
        def Y(v):return ybottom-(v-lo)/(hi-lo)*(ybottom-ytop)
        parts.append(f'<text x="{left}" y="{ytop-12}" font-size="15" font-weight="bold">{escape(label)}</text>')
        for j,t in enumerate(np.linspace(lo,hi,5)):
            y=Y(t); lab=f'{10**t:.2g}' if log else f'{t:.3g}'
            parts.append(f'<path d="M{left} {y:.2f}H{right}" stroke="#d8dfe6"/><text x="{left-9}" y="{y+4:.2f}" text-anchor="end" font-size="12">{lab}</text>')
        for t in np.linspace(xmin,xmax,7):
            xx=X(t); parts.append(f'<path d="M{xx:.2f} {ytop}V{ybottom}" stroke="#e9edf0"/><text x="{xx:.2f}" y="{ybottom+17}" text-anchor="middle" font-size="12">{t:.4g}</text>')
        parts.append(f'<path d="M{left} {ytop}V{ybottom}H{right}" fill="none" stroke="#26313d"/>')
        for j,(vals,name,c) in enumerate(transformed):
            finite=np.isfinite(vals); edges=np.flatnonzero(np.diff(np.r_[False,finite,False]))
            for a,b in zip(edges[::2],edges[1::2]):
                if b-a==1:parts.append(f'<circle cx="{X(x[a]):.2f}" cy="{Y(vals[a]):.2f}" r="2" fill="{c}"/>');continue
                coords=' '.join(f'{X(xx):.2f},{Y(yy):.2f}' for xx,yy in zip(x[a:b],vals[a:b]))
                parts.append(f'<polyline points="{coords}" fill="none" stroke="{c}" stroke-width="1.7"/>')
            lx=right-95*len(transformed)+95*j;parts.append(f'<path d="M{lx} {ytop-18}h18" stroke="{c}" stroke-width="2"/><text x="{lx+23}" y="{ytop-14}" font-size="12">{escape(name)}</text>')
    parts.append(f'<text x="{(left+right)/2}" y="{top+3*panel+8}" text-anchor="middle" font-size="15">{AXES[dim]} (mm)</text>')
    parts.append('<text x="95" y="'+str(top+3*panel+28)+'" font-size="12" fill="#52606b">Missing/PEC points are gaps. Values interpolated from nodal VTU fields.</text></svg>')
    path.write_text('\n'.join(parts),encoding='utf-8')


def sample_profile(sampler, axis_values, dim, fixed, path, graph, batch):
    xyz=np.tile(np.array(fixed,dtype=float),(len(axis_values),1));xyz[:,dim]=axis_values
    rows=np.concatenate([sampler.sample(xyz[i:i+batch]) for i in range(0,len(xyz),batch)])
    write_csv(path,rows)
    title=f'{AXES[dim]} profile | '+', '.join(f'{AXES[j]}={fixed[j]:g} mm' for j in range(3) if j!=dim)
    profile_plot(graph,rows,dim,title)
    if dim in (0,1) and axis_values[0]<-10 and axis_values[-1]>10:
        zoom=rows[np.abs(rows[:,dim])<=10+1e-9]
        if len(zoom)>1: profile_plot(graph.with_name(graph.stem+'_zoom10.svg'),zoom,dim,title+' | central +/-10 mm')
    print(f'[PROFILE] {path.name}: {int(rows[:,8].sum()):,}/{len(rows):,} valid',flush=True)
    return {'file':str(path.name),'rows':len(rows),'valid':int(rows[:,8].sum())}


def cartesian_batches(values, batch):
    # X changes fastest, then Y, then Z. Only the current batch in RAM.
    nx,ny,nz=map(len,values); count=nx*ny*nz
    for start in range(0,count,batch):
        ind=np.arange(start,min(start+batch,count),dtype=np.int64)
        yield np.column_stack((values[0][ind%nx], values[1][(ind//nx)%ny], values[2][ind//(nx*ny)]))


def write_volume(sampler, path, values, batch, compressed=False):
    count=math.prod(map(len,values)); valid=0; done=0; last=0
    print(f'[TABLE] {path.name}: {count:,} points',flush=True)
    opener=gzip.open if compressed else open
    kwargs={'compresslevel':3} if compressed else {}
    with opener(path,'wt',encoding='utf-8',newline='',**kwargs) as f:
        f.write(HEADER+'\n')
        for xyz in cartesian_batches(values,batch):
            rows=sampler.sample(xyz);dump_rows(f,rows);valid+=int(rows[:,8].sum());done+=len(rows)
            if time.monotonic()-last>15 or done==count:
                print(f'  {done:,}/{count:,}',flush=True);last=time.monotonic()
    return {'file':path.name,'rows':count,'valid':valid}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('vtu',type=Path);p.add_argument('--output',type=Path)
    p.add_argument('--step',type=float,default=.1,help='Sampling step in mm (default 0.1)')
    p.add_argument('--geometry',type=Path,help='v4 geometry.json; auto-detected beside VTU or one level up')
    p.add_argument('--profiles-only',action='store_true',help='Skip default sections')
    p.add_argument('--full-grid',action='store_true',help='Export entire 3D domain, compressed by Z plane')
    p.add_argument('--box',type=float,nargs=6,metavar=('XMIN','XMAX','YMIN','YMAX','ZMIN','ZMAX'),help='Export 3D ROI, mm, compressed by Z plane')
    p.add_argument('--batch',type=int,default=200_000)
    p.add_argument('--allow-huge',action='store_true',help='Explicitly allow more than 100 million 3D samples')
    a=p.parse_args()
    if not math.isfinite(a.step) or not .001<=a.step<=.1 or a.batch<1: p.error('step must be in [0.001, 0.1] mm; batch > 0')
    if a.full_grid and a.box: p.error('Choose either --full-grid or --box')
    path=a.vtu.expanduser().resolve()
    if not path.is_file(): raise FileNotFoundError(path)
    output=(a.output or path.parent.parent/'field_report').expanduser().resolve()
    if output.exists(): raise FileExistsError(f'Choose a new report directory: {output}')
    gp=a.geometry
    if gp is None:gp=next((x for x in (path.parent/'geometry.json',path.parent.parent/'geometry.json') if x.is_file()),None)
    geom=json.loads(gp.read_text()) if gp else None
    if geom is None: print('[WARN] No geometry.json; PEC status unknown (-1); invalid points remain NaN.',flush=True)
    sampler=Sampler(path,geom); bounds=np.array(sampler.bounds).reshape(3,2)
    axes=[axis(lo,hi,a.step) for lo,hi in bounds]
    if not np.all((bounds[:,0]<=0)&(bounds[:,1]>=0)):raise ValueError('Expected v4 domain containing origin')
    roi=None
    if a.full_grid or a.box:
        bb=bounds if a.full_grid else np.array(a.box).reshape(3,2)
        if not np.all(np.isfinite(bb)) or np.any(bb[:,0]<bounds[:,0]-1e-8) or np.any(bb[:,1]>bounds[:,1]+1e-8) or np.any(bb[:,0]>=bb[:,1]):raise ValueError('Invalid ROI; must be strictly ordered inside domain')
        roi=[axis(lo,hi,a.step) for lo,hi in bb]; n=math.prod(map(len,roi))
        if n>100_000_000 and not a.allow_huge:raise ValueError(f'3D grid has {n:,} points; pass --allow-huge explicitly or use smaller --box')
        print(f'[INFO] 3D export: {n:,} points; free disk {shutil.disk_usage(output.parent).free/1e9:.1f} GB',flush=True)
    output.mkdir(parents=True,exist_ok=False); profiles=output/'profiles';profiles.mkdir();graphs=output/'graphs';graphs.mkdir()
    metadata={'vtu':str(path),'geometry':str(gp) if gp else None,'step_mm':a.step,'bounds_mm':sampler.bounds,'vtu_points':sampler.grid.GetNumberOfPoints(),'vtu_cells':sampler.grid.GetNumberOfCells(),'field_conversion':1000,'units':'coordinates mm; potential V; electric field V/m','sampling':'interpolation of nodal fields, not a new FEM solve; exact outer endpoints included','valid':'1=valid finite VTU interpolation; 0=not sampled; NaN for invalid fields','inside_PEC':'1=strict conductor interior, 0=not strict interior, -1=geometry unavailable','profiles':[],'sections':[],'grid':[]}
    readme='''WEIGHTING FIELD — readable export\n\nCSV uses comma delimiter, decimal point, UTF-8.\nx/y/z: mm; potential: V; Ex/Ey/Ez/|E|: V/m (VTU gradients per mm multiplied by 1000).\nvalid=1: interpolated nodal result; valid=0: missing/PEC/nonfinite; values NaN.\ninside_PEC=1: strictly inside a metal strip excluded from FEM; 0: elsewhere; -1: geometry unknown.\nAt material interfaces or conductor surfaces, exported nodal E may be averaged; use one-sided samples for local physics.\nCoordinates are anchored at zero with exact interval endpoints added. Last/first intervals may be shorter than step.\nprofiles/axis_X,Y,Z.csv: lines through origin; additional X and Y lines at several heights.\ngraphs/: SVG charts (potential, signed components, magnitude, logarithmic magnitude); open in any browser.\nsections/: XZ at Y=0, YZ at X=0, and central XY at Z=0.1 mm, X/Y within +/-10 mm.\ngrid/: optional compressed 3D CSV files, one per Z plane, X changes fastest, then Y.\nmetadata.json: source, units, row counts, status; COMPLETE only after all tables are written.\nSampling step is not FEM spatial accuracy. Field is the nodal Elmer field, not a separately differentiated interpolant.\n'''
    readme += '\nКраткая инструкция: summary.txt — численные значения по центральной оси Z; key_points_Z.csv — те же данные в таблице.\nprofiles — координатные профили; graphs — графики SVG; sections — сечения; grid — дополнительная 3D-выгрузка.\nCSV открывается в LibreOffice Calc (разделитель — запятая, десятичная точка).\nЭкспорт не проверяет сходимость FEM, использует уже рассчитанные поля.\n'
    (output/'README.txt').write_text(readme,encoding='utf-8')
    for dim in range(3):
        name='axis_'+AXES[dim];metadata['profiles'].append(sample_profile(sampler,axes[dim],dim,[0,0,0],profiles/(name+'.csv'),graphs/(name+'.svg'),a.batch))
    for z in (-10,-5,-1,.1,1,5,10):
        if not bounds[2,0]<=z<=bounds[2,1]:continue
        for dim in (0,1):
            name=f'{AXES[dim]}_at_Z_{z:g}mm';metadata['profiles'].append(sample_profile(sampler,axes[dim],dim,[0,0,z],profiles/(name+'.csv'),graphs/(name+'.svg'),a.batch))
    # Exact diagnostic points along central Z, independent of chosen sampling pitch.
    zs=sorted(set([float(bounds[2,0]),float(bounds[2,1])]+[z for z in (-10,-5,-2,-1,.02,.1,1,2,5,9,10) if bounds[2,0]<z<bounds[2,1]]))
    key=sampler.sample(np.column_stack((np.zeros(len(zs)),np.zeros(len(zs)),zs)))
    write_csv(output/'key_points_Z.csv',key)
    lines=['Весовое поле — ключевые точки X=Y=0','Координаты в мм, потенциал в В, поле в В/м.','Источник: '+str(path),'Шаг основных таблиц: '+str(a.step)+' мм','',f'{"Z, мм":>12} {"V, В":>16} {"Ex, В/м":>16} {"Ey, В/м":>16} {"Ez, В/м":>16} {"|E|, В/м":>16} {"valid":>6}']
    for r in key: lines.append(f'{r[2]:12.5f} '+ ' '.join(f'{v:16.8e}' for v in r[3:8])+f' {int(r[8]):6d}')
    lines+=['','Это интерполированные узловые значения Elmer, а не новый расчёт.','NaN — значение не определено в FEM; 0 в valid — точка не принята.','На границах раздела материалов поле может быть усреднено.','Экспорт сам по себе не проверяет сходимость FEM или корректность граничных условий.']
    (output/'summary.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    if not a.profiles_only:
        sec=output/'sections';sec.mkdir()
        for name,vals in [('XZ_y0',[axes[0],np.array([0.]),axes[2]]),('YZ_x0',[np.array([0.]),axes[1],axes[2]]),('XY_z0.1_central',[axis(max(-10,bounds[0,0]),min(10,bounds[0,1]),a.step),axis(max(-10,bounds[1,0]),min(10,bounds[1,1]),a.step),np.array([.1])])]:
            metadata['sections'].append(write_volume(sampler,sec/(name+'.csv'),vals,a.batch))
    if roi is not None:
        gd=output/'grid';gd.mkdir()
        for i,z in enumerate(roi[2]):
            item=write_volume(sampler,gd/f'z_{i:06d}.csv.gz',[roi[0],roi[1],np.array([z])],a.batch,True);item['z_mm']=float(z);metadata['grid'].append(item)
        with (gd/'index.csv').open('w',encoding='utf-8') as f:
            f.write('file,z_mm,rows,valid\n')
            for item in metadata['grid']:f.write(f"{item['file']},{item['z_mm']:.9f},{item['rows']},{item['valid']}\n")
    metadata['status']='COMPLETE';(output/'metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print(f'[SUCCESS] Field report: {output}',flush=True)

if __name__=='__main__':
    try:main()
    except (OSError,ValueError,RuntimeError,KeyError) as exc:
        print(f'[ERROR] {exc}',file=sys.stderr,flush=True);sys.exit(1)
