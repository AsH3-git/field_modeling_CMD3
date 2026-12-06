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
            if geometry.get('schema') not in (4,5,6,7):
                raise ValueError('Expected v4, v5 or v7 geometry.json')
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
        zlo,zhi=xyz[:,2].min(),xyz[:,2].max()
        for lo,hi in self.pec:
            if zlo >= hi[2]-1e-8 or zhi <= lo[2]+1e-8: continue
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


def cartesian_batches(values, batch):
    # X changes fastest, then Y, then Z. Only the current batch in RAM.
    nx,ny,nz=map(len,values); count=nx*ny*nz
    for start in range(0,count,batch):
        ind=np.arange(start,min(start+batch,count),dtype=np.int64)
        yield np.column_stack((values[0][ind%nx], values[1][(ind//nx)%ny], values[2][ind//(nx*ny)]))


