#!/usr/bin/env python3
"""Check a computed VTU without re-running Elmer. Run with pvpython.
Usage: pvpython check_weighting_field.py /path/to/case_t0001.vtu
"""
import csv
import math
import sys
from pathlib import Path
from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridReader
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkPolyData
from vtkmodules.vtkFiltersCore import vtkProbeFilter


def main():
    if len(sys.argv) != 2:
        raise SystemExit('Usage: pvpython check_weighting_field.py case_t0001.vtu')
    path = Path(sys.argv[1]).expanduser().resolve()
    if not path.is_file():
        raise SystemExit(f'No file: {path}')
    r = vtkXMLUnstructuredGridReader()
    r.SetFileName(str(path))
    r.UpdateInformation()
    # Read only arrays needed for this check (geometry is always required).
    for sel in (r.GetPointDataArraySelection(), r.GetCellDataArraySelection()):
        for i in range(sel.GetNumberOfArrays()):
            name = sel.GetArrayName(i)
            if name.strip().lower() not in ('potential', 'electric field'):
                sel.DisableArray(name)
            else:
                sel.EnableArray(name)
    r.Update()
    grid = r.GetOutput()
    b = grid.GetBounds()
    if not grid.GetNumberOfCells():
        raise RuntimeError('Empty VTU')
    print(f'Points={grid.GetNumberOfPoints():,}; cells={grid.GetNumberOfCells():,}; bounds={b}', flush=True)
    for attr, label in ((grid.GetPointData(), 'POINT'), (grid.GetCellData(), 'CELL')):
        for i in range(attr.GetNumberOfArrays()):
            a = attr.GetArray(i)
            if a is not None:
                print(label, a.GetName(), a.GetNumberOfComponents(), [a.GetRange(j) for j in range(a.GetNumberOfComponents())], flush=True)
    # z=0 is inside the central PEC, which has no tetrahedra in v4.
    # Sample each LXe region separately and stay slightly inside the outer planes.
    samples = []
    for region, lo, hi in [('upper_LXe', .02, 10.5174), ('lower_LXe', -11.3124, -.84)]:
        for i in range(401):
            samples.append((region, lo + (hi-lo)*i/400))
    pts = vtkPoints()
    pts.SetDataTypeToDouble()
    for _, z in samples:
        pts.InsertNextPoint(0., 0., z)
    poly = vtkPolyData()
    poly.SetPoints(pts)
    probe = vtkProbeFilter()
    probe.SetInputData(poly)
    probe.SetSourceData(grid)
    probe.Update()
    pd = probe.GetOutput().GetPointData()
    arrays = {pd.GetArrayName(i).strip().lower(): pd.GetArray(i) for i in range(pd.GetNumberOfArrays())}
    e = arrays.get('electric field')
    p = arrays.get('potential')
    mask = pd.GetArray('vtkValidPointMask')
    if e is None or e.GetNumberOfComponents() != 3:
        raise RuntimeError(f'No 3-component electric field in probe output: {list(arrays)}')
    rows = []
    for i, (region, z) in enumerate(samples):
        valid = bool(mask and mask.GetTuple1(i))
        vec = e.GetTuple3(i) if valid else (math.nan,)*3
        pot = p.GetTuple1(i) if valid and p is not None else math.nan
        rows.append([region, z, int(valid), pot, *vec, math.hypot(*vec), math.nan])
    for i in range(1,len(rows)-1):
        a,c,d = rows[i-1:i+2]
        if a[0]==c[0]==d[0] and a[2] and c[2] and d[2] and math.isfinite(a[3]) and math.isfinite(d[3]):
            c[-1] = -(d[3]-a[3])/(d[1]-a[1])
    output = Path.cwd()/'weighting_field_z.csv'
    with output.open('w', newline='') as f:
        w=csv.writer(f)
        w.writerow(['region','z_mm','valid','potential','Ex','Ey','Ez','E_magnitude','minus_dPotential_dz_per_mm'])
        w.writerows(rows)
    print('\nregion       z(mm)       potential          Ez              |E|            -dV/dz')
    for z in (-11.3124,-10,-5,-1, .02,.1,1,2,5,9,10,10.5174):
        a=min(rows,key=lambda row:abs(row[1]-z))
        print(f'{a[0]:12} {a[1]:9.5f}  {a[3]: .6e}  {a[6]: .6e}  {a[7]: .6e}  {a[8]: .6e}  valid={a[2]}')
    print(f'Valid samples: {sum(a[2] for a in rows)}/{len(rows)}')
    print(f'CSV: {output}')
    print('Units: gradient per mesh coordinate (mm in unscaled v4). Invalid samples are NaN.')

if __name__ == '__main__':
    main()
