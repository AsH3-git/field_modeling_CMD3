import sys, tempfile, json, gzip, csv, math
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from vtkmodules.vtkCommonDataModel import vtkImageData
from vtkmodules.vtkFiltersGeneral import vtkDataSetTriangleFilter
from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridWriter
from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy
from strip_geometry import geometry,validate
from sampling_base import Sampler, axis
from export_field_v7 import write_table, sample_plane, table_axes
from plot_field_maps import render
from strip_elmer_cg_repair import make_sif, check_residual
import strip_elmer
for n in (5,7,73):
 g=geometry(n,1); validate(g); assert len([s for s in g['solids'] if s['role']=='signal'])==4
g=geometry()
assert g['top_strip_count']==73 and g['bottom_strip_count']==2
assert np.allclose(g['outer'],[-198.55,-1.35,-11.3125,397.1,2.7,21.83])
top={s['strip_index']:s for s in g['solids'] if s['name'].startswith('top_')}
assert top[0]['role']=='ground' and top[0]['potential_V']==0 and top[0]['box'][0]==-.5995
assert [j for j,s in top.items() if s['role']=='signal']==[-2,-1,1,2]
assert np.allclose([top[j]['nominal_center_mm'] for j in [-2,-1,1,2]],[-5.4,-2.7,2.7,5.4])
assert all(s['potential_V']==0 for s in g['solids'] if s['name'].startswith('bottom_'))
axes=table_axes(g,np.array([[-10,10],[-5,5],[-11.3125,10.5175]]),.1)
assert tuple(map(len,axes))==(201,101,226)
assert math.prod(map(len,axes))==4588026
assert all(np.max(np.diff(a))<=.1+1e-10 for a in axes)
from copy import deepcopy
bad=deepcopy(g); central=next(s for s in bad['solids'] if s['name']==top[0]['name']); central['role']='signal';central['potential_V']=1
try: validate(bad);raise AssertionError('central 1 V accepted')
except ValueError: pass
try: geometry(72,1); raise AssertionError('even periods accepted')
except ValueError: pass
with tempfile.TemporaryDirectory() as d:
 d=Path(d)
 image=vtkImageData();image.SetOrigin(-1,-1,-1);image.SetSpacing(1,1,1);image.SetDimensions(3,3,3)
 tri=vtkDataSetTriangleFilter();tri.SetInputData(image);tri.Update();grid=tri.GetOutput(); xyz=vtk_to_numpy(grid.GetPoints().GetData()).astype(float)
 p=.5+.1*xyz[:,0]+.2*xyz[:,1]-.05*xyz[:,2]; e=np.tile([-.1,-.2,.05],(len(xyz),1))
 for name,val in [('potential',p),('electric field',e)]:
  a=numpy_to_vtk(val,deep=True);a.SetName(name);grid.GetPointData().AddArray(a)
 w=vtkXMLUnstructuredGridWriter();w.SetFileName(str(d/'test.vtu'));w.SetInputData(grid);assert w.Write()==1
 geom={'schema':7,'outer':[-1,-1,-1,2,2,2],'solids':[{'role':'signal','box':[-.2,-.2,-.01,.4,.4,.02]}]}
 s=Sampler(d/'test.vtu',geom)
 pts=np.array([[.3,.4,.5],[-.8,.2,-.2],[0,0,0],[2,0,0],[.6,.7,.8]])
 rows=s.sample(pts); good=[0,1,4]
 assert np.allclose(rows[good,3],.5+.1*pts[good,0]+.2*pts[good,1]-.05*pts[good,2]);assert np.allclose(rows[good,4:7],[-100,-200,50]);assert np.allclose(rows[good,7],math.sqrt(52500));assert rows[2,9]==1 and rows[2,8]==0 and np.isnan(rows[2,3]);assert rows[3,8]==0
 axes=[axis(-1,1,.1)]*3
 for mode,expected in [('grid',9261),('nodes',27)]:
  path=d/(mode+'.csv.gz');res=write_table(s,path,axes,mode,1250);assert res['rows']==expected
  with gzip.open(path,'rt') as f: tab=list(csv.reader(f));assert len(tab)==expected+1;assert tab[0][4]=='Ex_V_per_m'
 u,v,arr,mask=sample_plane(s,np.array([[-1,1]]*3),0,2,.5,.1,None,100)
 assert arr.shape==(21,21,5) and mask.all();assert np.allclose(arr[:,:,1:4],[-100,-200,50]);assert np.allclose(arr[:,:,0],.5+.1*u[None,:]+.2*.5-.05*v[:,None])
 np.savez_compressed(d/'test_map.npz',u=u,v=v,data=arr,valid=mask,axes=[0,2,1],fixed=.5,step=.1)
 render(d/'test_map.npz',d,True);assert (d/'test_map.png').stat().st_size>1000;assert (d/'test_map_surface.png').stat().st_size>1000
 strip_elmer.ROOT=d;strip_elmer.SIF=d/'case.sif';strip_elmer.write_sif();orig=strip_elmer.SIF.read_text();sif=make_sif(orig,'new','diagonal',1e-10,5000);assert 'BiCGStab' not in sif; assert 'Linear System Preconditioning = Diagonal' in sif; assert sif.count('Electric Infinity BC = Logical True')==2
 try:check_residual('StatElecSolver: Assembly (s) : 1\n 22 0.5947E-01\nComputeChange:',1e-10);raise AssertionError('bad residual accepted')
 except RuntimeError:pass
 assert check_residual('StatElecSolver: Assembly (s) : 1\n 980 9.929E-11\nComputeChange:',1e-10)==(980,9.929e-11)
print('ALL LOCAL TESTS PASSED')
