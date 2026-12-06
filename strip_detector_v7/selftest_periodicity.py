"""Synthetic pass/fail and roundtrip tests; no actual detector solve."""
import tempfile, math
from pathlib import Path
import numpy as np
from vtkmodules.vtkIOXML import vtkXMLRectilinearGridReader
from vtkmodules.util.numpy_support import vtk_to_numpy
from periodic_sampling import PeriodicSampler,fold_y
from check_periodicity import evaluate,reconstruct
from strip_geometry import geometry

class Analytical:
    bounds=(-2.,2.,-1.35,1.35,-2.,2.)
    grid=None; names={}
    def __init__(self, bad=False):self.bad=bad
    def sample(self,p):
        x,y,z=p.T; k=2*np.pi/2.7
        V=.5+.01*x+.02*z+.005*np.cos(k*y)
        E=np.column_stack((-10*np.ones(len(p)),5*k*np.sin(k*y),-20*np.ones(len(p))))
        if self.bad:V+=.03*y;E[:,1]-=30
        return np.column_stack((p,V,E,np.linalg.norm(E,axis=1),np.ones(len(p)),np.zeros(len(p))))

g=geometry();a=Analytical();s=PeriodicSampler(a,g,[-5,5]);b=Analytical(True);t=PeriodicSampler(b,g,[-5,5])
for base,wrap,expected in [(a,s,'PASS'),(b,t,'FAIL')]:
    result,rows=evaluate(base,wrap,.1,.1,.05,1e-4,.02)
    assert result['status']==expected,(result['status'],result)
    print('[PASS] diagnostic returns',expected,'on intended synthetic input')
pts=np.array([[.9,.2,.3],[.9,2.9,.3],[.9,-2.5,.3]])
r=s.sample(pts);assert np.allclose(r[:,3:8],r[0,3:8]);assert np.allclose(r[:,:3],pts)
# Cut surfaces through metal are interiors of the periodic conductor, not FEM points.
q=np.array([[0,1.35,0],[0,-1.35,0],[0,4.05,0],[0,0,-.815],[0,1.35,-.815],[0,-4.05,-.815],[1,1.35,0]])
r=s.sample(q);assert np.array_equal(r[:,9],[1,1,1,0,1,1,0]);assert np.isnan(r[r[:,9]==1,3]).all()
with tempfile.TemporaryDirectory() as d:
    path=Path(d)/'test.vtr';info=reconstruct(s,g,path,.5,200)
    rd=vtkXMLRectilinearGridReader();rd.SetFileName(str(path));rd.Update();v=rd.GetOutput();assert v.GetNumberOfPoints()==info['points']
    assert v.GetPointData().GetArray('electric_field_V_per_m').GetNumberOfComponents()==3
    assert set(np.unique(vtk_to_numpy(v.GetPointData().GetArray('native_cell'))))=={0,1}
    p=np.asarray([v.GetPoint(i) for i in range(v.GetNumberOfPoints())]);expected=s.sample(p);actual=vtk_to_numpy(v.GetPointData().GetArray('potential_V'));assert np.allclose(actual,expected[:,3],equal_nan=True)
print('ALL PERIODICITY SYNTHETIC TESTS PASSED')
