"""One-cell translational continuation; no new FEM solution is computed."""
import numpy as np


def fold_y(y, pitch=2.7):
    y=np.asarray(y,dtype=float)
    # Preserve the solved interval (including its right boundary).
    h=pitch/2
    return np.where((y>=-h)&(y<=h),y,(y+h)%pitch-h)


class PeriodicSampler:
    def __init__(self, base, geometry, extent=None):
        self.base=base; self.geometry=geometry
        self.pitch=float(geometry['pitch']); self.extent=extent or geometry['reconstruction_y_mm']
        if geometry['periods_y']!=1: raise ValueError('Expected single Y cell')
        self.bounds=(base.bounds[0],base.bounds[1],*self.extent,base.bounds[4],base.bounds[5])
        self.grid=base.grid; self.names=base.names

    def interior(self,xyz):
        """PEC interior in the repeated geometry, including artificial Y cuts."""
        x,y,z=np.asarray(xyz).T; y=fold_y(y,self.pitch)
        inside=np.zeros(len(x),bool); tol=1e-8
        for spec in self.geometry['solids']:
            if spec['role'] not in ('signal','ground'):continue
            a,b,c,dx,dy,dz=spec['box']
            inz=(z>c+tol)&(z<c+dz-tol)
            if not inz.any():continue
            if spec['name'].startswith('top_'):
                inside |= inz & (x>a+tol)&(x<a+dx-tol)
            else:
                # The two half-strips join at each cell boundary.
                inside |= inz & (x>a+tol)&(x<a+dx-tol)&(np.abs(y)>self.geometry['gap']/2+tol)
        return inside

    def sample(self,xyz):
        p=np.asarray(xyz,dtype=float); q=p.copy(); q[:,1]=fold_y(p[:,1],self.pitch)
        rows=self.base.sample(q); rows[:,:3]=p
        inside=self.interior(p)
        outside=(p[:,1]<self.extent[0]-1e-9)|(p[:,1]>self.extent[1]+1e-9)
        rows[inside|outside,3:8]=np.nan; rows[inside|outside,8]=0
        rows[:,9]=inside.astype(int)
        return rows
