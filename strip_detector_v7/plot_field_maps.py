#!/usr/bin/env python3
"""Render sampled plane maps with system Python + matplotlib (no VTK needed)."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, TwoSlopeNorm

LABELS=['Potential (V)','Ex (V/m)','Ey (V/m)','Ez (V/m)','|E| (V/m)','|E| (V/m), log']

def render(path,out,surface=False):
    with np.load(path) as f:
        u,v,data,valid,axes,fixed,step=[f[k] for k in ('u','v','data','valid','axes','fixed','step')]
    axes=list(map(int,axes)); a,b,c=['XYZ'[i] for i in axes]
    title=f'{a}{b} plane; {c} = {float(fixed):g} mm; step {float(step):g} mm | '+' | '.join(path.stem.split('_')[-2:])
    fig,axs=plt.subplots(2,3,figsize=(16,9),layout='constrained');fig.suptitle(title,fontsize=15)
    for k,ax in enumerate(axs.flat):
        z=np.ma.masked_where(~valid|~np.isfinite(data[:,:,min(k,4)]),data[:,:,min(k,4)])
        kw={};cmap='viridis'
        if k==0:kw=dict(vmin=0,vmax=1)
        elif 1<=k<=3:
            q=max(float(np.max(np.abs(z.compressed()))) if z.count() else 0.,1e-15);kw=dict(norm=TwoSlopeNorm(vmin=-q,vcenter=0,vmax=q));cmap='RdBu_r'
        elif k==4:kw=dict(vmin=0,vmax=max(float(z.max()) if z.count() else 0.,1e-15));cmap='magma'
        else:
            z=np.ma.masked_less_equal(z,0);cmap='magma'; lo=float(z.min()) if z.count() else 1e-15;hi=float(z.max()) if z.count() else 1.;kw=dict(norm=LogNorm(vmin=lo,vmax=max(hi,lo*1.0001)))
        # pcolormesh uses actual coordinate centers, including irregular endpoints.
        cm=plt.get_cmap(cmap).copy();cm.set_bad('#bcbcbc');ax.set_facecolor('#bcbcbc')
        im=ax.pcolormesh(u,v,z,shading='nearest',cmap=cm,**kw);fig.colorbar(im,ax=ax,shrink=.87,label=LABELS[k]);ax.set(title=LABELS[k],xlabel=f'{a} (mm)',ylabel=f'{b} (mm)');ax.set_xlim(u[0],u[-1]);ax.set_ylim(v[0],v[-1]);ax.set_aspect('equal',adjustable='box')
    fig.savefig(out/(path.stem+'.png'),dpi=160);plt.close(fig)
    if surface:
        # Downsample for display only, retaining full-resolution NPZ and CSV.
        ii=np.unique(np.r_[np.arange(0,len(u),max(1,len(u)//100)),len(u)-1]);jj=np.unique(np.r_[np.arange(0,len(v),max(1,len(v)//100)),len(v)-1]);U,V=np.meshgrid(u[ii],v[jj])
        fig=plt.figure(figsize=(13,6),layout='constrained');fig.suptitle(title+' | display decimated')
        for l,k in enumerate((0,4),1):
            ax=fig.add_subplot(1,2,l,projection='3d');z=data[:,:,k][np.ix_(jj,ii)].copy();z[~valid[np.ix_(jj,ii)]]=np.nan
            sf=ax.plot_surface(U,V,z,cmap='viridis' if k==0 else 'magma',linewidth=0);ax.set(xlabel=f'{a} (mm)',ylabel=f'{b} (mm)',zlabel=LABELS[k]);fig.colorbar(sf,ax=ax,shrink=.55)
        fig.savefig(out/(path.stem+'_surface.png'),dpi=150);plt.close(fig)
    print('[PLOT]',path.stem,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('report',type=Path);p.add_argument('--surface',action='store_true');a=p.parse_args();out=a.report/'graphs';out.mkdir(exist_ok=True);files=sorted((a.report/'map_data').glob('*.npz'))
    if not files:raise RuntimeError('No plane samples found')
    for f in files:render(f,out,a.surface)

if __name__=='__main__':main()
