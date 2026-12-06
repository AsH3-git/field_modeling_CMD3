#!/usr/bin/env python3
"""v7 finite crossed strip array, all coordinates in mm."""
import argparse
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get('STRIP_ROOT', str(Path.home()/'fem_detector_v7_40M')))
PITCH, WIDTH, T, FR4 = 2.700, 1.199, .015, .800
ZMIN, ZMAX = -11.3125, 10.5175


def geometry(periods_x=73, periods_y=1, x_margin=100., y_margin=0.):
    if periods_x < 5 or periods_x % 2 == 0 or periods_y != 1 or y_margin != 0:
        raise ValueError('Use odd X count >= 5 and exactly one Y period with zero Y margin')
    if not (math.isfinite(x_margin) and math.isfinite(y_margin) and x_margin>0 and y_margin==0):
        raise ValueError('Positive X margin and zero Y margin required')
    hx, hy = round(periods_x*PITCH/2,12), round(periods_y*PITCH/2,12)
    X, Y = hx+x_margin, hy+y_margin
    top0, top1 = -T/2, T/2
    fr0 = top0-FR4; bot0=fr0-T
    outer=[-X,-Y,ZMIN,2*X,2*Y,ZMAX-ZMIN]
    def slab(name,role,a,b):
        return dict(name=name,role=role,box=[-X,-Y,a,2*X,2*Y,b-a])
    solids=[slab('stef','fr4',fr0,top0),slab('lxe_top','lxe',top1,ZMAX),slab('lxe_bottom','lxe',ZMIN,bot0)]
    # X: odd number of full strips; n=0 is a grounded strip, not a gap.
    for j in range(-(periods_x//2),periods_x//2+1):
        c=j*PITCH; active=abs(j) in (1,2)
        solids.append(dict(name=f'top_strip_{j+periods_x//2:03d}',role='signal' if active else 'ground',
            box=[c-WIDTH/2,-hy,top0,WIDTH,2*hy,T],nominal_center_mm=c,half_strip=False,
            potential_V=1. if active else 0.,strip_index=j))
    # Y: gap-centred cells, with half strips at the two array ends.
    for j in range(-(periods_y//2)-1,periods_y//2+1):
        c=(j+.5)*PITCH; a,b=max(-hy,c-WIDTH/2),min(hy,c+WIDTH/2)
        solids.append(dict(name=f'bottom_strip_{j+periods_y//2+1:03d}',role='ground',
            box=[-X,a,bot0,2*X,b-a,T],nominal_center_mm=c,half_strip=abs(b-a-WIDTH)>1e-8,
            potential_V=0.,strip_index=j))
    data=dict(schema=7,layer=1,outer=outer,solids=solids,pitch=PITCH,strip_width=WIDTH,strip_thickness=T,gap=PITCH-WIDTH,periods_x=periods_x,periods_y=periods_y,top_strip_count=periods_x,bottom_strip_count=periods_y+1,strip_length_y=2*hy,cluster_x=2*hx,signal_x_half=2*PITCH+WIDTH/2,z_top=[top0,top1],z_fr4=[fr0,top0],z_bottom=[bot0,fr0],gap_material='vacuum',x_margin_mm=x_margin,y_margin_mm=y_margin,origin_x='grounded_top_strip',origin_y='bottom_gap', y_boundary='mirror_neumann', reconstruction_y_mm=[-100.,100.])
    validate(data)
    return data


def validate(d):
    def check(ok,msg):
        if not ok: raise ValueError(msg)
    check(d['schema']==7,'Wrong geometry schema')
    check(d['origin_x']=='grounded_top_strip' and d['origin_y']=='bottom_gap','Wrong origin labels')
    for direction,ax,n in [('top',0,d['periods_x']),('bottom',1,d['periods_y'])]:
        ss=sorted((s for s in d['solids'] if s['name'].startswith(direction+'_strip_')),key=lambda s:s['box'][ax])
        check(len(ss)==n+(direction=='bottom'),'Wrong strip count')
        check(d[direction+'_strip_count']==len(ss),'Wrong count metadata')
        for i,s in enumerate(ss):
            half=direction=='bottom' and i in (0,n)
            w=s['box'][ax+3]
            check(math.isclose(w,WIDTH/2 if half else WIDTH,abs_tol=1e-9),'Incorrect full/half strip widths')
            check(s['half_strip']==half,'Incorrect half strip flag')
            c=(i-n//2)*PITCH if direction=='top' else (i-n//2-.5)*PITCH
            check(math.isclose(s['nominal_center_mm'],c,abs_tol=1e-9),'Wrong nominal center')
            a,b=c-WIDTH/2,c+WIDTH/2
            if direction=='bottom':a,b=max(-n*PITCH/2,a),min(n*PITCH/2,b)
            check(math.isclose(s['box'][ax],a,abs_tol=1e-9) and math.isclose(s['box'][ax]+w,b,abs_tol=1e-9),'Wrong strip interval')
            active=direction=='top' and abs(i-n//2) in (1,2)
            check(s['role']==('signal' if active else 'ground') and s['potential_V']==float(active),'Wrong individual electrode potential')
        for a,b in zip(ss,ss[1:]):
            check(math.isclose(b['box'][ax]-a['box'][ax]-a['box'][ax+3],PITCH-WIDTH,abs_tol=1e-9),'Incorrect gap')
        if direction=='top':
            zero=ss[n//2]
            check(zero['role']=='ground' and math.isclose(zero['box'][0],-WIDTH/2,abs_tol=1e-9),'Central top strip not grounded or centred')
        else:
            check(not any(s['box'][ax]<0<s['box'][ax]+s['box'][ax+3] for s in ss),'Y origin is inside strip')
            check(math.isclose(ss[n//2]['box'][ax]+ss[n//2]['box'][ax+3],-(PITCH-WIDTH)/2,abs_tol=1e-9),'Central Y gap displaced')
    signal=[s for s in d['solids'] if s['role']=='signal']
    check(len(signal)==4 and all(s['name'].startswith('top_') for s in signal),'Wrong active electrodes')
    check(all(math.isclose(a,b,abs_tol=1e-9) for a,b in zip(sorted(s['nominal_center_mm'] for s in signal),[-5.4,-2.7,2.7,5.4])),'Wrong signal centers')
    check(math.isclose(d['signal_x_half'],2*PITCH+WIDTH/2,abs_tol=1e-9),'Wrong refinement bounds')
    lo=d['outer'][:3]; hi=[a+b for a,b in zip(lo,d['outer'][3:])]
    check(d['periods_y']==1 and math.isclose(lo[1],-PITCH/2,abs_tol=1e-10) and math.isclose(hi[1],PITCH/2,abs_tol=1e-10),'Y is not a single cell')
    check(all(math.isclose(s['box'][1],lo[1],abs_tol=1e-10) and math.isclose(s['box'][1]+s['box'][4],hi[1],abs_tol=1e-10) for s in d['solids'] if s['name'].startswith('top_')),'Every top strip must cross the symmetry cuts')
    check(all(s['potential_V']==(1. if s['role']=='signal' else 0.) for s in d['solids'] if s['role'] in ('signal','ground')),'Wrong potential metadata')


def main(json_only=False):
    data=geometry(int(os.environ.get('STRIP_PERIODS_X','73')),int(os.environ.get('STRIP_PERIODS_Y','1')),float(os.environ.get('STRIP_X_MARGIN','100')),float(os.environ.get('STRIP_Y_MARGIN','0')))
    ROOT.mkdir(parents=True,exist_ok=True)
    if not json_only:
        import FreeCAD as App
        import Part
        doc=App.newDocument('StripDetector_V7')
        for s in data['solids']:
            b=s['box']; obj=doc.addObject('Part::Feature',s['name']); obj.Shape=Part.makeBox(*b[3:],App.Vector(*b[:3]))
            if not obj.Shape.isValid(): raise RuntimeError(s['name'])
        doc.recompute(); doc.saveAs(str(ROOT/'geometry_hybrid.FCStd'))
    (ROOT/'geometry.json').write_text(json.dumps(data,indent=2),encoding='utf-8')
    print(f'[PASS] Geometry: {data["periods_x"]} x {data["periods_y"]} periods; {data["top_strip_count"]} top, {data["bottom_strip_count"]} bottom pieces; 4 active strips',flush=True)
    print(f'[INFO] Bounds: {data["outer"]}',flush=True)

if __name__=='__main__' or 'FreeCAD' in sys.modules:
    main('--json-only' in sys.argv)
