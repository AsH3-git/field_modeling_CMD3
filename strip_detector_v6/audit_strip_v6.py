#!/usr/bin/env python3
"""Read-only audit of existing v6 Elmer mesh, SIF and logs. Requires NumPy.
Usage: python3 audit_strip_v6.py ~/fem_detector_v6
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path
import numpy as np

TOL = 1e-6  # mm: small compared with the 0.015 mm electrode thickness
CHUNK = 250_000


def blocks(path, columns, total):
    with path.open() as stream:
        left = total
        while left:
            count = min(CHUNK, left)
            arr = np.loadtxt(stream, dtype=np.int64, ndmin=2, max_rows=count)
            if arr.shape != (count, columns):
                raise ValueError(f'{path}: expected {count} rows of {columns} columns; got {arr.shape}')
            yield arr
            left -= count
        if any(line.strip() for line in stream):
            raise ValueError(f'{path}: extra rows after mesh.header count')


def on_plane(p, axis, val):
    return np.all(np.abs(p[:, :, axis] - val) <= TOL, axis=1)


def on_box(p, box):
    lo = np.asarray(box[:3]); hi = lo + box[3:]
    inside = np.all((p >= lo-TOL) & (p <= hi+TOL), axis=(1, 2))
    face = np.zeros(len(p), dtype=bool)
    for ax in range(3):
        face |= on_plane(p, ax, lo[ax]) | on_plane(p, ax, hi[ax])
    return inside & face


def inside_z(p, lo, hi):
    return np.all((p[:, :, 2] >= lo-TOL) & (p[:, :, 2] <= hi+TOL), axis=1)


def audit(root):
    mesh = root/'elmer_mesh'
    data = json.loads((root/'geometry.json').read_text())
    if data.get('schema') != 6:
        raise ValueError('This audit expects v6 geometry.json')
    from strip_geometry import validate
    validate(data)
    manifest = json.loads((root/'mesh_manifest.json').read_text())
    if data != manifest['geometry']:
        raise ValueError('geometry.json and mesh_manifest.json differ')
    with (mesh/'mesh.header').open() as f:
        n, ne, nb = map(int, f.readline().split()[:3])
    print(f'Nodes={n:,} tetrahedra={ne:,} boundary triangles={nb:,}', flush=True)
    if n != manifest['nodes'] or ne != manifest['tets']:
        raise ValueError('mesh.header disagrees with mesh_manifest.json')
    a = np.loadtxt(mesh/'mesh.nodes', usecols=(0,2,3,4), ndmin=2)
    if a.shape != (n,4): raise ValueError('Unexpected mesh.nodes size')
    ids = a[:,0].astype(np.int64)
    if ids.min()!=1 or ids.max()!=n or len(np.unique(ids))!=n:
        raise ValueError('Audit expects contiguous Elmer node IDs 1..n')
    xyz = np.empty((n+1,3), dtype=np.float64)
    xyz[0] = np.nan; xyz[ids] = a[:,1:]
    del a, ids
    lo = np.asarray(data['outer'][:3]); hi = lo + data['outer'][3:]
    print('Actual bounds:', xyz[1:].min(0), xyz[1:].max(0), flush=True)
    if not (np.allclose(xyz[1:].min(0),lo,rtol=0,atol=TOL) and np.allclose(xyz[1:].max(0),hi,rtol=0,atol=TOL)):
        raise ValueError('Mesh bounds differ from geometry.json')
    top0, top1 = data['z_top']; fr0, _ = data['z_fr4']; bot0, bot1 = data['z_bottom']
    # Full audit of all volume tetrahedra; keep only one-byte body IDs per element.
    body = np.zeros(ne+1,dtype=np.uint8)
    connectivity = np.zeros((ne+1,4),dtype=np.int32 if n < 2**31 else np.int64)
    bad_bodies = Counter(); body_count = Counter(); example = {}
    done=0
    for a in blocks(mesh/'mesh.elements', 7, ne):
        eid, bid, etype = a[:,:3].T; nodes=a[:,3:]
        if np.any(etype!=504) or np.any((eid<1)|(eid>ne)) or np.any((nodes<1)|(nodes>n)) or np.any((bid<1)|(bid>3)):
            raise ValueError('Unexpected tetrahedron ID/type/body/node index')
        body[eid]=bid
        connectivity[eid]=nodes
        for i in (1,2,3):
            m=bid==i; body_count[i]+=int(m.sum())
            if not m.any(): continue
            p=xyz[nodes[m]]
            if i==1: ok=inside_z(p,lo[2],bot0)|inside_z(p,top1,hi[2])
            elif i==2: ok=inside_z(p,fr0,top0)
            else: ok=inside_z(p,bot0,bot1)|inside_z(p,top0,top1)
            bad_bodies[i]+=int((~ok).sum())
            if not ok.all(): example.setdefault(f'body {i}',a[m][~ok][0].tolist())
        done+=len(a)
        if done==ne or done//5_000_000 != (done-len(a))//5_000_000:
            print(f'Checked tetrahedra: {done:,}/{ne:,}',flush=True)
    if np.any(body[1:]==0): raise ValueError('Missing element IDs')
    print('Body counts:', dict(body_count)); print('Misplaced tetrahedra:',dict(bad_bodies),flush=True)
    boxes = {1:[s['box'] for s in data['solids'] if s['role']=='signal'],2:[s['box'] for s in data['solids'] if s['role']=='ground']}
    planes={3:(2,hi[2]),4:(2,lo[2]),5:(0,lo[0]),6:(0,hi[0]),7:(1,lo[1]),8:(1,hi[1])}
    signal_nodes=np.zeros(n+1,dtype=bool); ground_nodes=np.zeros(n+1,dtype=bool)
    signal_areas=np.zeros(len(boxes[1]))
    central=next(s['box'] for s in data['solids'] if s['name'].startswith('top_') and s['strip_index']==0)
    central_area=0.0
    counts=Counter(); bad=Counter(); pairs={i:Counter() for i in range(1,10)}
    mins={i:np.full(3,np.inf) for i in range(1,10)}; maxs={i:np.full(3,-np.inf) for i in range(1,10)}
    for a in blocks(mesh/'mesh.boundary',8,nb):
        bid=a[:,1]; parents=a[:,2:4]; nodes=a[:,5:]
        if np.any(a[:,4]!=303) or np.any((bid<1)|(bid>9)) or np.any((nodes<1)|(nodes>n)) or np.any((parents<0)|(parents>ne)):
            raise ValueError('Unexpected boundary triangle ID/type/parent/node index')
        for i in range(1,10):
            m=bid==i; counts[i]+=int(m.sum())
            if not m.any(): continue
            p=xyz[nodes[m]]; pb=np.sort(body[parents[m]],axis=1)
            if i==1: signal_nodes[nodes[m]]=True
            if i in (2,7,8): ground_nodes[nodes[m]]=True
            # Each face must be a true common face of its listed parent(s).
            valid_parent=np.ones(len(p),dtype=bool)
            for k in (0,1):
                parent=parents[m,k]
                cn=connectivity[parent]
                contained=np.all(np.any(nodes[m,:,None]==cn[:,None,:],axis=2),axis=1)
                valid_parent &= (parent==0)|contained
            mins[i]=np.minimum(mins[i],p.min((0,1))); maxs[i]=np.maximum(maxs[i],p.max((0,1)))
            u,c=np.unique(pb,axis=0,return_counts=True)
            for k,v in zip(u,c): pairs[i][tuple(map(int,k))]+=int(v)
            if i in boxes:
                ok=np.zeros(len(p),dtype=bool)
                for box_idx,box in enumerate(boxes[i]):
                    lo_b=np.asarray(box[:3]); hi_b=lo_b+box[3:]
                    candidate=np.flatnonzero((p[:,0]>=lo_b-TOL).all(1)&(p[:,0]<=hi_b+TOL).all(1))
                    if len(candidate):
                        matched=candidate[on_box(p[candidate],box)]
                        ok[matched]=True
                        if i==1 or box==central:
                            q=p[matched]
                            area=np.linalg.norm(np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]),axis=1).sum()/2
                            if i==1:signal_areas[box_idx]+=area
                            else:central_area+=area
                ok &= (pb[:,0]==0)&(pb[:,1]>0)
            elif i in planes:
                ok=on_plane(p,*planes[i]) & (pb[:,0]==0)&(pb[:,1]>0)
                if i in (3,4): ok &= pb[:,1]==1
            else:
                ok=((pb[:,0]==1)|(pb[:,0]==2)) & (pb[:,1]==3)
                ok &= np.logical_or.reduce([on_plane(p,2,z) for z in (top0,top1,bot0,bot1)])
            ok &= valid_parent
            bad[i]+=int((~ok).sum())
            if not ok.all(): example.setdefault(f'BC {i}',a[m][~ok][0].tolist())
    print('\nBC counts, invalid faces, parent material pairs, bounds (mm):')
    for i in range(1,10):
        print(f'BC {i}: n={counts[i]:,}; bad={bad[i]:,}; parents={dict(pairs[i])}; min={mins[i]}; max={maxs[i]}')
    print('First invalid examples:',example)
    overlap=int(np.count_nonzero(signal_nodes & ground_nodes))
    print('Nodes shared by 1 V and 0 V boundaries:',overlap)
    signal_area_ok=True
    for box,area in zip(boxes[1],signal_areas):
        dx,dy,dz=box[3:];expected=2*(dx*dy+dx*dz+dy*dz)
        good=np.isclose(area,expected,rtol=1e-5,atol=1e-5)
        signal_area_ok &= bool(good)
        print(f'1 V electrode x={box[0]+dx/2:g}: mesh area={area:.9g}, expected={expected:.9g}, pass={good}')
    dx,dy,dz=central[3:]; expected=2*(dx*dy+dx*dz+dy*dz)
    central_ok=bool(np.isclose(central_area,expected,rtol=1e-5,atol=1e-5))
    print(f'0 V central electrode x=0: mesh area={central_area:.9g}, expected={expected:.9g}, pass={central_ok}')
    passed = central_ok and signal_area_ok and not overlap and not sum(bad.values()) and not sum(bad_bodies.values()) and all(counts[i] for i in range(1,10)) and all(body_count[i] for i in range(1,4))
    print('GEOMETRIC AUDIT:', 'PASS' if passed else 'FAIL',flush=True)
    return passed


def show_inputs(root):
    for name in ('case.sif','case_zcheck.sif','elmer_mesh/mesh.names'):
        f=root/name
        if f.is_file(): print(f'\n--- {name} ---\n{f.read_text()}',flush=True)
    for name in ('elmersolver.log','elmersolver_zcheck.log'):
        f=root/name
        if not f.is_file(): continue
        print(f'\n--- {name}: last 100 lines ---',flush=True)
        from collections import deque
        with f.open(errors='replace') as stream:
            from itertools import islice
            head=list(islice(stream,50))
            lines=deque(stream,maxlen=100)
        print(''.join(head),flush=True)
        if lines: print('...\n'+''.join(lines),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path,nargs='?',default=Path.home()/'fem_detector_v6_40M')
    args=p.parse_args(); root=args.root.expanduser().resolve()
    show_inputs(root)
    if not audit(root): raise SystemExit(2)

if __name__=='__main__': main()
