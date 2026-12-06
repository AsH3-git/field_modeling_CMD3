#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Этап 2: согласованная сетка OCC/Gmsh, физические группы и подбор числа тетраэдров.
Запуск системным Python с модулем gmsh. Не требует FreeCAD API.
"""
import json
import math
import os
from collections import Counter
from pathlib import Path
try:
    import gmsh
except ImportError as e:
    raise SystemExit('Нужен Python-модуль gmsh в используемом интерпретаторе.') from e

ROOT = Path(os.environ.get('STRIP_ROOT',str(Path.home()/'fem_detector_v7_40M')))
TARGET = int(os.environ.get('STRIP_TARGET_TETS','40000000'))
ATTEMPTS = int(os.environ.get('STRIP_MESH_ATTEMPTS','3'))
SCALE = float(os.environ.get('STRIP_MESH_FACTOR','1.0'))
MAX_TETS = int(os.environ.get('STRIP_MAX_TETS','44000000'))
if not (0<TARGET<=MAX_TETS and ATTEMPTS>=1 and 0<SCALE<100):
    raise SystemExit('Некорректные параметры сетки.')

# Физические группы: ID в MSH и Elmer должны совпасть.
BODIES = {1:'lxe',2:'fr4',3:'vacuum'}
BCS = {1:'signal_1V',2:'ground_0V',3:'open_zmax',4:'open_zmin',
       5:'xmin_natural',6:'xmax_natural',7:'ymin_symmetry',8:'ymax_symmetry',9:'dielectric_interface'}

def require(ok, msg):
    if not ok: raise RuntimeError(msg)

def build_geometry(data):
    model=gmsh.model; occ=model.occ
    outer=data['outer']; specs=data['solids']
    domain=occ.addBox(*outer)
    tools=[(3,occ.addBox(*s['box'])) for s in specs]
    # Фрагментация гарантирует общие поверхности LXe, FR4 и электродов.
    out, mapping=occ.fragment([(3,domain)],tools,removeObject=True,removeTool=True)
    occ.synchronize()
    require(len(mapping)==1+len(specs),'Неожиданная карта OCC fragment')
    vols=lambda a:{tag for dim,tag in a if dim==3}
    all_vols=vols(out)
    material={role:set() for role in ('fr4','lxe','signal','ground')}
    seen=set()
    for s, mapped in zip(specs,mapping[1:]):
        v=vols(mapped)
        require(v and not (v & seen),f'Пустой или пересекающийся объём: {s["name"]}')
        expected=math.prod(s['box'][3:])
        actual=sum(occ.getMass(3,i) for i in v)
        require(math.isclose(expected,actual,rel_tol=1e-6,abs_tol=1e-8),f'Объём {s["name"]} не совпадает с FreeCAD.')
        material[s['role']].update(v); seen.update(v)
    vacuum=all_vols-seen
    lxe=material['lxe']
    require(vacuum and all(material.values()),'Не найдены все материалы')
    # Остаток outer разрешён только в двух тонких слоях полосок.
    expected_gap=math.prod(outer[3:])-sum(math.prod(s['box'][3:]) for s in specs)
    require(math.isclose(sum(occ.getMass(3,i) for i in vacuum),expected_gap,rel_tol=1e-5,abs_tol=1e-5),'Неверный объём зазоров')
    for v in vacuum:
        bb=model.getBoundingBox(3,v)
        require(any(bb[2]>=a-1e-5 and bb[5]<=b+1e-5 for a,b in (data['z_top'],data['z_bottom'])),'Фоновый объём вне слоя полосок')
    require(math.isclose(sum(occ.getMass(3,i) for i in all_vols),math.prod(outer[3:]),rel_tol=1e-8), 'Расчётный объём имеет пустоты или перекрытия')
    # Идеальные проводники: решаем только в диэлектриках, потенциал на всей
    # поверхности каждого стрипа. Не моделируем металл как epsilon_r=1.
    active=lxe|material['fr4']|vacuum
    metal=material['signal']|material['ground']
    surfaces={i:set() for i in BCS}
    lo=outer[:3]; hi=[lo[i]+outer[i+3] for i in range(3)]
    tol=1e-5  # OCC bounding box имеет небольшой численный припуск
    plane_ids={(2,1):3,(2,0):4,(0,0):5,(0,1):6,(1,0):7,(1,1):8}
    for _,s in model.getEntities(2):
        up,_=model.getAdjacencies(2,s); adj=set(map(int,up))
        if not adj & active: continue
        if adj & material['signal']:
            require(not adj & material['ground'],'Короткое замыкание стрипов')
            surfaces[1].add(s); continue
        if adj & material['ground']:
            surfaces[2].add(s); continue
        if sum(bool(adj & g) for g in (lxe,material['fr4'],vacuum))==2:
            surfaces[9].add(s); continue
        if len(adj & active)==2: continue
        bb=model.getBoundingBox(2,s)
        ids=[bid for (axis,side),bid in plane_ids.items()
             if max(abs(bb[axis]-(hi if side else lo)[axis]),abs(bb[axis+3]-(hi if side else lo)[axis]))<tol]
        require(len(ids)==1,f'Неопознанная внешняя поверхность {s}, bbox={bb}, adj={adj}')
        surfaces[ids[0]].add(s)
    for spec in (s for s in specs if s['role']=='signal' or (s['name'].startswith('top_') and s['strip_index']==0)):
        # Y end faces are cuts through the conductor, not exposed to dielectric.
        vs=vols(mapping[1+specs.index(spec)])
        bc=1 if spec['role']=='signal' else 2
        own={face for face in surfaces[bc] if set(map(int,model.getAdjacencies(2,face)[0])) & vs}
        dx,dy,dz=spec['box'][3:]
        area=sum(occ.getMass(2,f) for f in own)
        require(math.isclose(area,2*(dx*dy+dy*dz),rel_tol=1e-7,abs_tol=1e-7),f'Wrong exposed area for {spec["name"]}: {area}')
        print(f'[PASS] {spec["name"]}: complete {spec["potential_V"]:g} V boundary area {area:.8g} mm^2')
    # Удаляем только объёмы металла; грани, общие с диэлектриками, сохраняются.
    occ.remove([(3,i) for i in sorted(metal)],recursive=False)
    occ.synchronize()
    require({tag for _,tag in model.getEntities(3)}==active,'Ошибка удаления объёмов проводников')
    for tag, group in [(1,lxe),(2,material['fr4']),(3,vacuum)]:
        model.addPhysicalGroup(3,sorted(group),tag); model.setPhysicalName(3,tag,BODIES[tag])
    for tag,group in surfaces.items():
        require(group,f'Пустая физическая группа {BCS[tag]}')
        for s in group:
            up,_=model.getAdjacencies(2,s)
            require(len(up)>0,f'Поверхность {s} потеряла соседний диэлектрик')
        model.addPhysicalGroup(2,sorted(group),tag); model.setPhysicalName(2,tag,BCS[tag])
        print(f'[INFO] BC {tag}: {BCS[tag]}, {len(group)} CAD surfaces')


def mesh_sizes(data):
    o=gmsh.option.setNumber
    o('Mesh.MshFileVersion',2.2); o('Mesh.Binary',0); o('Mesh.SaveAll',0)
    o('Mesh.ElementOrder',1); o('Mesh.Algorithm',6); o('Mesh.Algorithm3D',10)
    o('Mesh.MeshSizeFromPoints',0); o('Mesh.MeshSizeFromCurvature',0)
    o('Mesh.MeshSizeExtendFromBoundary',0)
    o('Mesh.MeshSizeMin',0.001); o('Mesh.MeshSizeMax',3.0)
    o('General.NumThreads',int(os.environ.get('STRIP_GMSH_THREADS','4')))
    # Градиентная сетка: мелкая в центральной области,
    # переходные зоны автоматически следуют длине верхних полосок.
    f=gmsh.model.mesh.field
    hx=data['cluster_x']/2; hy=data['strip_length_y']/2; sx=data['signal_x_half']
    z0=data['z_bottom'][0]; z1=data['z_top'][1]
    def box(size, xhalf, yhalf, zpad, transition):
        k=f.add('Box')
        for key,val in {'VIn':size,'VOut':3.,'XMin':-xhalf,'XMax':xhalf,
           'YMin':-yhalf,'YMax':yhalf,'ZMin':z0-zpad,'ZMax':z1+zpad,
           'Thickness':transition}.items(): f.setNumber(k,key,val)
        return k
    fields=[box(.045,sx+.45,2.7,.55,1.2),
            box(.20,sx+1.,hy+1.,.6,2.),
            box(.65,hx+10.,hy+4.,5.,8.)]
    # Refine the entire extended bottom-strip plane as well, at a coarser scale.
    fields.append(box(.9,data['outer'][3]/2,hy+1.,.2,1.))
    k=f.add('Min'); f.setNumbers(k,'FieldsList',fields); f.setAsBackgroundMesh(k)


def count_msh(path):
    counts=Counter(); n=0
    with path.open('r',encoding='ascii') as f:
        for line in f:
            if line.strip()=='$Nodes': n=int(next(f))
            if line.strip()=='$Elements':
                ne=int(next(f))
                for _ in range(ne):
                    row=next(f).split(); counts[int(row[1])]+=1
                break
    require(n>0 and counts[4]>0 and counts[2]>0,'Пустая сетка')
    require(set(counts)<={2,4},f'Неожиданные типы элементов: {counts}')
    return n,counts


def main():
    data=json.loads((ROOT/'geometry.json').read_text()); require(data['schema']==7,'Запустите новый этап 1')
    from strip_geometry import validate
    validate(data)
    final=ROOT/'mesh_hybrid.msh'; candidate=ROOT/'mesh_candidate.msh'; best=ROOT/'mesh_best.msh'
    manifest=ROOT/'mesh_manifest.json'
    for p in (candidate,best,manifest): p.unlink(missing_ok=True)
    best_error=float('inf'); best_info=None; scale=SCALE
    gmsh.initialize()
    try:
        gmsh.model.add('StripDetector_V7'); build_geometry(data); mesh_sizes(data)
        gmsh.write(str(ROOT/'geometry_fragmented.brep'))
        for attempt in range(1,ATTEMPTS+1):
            print(f'[INFO] Mesh attempt {attempt}/{ATTEMPTS}; size factor={scale:.5g}',flush=True)
            gmsh.option.setNumber('Mesh.MeshSizeFactor',scale)
            gmsh.model.mesh.generate(3)
            gmsh.write(str(candidate)); n,counts=count_msh(candidate); nt=counts[4]
            print(f'[INFO] nodes={n:,}, tetrahedra={nt:,}, triangles={counts[2]:,}',flush=True)
            error=abs(nt-TARGET)/TARGET
            if nt<=MAX_TETS and error<best_error:
                candidate.replace(best); best_error=error; best_info=(n,nt,counts[2],scale)
            else: candidate.unlink(missing_ok=True)
            if error<=.10 and nt<=MAX_TETS: break
            if attempt<ATTEMPTS:
                gmsh.model.mesh.clear()
                # N ~ h^-3: это оценка, не гарантия, т.к. сетка неоднородна.
                scale*=max(.65,min(1.6,(nt/TARGET)**(1/3)))
        require(best_info is not None,'Все сетки превысили STRIP_MAX_TETS; увеличьте STRIP_MESH_FACTOR')
        best.replace(final)
        n,nt,nb,scale=best_info
        manifest.write_text(json.dumps({'schema':7,'geometry':data,'nodes':n,'tets':nt,'triangles':nb,'factor':scale,'target':TARGET},indent=2))
        print(f'[SUCCESS] {final}; tetrahedra={nt:,}; nodes={n:,}; factor={scale:.5g}')
        if best_error>.10: print('[WARNING] Целевой диапазон +/-10% не достигнут; сохранена ближайшая допустимая сетка.')
    finally:
        gmsh.finalize()
        candidate.unlink(missing_ok=True); best.unlink(missing_ok=True)

if __name__=='__main__': main()
