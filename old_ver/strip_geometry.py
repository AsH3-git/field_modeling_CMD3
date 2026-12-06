#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Геометрия первого слоя. FreeCAD + описание примитивов в JSON, мм."""
import json
import os
import sys
from pathlib import Path

ROOT = Path.home() / 'fem_detector_v4'
LAYER = 1
PITCH = 2.700
WIDTH = 1.199
FR4_THICKNESS = .8
# Сохраняем толщину исходной Python-модели; CST использует .015 мм.
THICKNESS = float(os.environ.get('STRIP_THICKNESS_MM', '.001'))
X_HALF = 2 * PITCH + WIDTH / 2 + 100
Y_HALF = 100.
TOP_STRIP_LENGTH_Y = 10.0
ZMIN, ZMAX = -11.3125, 10.5175


def geometry():
    t = THICKNESS
    if not 0 < t < .1:
        raise ValueError('Некорректная толщина полоски')
    top0, top1 = -t/2, t/2
    fr0 = top0 - FR4_THICKNESS
    bot0 = fr0 - t
    # Пять верхних стрипов длиной ровно 10 мм, одна нижняя полоска.
    # Размер внешней области по Y не является длиной или числом стрипов.
    hy = TOP_STRIP_LENGTH_Y / 2
    outer = [-X_HALF, -Y_HALF, ZMIN, 2*X_HALF, 2*Y_HALF, ZMAX-ZMIN]
    def slab(name, role, a, b):
        return dict(name=name, role=role, box=[-X_HALF,-Y_HALF,a,2*X_HALF,2*Y_HALF,b-a])
    solids = [slab('stef','fr4',fr0,top0), slab('lxe_top','lxe',top1,ZMAX),
              slab('lxe_bottom','lxe',ZMIN,bot0)]
    for i in range(-2,3):
        solids.append(dict(name=f'top_strip_{i+2}',role='signal' if i==0 else 'ground',
            box=[i*PITCH-WIDTH/2,-hy,top0,WIDTH,2*hy,t]))
    solids.append(dict(name='bottom_strip_0',role='ground',
        box=[-X_HALF,-WIDTH/2,bot0,2*X_HALF,WIDTH,t]))
    return dict(schema=4, layer=LAYER, outer=outer, solids=solids, pitch=PITCH,
                strip_width=WIDTH, strip_thickness=t, bottom_strip_count=1,
                strip_length_y=TOP_STRIP_LENGTH_Y,
                z_top=[top0,top1],z_fr4=[fr0,top0],z_bottom=[bot0,fr0],
                cluster_x=4*PITCH+WIDTH, gap_material='vacuum')


def main():
    import FreeCAD as App
    import Part
    ROOT.mkdir(parents=True,exist_ok=True)
    data=geometry()
    doc=App.newDocument('StripDetector_V4')
    def box(b): return Part.makeBox(*b[3:],App.Vector(*b[:3]))
    for s in data['solids']:
        obj=doc.addObject('Part::Feature',s['name']); obj.Shape=box(s['box'])
        if not obj.Shape.isValid(): raise RuntimeError(s['name'])
    # Промежутки намеренно пустые в CAD, как в CST. В FEM они получают
    # отдельный объём фона с eps_r=1, чтобы уравнение решалось и в зазорах.
    doc.recompute(); doc.saveAs(str(ROOT/'geometry_hybrid.FCStd'))
    (ROOT/'geometry.json').write_text(json.dumps(data,indent=2))
    print(f'[INFO] X ±{X_HALF}; Y ±{Y_HALF}; Z {ZMIN} ... {ZMAX} mm')
    print(f'[INFO] 5 top strips, {data["bottom_strip_count"]} bottom strips; Y length {data["strip_length_y"]} mm; t={THICKNESS} mm')
    print(f'[SUCCESS] {ROOT / "geometry_hybrid.FCStd"}')

if __name__=='__main__' or 'FreeCAD' in sys.modules: main()
