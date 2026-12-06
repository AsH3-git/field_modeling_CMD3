#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Этап 3: проверка физических групп Gmsh, ElmerGrid, электростатика, VTU."""
import os
import json
import re
import shlex
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(os.environ.get('STRIP_ROOT',str(Path.home()/'fem_detector_v7_40M')))
MSH = ROOT / 'mesh_hybrid.msh'
MESH = ROOT / 'elmer_mesh'
SIF = ROOT / 'case.sif'
BODIES = {1:('LXe',1),2:('FR4',2),3:('Vacuum',3)}
BOUNDARIES = {1:('signal_1V',1.0),2:('ground_0V',0.0),
              3:('open_zmax',None),4:('open_zmin',None),
              5:('xmin_natural',None),6:('xmax_natural',None),
              7:('ymin_symmetry',None),8:('ymax_symmetry',None),
              9:('dielectric_interface',None)}
EPS_LXE = 1.89
EPS_FR4 = 4.3
EPS0 = 8.8542e-12


def stage(label, title):
    print('\n' + '=' * 70, flush=True)
    print(f'[ЭТАП 3{label}] {title}', flush=True)
    print('=' * 70, flush=True)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def expect(f, expected):
    actual = f.readline().strip()
    require(actual == expected, f'MSH: ожидалось {expected!r}, получено {actual!r}')


def seek_section(f, marker):
    for line in f:
        if line.strip() == marker:
            return
    raise RuntimeError(f'MSH: не найден раздел {marker}')


def prepare_msh():
    stage('a','Проверка готовых физических групп MSH 2.2 (без переклассификации)')
    manifest=json.loads((ROOT/'mesh_manifest.json').read_text())
    data=json.loads((ROOT/'geometry.json').read_text())
    require(manifest['schema']==7 and data['schema']==7 and data==manifest['geometry'], 'Геометрия изменилась: повторите этап 2.')
    bodies, boundaries = Counter(), Counter()
    with MSH.open('r',encoding='ascii') as f:
        seek_section(f,'$MeshFormat')
        require(f.readline().split()==['2.2','0','8'],'Нужен ASCII MSH 2.2')
        expect(f,'$EndMeshFormat')
        seek_section(f,'$PhysicalNames')
        names={}
        for _ in range(int(f.readline())):
            row=shlex.split(f.readline()); names[(int(row[0]),int(row[1]))]=row[2]
        expect(f,'$EndPhysicalNames')
        expected={(3,1):'lxe',(3,2):'fr4',(3,3):'vacuum'}
        expected.update({(2,i):name for i,(name,_) in BOUNDARIES.items()})
        require(names==expected,f'Неожиданные физические группы: {names}')
        seek_section(f,'$Nodes'); n=int(f.readline())
        require(n==manifest['nodes'],'Число узлов отличается от manifest')
        seek_section(f,'$Elements'); ne=int(f.readline())
        for _ in range(ne):
            row=f.readline().split(); require(len(row)>=5,'Оборванный MSH')
            etype,ntags=int(row[1]),int(row[2]); tag=int(row[3])
            require(ntags>=2,'Нет physical/elementary тегов')
            require(etype in (2,4),'Неподдерживаемый тип элемента')
            require(len(row)==3+ntags+(3 if etype==2 else 4),'Неверная запись элемента')
            (bodies if etype==4 else boundaries)[tag]+=1
        expect(f,'$EndElements')
    require(set(bodies)==set(BODIES) and set(boundaries)==set(BOUNDARIES),'Не все группы присутствуют в сетке')
    require(sum(bodies.values())==manifest['tets'] and sum(boundaries.values())==manifest['triangles'],'Число элементов не совпадает с manifest')
    print(f'[INFO] Bodies: {dict(bodies)}; BC: {dict(boundaries)}',flush=True)
    return bodies,boundaries


def run_logged(cmd, log, cwd=ROOT):
    print(f'[CMD] {shlex.join(map(str, cmd))}', flush=True)
    print(f'[LOG] {log}', flush=True)
    # Не скрываем stdout/stderr и не накапливаем весь вывод в RAM.
    with log.open('w', encoding='utf-8') as out:
        with subprocess.Popen(list(map(str, cmd)), cwd=cwd, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, encoding='utf-8',
                              errors='replace', bufsize=1) as proc:
            for line in proc.stdout:
                out.write(line)
                out.flush()
                print(line, end='', flush=True)
            code = proc.wait()
    require(code == 0, f'Процесс завершился с кодом {code}. См. {log}')
    # Некоторые сборки Fortran могут закончить STOP без ненулевого кода.
    with log.open(encoding='utf-8') as f:
        errors = [line.strip() for line in f if re.match(r'^\s*(?:ERROR\s*::|FATAL\b|forrtl:\s*severe)', line, re.I)]
    require(not errors, f'Ошибка в журнале {log}: {errors[:5]}')


def count_ids(path):
    counts = Counter()
    with path.open() as f:
        for line in f:
            row = line.split()
            if row:
                counts[int(row[1])] += 1
    return counts


def validate_mesh(expected):
    for name in ('mesh.header','mesh.nodes','mesh.elements','mesh.boundary'):
        path=MESH/name
        require(path.is_file() and path.stat().st_size>0,f'Отсутствует {path}')
    with (MESH/'mesh.header').open() as f:
        n,ne,nb=map(int,f.readline().split()[:3])
    bodies=count_ids(MESH/'mesh.elements')
    boundaries=count_ids(MESH/'mesh.boundary')
    require(n>0 and sum(bodies.values())==ne and sum(boundaries.values())==nb,'Несогласованный mesh.header')
    require(bodies==expected[0],f'ElmerGrid изменил тела: {bodies}')
    require(boundaries==expected[1],f'ElmerGrid изменил границы: {boundaries}')
    # В Elmer mesh.boundary: id, BC id, parent 1, parent 2, type, nodes...
    with (MESH/'mesh.boundary').open() as f:
        for line in f:
            row=line.split()
            if not row: continue
            bid,p1,p2=map(int,row[1:4]); parents=int(p1>0)+int(p2>0)
            require(parents==(2 if bid==9 else 1),f'Неверная топология границы {bid}: {row[:5]}')
    print(f'[INFO] Elmer mesh: {n:,} узлов, {ne:,} тетраэдров, {nb:,} граней',flush=True)


def convert_mesh(grid,expected):
    stage('b','Конвертация MSH -> Elmer mesh')
    MESH.mkdir(exist_ok=True)
    for name in ('mesh.header','mesh.nodes','mesh.elements','mesh.boundary','mesh.names'):
        (MESH/name).unlink(missing_ok=True)
    run_logged([grid,'14','2',MSH,'-out',MESH,'-removelowdim','-removeunused'],ROOT/'elmergrid.log')
    validate_mesh(expected)


def write_sif():
    stage('c', 'Создание SIF: электростатика и встроенный вывод VTU')
    # Встроенный Post File устраняет необходимость в Solver 2.
    text = f'''Header
  CHECK KEYWORDS Warn
  Mesh DB "." "elmer_mesh"
End

Simulation
  Max Output Level = 5
  Coordinate System = Cartesian 3D
  Coordinate Mapping(3) = 1 2 3
  Simulation Type = Steady State
  Steady State Max Iterations = 1
  Output Intervals = 1
  Output File = "case.result"
  Post File = "case.vtu"
End

Constants
  Permittivity Of Vacuum = Real {EPS0:.14g}
End

Material 1
  Name = "LXe"
  Relative Permittivity = Real {EPS_LXE}
End

Material 2
  Name = "FR-4"
  Relative Permittivity = Real {EPS_FR4}
End

Material 3
  Name = "Vacuum gaps"
  Relative Permittivity = Real 1.0
End

Equation 1
  Name = "Electrostatics"
  Active Solvers(1) = 1
End

Solver 1
  Equation = "Electrostatics"
  Procedure = "StatElecSolve" "StatElecSolver"
  Variable = Potential
  Variable DOFs = 1
  Calculate Electric Field = Logical True
  Linear System Solver = Iterative
  Linear System Iterative Method = CG
  Linear System Preconditioning = Diagonal
  Linear System Symmetric = Logical True
  Linear System Scaling = Logical True
  Linear System Max Iterations = 5000
  Linear System Convergence Tolerance = 1.0e-10
  Linear System Abort Not Converged = Logical True
  Linear System Residual Output = 10
  Steady State Convergence Tolerance = 1.0e-8
End

'''
    for i, (name, mat) in BODIES.items():
        text += f'Body {i}\n  Name = "{name}"\n  Target Bodies(1) = {i}\n  Equation = 1\n  Material = {mat}\nEnd\n\n'
    for i, (name, potential) in BOUNDARIES.items():
        if potential is not None:
            text += f'Boundary Condition {i}\n  Name = "{name}"\n  Target Boundaries(1) = {i}\n  Potential = Real {potential:.1f}\nEnd\n\n'

    # Сохраняем константы и материалы в физических единицах, как в рабочем
    # скрипте пользователя. Electric Infinity BC — приближение Elmer,
    # не точный оператор продолжения поля в LXe.
    for i in (3,4):
        name=BOUNDARIES[i][0]
        text += (f'Boundary Condition {i}\n  Name = "{name}"\n'
                 f'  Target Boundaries(1) = {i}\n  Electric Infinity BC = Logical True\n'
                 '  Farfield Potential = Real 0.0\nEnd\n\n')
    for i in (5,6,7,8):
        text += f'Boundary Condition {i}\n  Name = "{BOUNDARIES[i][0]}"\n  Target Boundaries(1) = {i}\n  Electric Flux = Real 0.0\nEnd\n\n'
    text += '! X and Y faces: zero normal flux. Interface 9: no imposed BC.\n'
    SIF.write_text(text,encoding='ascii')
    (ROOT/'ELMERSOLVER_STARTINFO').write_text('case.sif\n1\n',encoding='ascii')
    print(f'[SUCCESS] {SIF}',flush=True)


def snapshot_vtu():
    return {p: (p.stat().st_mtime_ns, p.stat().st_size, p.stat().st_ino)
            for p in ROOT.rglob('case*.vtu') if p.is_file()}


def solve(solver):
    stage('d', 'Запуск ElmerSolver')
    before = snapshot_vtu()
    # Вызов по имени SIF (поддерживается ElmerSolver); cwd критичен для Mesh DB.
    run_logged([solver, SIF.name], ROOT / 'elmersolver.log')
    stage('e', 'Проверка результатов VTU')
    after = snapshot_vtu()
    new = [p for p, stamp in after.items() if stamp != before.get(p) and stamp[1] > 0]
    require(new, f'Новый VTU не создан. См. {ROOT / "elmersolver.log"} и {SIF}.')
    # Не выдаём произвольный непустой файл за VTK: проверяем сигнатуру.
    for path in sorted(new):
        with path.open('rb') as f:
            prefix = f.read(8192)
        require(b'<VTKFile' in prefix and b'UnstructuredGrid' in prefix,
                f'Файл не похож на VTU UnstructuredGrid: {path}')
        print(f'[SUCCESS] VTU: {path} ({path.stat().st_size / 1024**2:.2f} MiB)', flush=True)
        print(f'[INFO] paraview {shlex.quote(str(path))}', flush=True)
    print('[SUCCESS] Этап 3 завершён: получен новый VTU.', flush=True)


def main():
    solver=shutil.which('ElmerSolver')
    require(solver,'ElmerSolver не найден в PATH')
    expected=prepare_msh()
    if os.environ.get('STRIP_REUSE_MESH')=='1':
        validate_mesh(expected)
        # Prevent reuse of a mesh converted before the latest MSH was written.
        require((MESH/'mesh.header').stat().st_mtime_ns>=MSH.stat().st_mtime_ns,
                'Elmer mesh устарела: повторите без STRIP_REUSE_MESH')
    else:
        grid=shutil.which('ElmerGrid'); require(grid,'ElmerGrid не найден в PATH')
        convert_mesh(grid,expected)
    write_sif()
    raise SystemExit("Use run_strip_v7.py for residual-checked CG solve.")

if __name__=='__main__':
    try: main()
    except (RuntimeError,OSError,ValueError,KeyError) as exc:
        print(f'[ERROR] {exc}',file=sys.stderr,flush=True); sys.exit(1)
