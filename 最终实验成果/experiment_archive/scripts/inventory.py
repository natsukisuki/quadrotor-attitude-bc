from pathlib import Path
import csv,hashlib,sys
def snapshot():
 for d in 'datasets checkpoints results scripts tests attitude_learning docs gym-pybullet-drones'.split():
  for p in sorted(Path(d).rglob('*')):
   if p.is_file() and not set(p.parts)&{'.git','__pycache__','.pytest_cache'}:
    yield [str(p),str(p.stat().st_size),hashlib.sha256(p.read_bytes()).hexdigest()]
if __name__=='__main__':
 p=Path('experiment_archive/01_environment/SHA256.csv')
 if p.exists():
  with p.open(encoding='utf-8-sig') as f: assert list(csv.reader(f))[1:]==list(snapshot())
  print('SHA256 OK')
 else:
  with p.open('x',encoding='utf-8-sig',newline='') as f:
   w=csv.writer(f);w.writerow(['原项目路径','字节','SHA256']);w.writerows(snapshot())
