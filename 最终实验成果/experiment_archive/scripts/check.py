"""检查文档、图表与 Excel。--github 允许缺少本机单独保存的原始轨迹。"""
from pathlib import Path
import re,hashlib,argparse,csv,math,subprocess
from xml.etree import ElementTree as ET
from PIL import Image
import openpyxl as xl
delivery=Path('最终实验成果')
A=delivery/'experiment_archive';U=delivery/'team_delivery'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def urls(root):
 n=0
 for p in [*root.rglob('*.md'),*root.rglob('*.html')]:
  body=p.read_text()
  assert '§' not in body and '\ufffd' not in body
  for v in re.findall(r'\]\(([^)]+)\)|(?:src|href)="([^"]+)"',body):
   v=v[0] or v[1]
   if v.startswith('#'):assert f'id="{v[1:]}"' in body;continue
   dest=(p.parent/v).resolve()
   assert root.resolve() in dest.parents and dest.is_file(),(p,v)
   n+=1
 return n
def xlsx():
 b=xl.load_workbook(A/'tables/EXPERIMENT_RESULTS.xlsx')
 assert len(b.sheetnames)==18
 for w in b:
  assert w.freeze_panes=='A2' and w.auto_filter.ref==w.dimensions
  with (A/'tables'/(w.title+'.csv')).open(encoding='utf-8-sig') as h:rows=list(csv.reader(h))
  assert len(rows)==w.max_row and len(rows[0])==w.max_column
  for row,excel in zip(rows,w.rows):
   for source,c in zip(row,excel):
    if c.value is None:assert source==''
    elif c.data_type=='n':
     assert math.isclose(float(source),c.value,abs_tol=1e-12)
     if '(%)' in rows[0][c.column-1]:assert '%' in c.number_format
    else:assert source==c.value,(w.title,c.coordinate,source,c.value)
  print(w.title,w.max_row-1)
 assert sha(U/'EXPERIMENT_RESULTS.xlsx')==sha(A/'tables/EXPERIMENT_RESULTS.xlsx')
def inspect(github=False):
 xlsx()
 for root in (A,U):
  print(root,urls(root))
  for p in root.rglob('*.csv'):
   with p.open(encoding='utf-8-sig') as h:
    rows=csv.reader(h);n=len(next(rows));assert all(len(row)==n for row in rows)
  for p in root.rglob('*.png'):
   with Image.open(p) as image:
    assert min(image.info['dpi'])>=300
    image.verify()
  for p in root.rglob('*.svg'):ET.parse(p)
  for p in root.rglob('*.pdf'):
   assert re.search(rb'Pages:\s+1\b',subprocess.check_output(['pdfinfo',str(p)]))
  assert len(list((root/'figures_selected').glob('*.png')))==20
 for ext in ['png','pdf','svg']:
  orig=list(A.glob('*/figures/*.'+ext))
  assert len(orig)==56
  m={sha(p) for p in orig}
  assert len(m)==56 and all(sha(p) in m for p in U.rglob('*.'+ext))
 assert len(re.findall(r'^\*\*\d\d　', (A/'12_defense_demo/DEFENSE_QA.md').read_text(),re.M))==45
 assert (A/'PROJECT_SUMMARY.md').read_text().replace('](','](experiment_archive/')==(delivery/'PROJECT_SUMMARY.md').read_text()
 print(delivery,urls(delivery))
 if github:
  doc=Path('README.md')
  for link in re.findall(r'\]\(([^)]+)\)',doc.read_text()):
   dest=(doc.parent/link).resolve()
   assert Path.cwd() in dest.parents and dest.is_file(),(doc,link)
  with (A/'01_environment/SHA256.csv').open(encoding='utf-8-sig') as f:
   inventory={row[0] for row in list(csv.reader(f))[1:]}
  for weight in ['phase3','phase6_extra/LSTM-10_20261214','phase6_extra/LSTM-25_20261216']:
   assert (Path('checkpoints')/weight/'best.pt').is_file(),weight
 for l in (A/'scripts/figures.psv').read_text().splitlines():
  k,t,p,s,n=l.split('|');assert (A/p).exists()
  for src in s.split('，'):
   if not src.endswith(('.npz','.csv')) or '{' in src:continue
   if github and re.fullmatch(r'results/phase[56](_extra)?/runs/[^/]+/[^/]+[.]npz',src):
    assert src in inventory,src
   else:assert Path(src).is_file(),src
 print('文件及链接检查通过')

if __name__=='__main__':
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--github',action='store_true',help='只检查仓库交付内容，未分发的原始轨迹核对清单路径')
 inspect(parser.parse_args().github)
