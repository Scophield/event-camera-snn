from pathlib import Path
import csv
import numpy as np
from reportlab.pdfgen import canvas
p=Path(__file__).resolve().parent
z=np.load(p/'tensors.npz')['counts']
assert z.shape==(12,3,40,2048)
b=z.sum(axis=3)
with (p/'bins.csv').open('x',newline='') as f:
 w=csv.writer(f);w.writerow(['window_index','arm','bin_idx','ms_from_original_window_start','events'])
 for j in range(12):
  for k,name in enumerate(('source','scattered','gap')):
   w.writerows((j,name,i,i*50,int(n)) for i,n in enumerate(b[j,k]))
q=canvas.Canvas(str(p/'matched_input_qa.pdf'),pagesize=(640,440))
def text(x,y,s,sz=10,color='#182F43',bold=False):
 q.setFillColor(color);q.setFont('Helvetica-Bold' if bold else 'Helvetica',sz);q.drawString(x,y,s)
text(35,409,'Equal-count event loss leaves different temporal inputs',19,bold=True)
text(35,385,'TRAIN-only input check | one original recording, 12 overlapping cutoffs',10)
x0,w=68,520
q.setFillColor('#FBE7DC');q.rect(x0+30*w/40,165,5*w/40,172,stroke=0,fill=1)
text(x0+30*w/40+3,343,'250 ms gap',9,'#A34829',True)
for a,y,c,label in [(1,265,'#007871','A. Scattered loss'),(2,171,'#BD5B34','B. Contiguous gap')]:
 v=b[0,a]; maxv=b[0].max()
 text(36,y+56,label,11,c,True);text(488,y+56,f'{int(v.sum()):,} retained events',10,c)
 q.setFillColor(c)
 for i,n in enumerate(v):q.rect(x0+i*w/40,y,w/40-1,float(n)/maxv*48,stroke=0,fill=1)
 q.setStrokeColor('#B3C3C7');q.line(x0,y,x0+w,y)
for i,lab in enumerate(('0','500','1,000','1,500','2,000')):
 text(x0+i*w/4-9,143,lab,9)
text(197,124,'Time from original window start (ms)',10)
text(36,86,'First fixed cutoff shown above; each bar is a 50 ms event count (same scale).',10)
text(36,65,'All 12 paired cutoffs: scattered loss left 0 empty bins; the gap left 5.',11,bold=True)
text(36,42,'No model accuracy, missed gestures, or device latency measured.',10,'#A34829')
q.showPage();q.save()
