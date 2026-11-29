from pathlib import Path
import numpy as np
from reportlab.pdfgen import canvas
d=Path(__file__).resolve().parent
z=np.load(d/'prediction_logits.npz')
p=canvas.Canvas(str(d/'paired_logit_diagnostic.pdf'),pagesize=(720,443))
def label(x,y,s,n=10,c='#193044',bold=False):
 p.setFillColor(c);p.setFont('Helvetica-Bold' if bold else 'Helvetica',n);p.drawString(x,y,s)
label(42,410,'Equal-count loss moved logits, not the predicted class',20,bold=True)
label(42,385,'Frozen models, same retained count, one TRAIN recording, 12 overlapping cutoffs',11)
colors=['#007871','#C65D2D']
label(44,350,'Scattered loss',11,colors[0],True);label(152,350,'Contiguous gap',11,colors[1],True)
for i,arch in enumerate(['snn','relu']):
 q=z[arch]; err=np.abs(q[:,1:]-q[:,:1]).mean(-1)
 x=56+339*i; y=143; w=257; h=154; ymax=np.ceil(err.max()*10)/10
 label(x,y+h+29,{'snn':'A  Frozen SNN','relu':'B  Frozen count ReLU'}[arch],13,bold=True)
 label(x,y+h+12,'Mean absolute change across 11 logits',9)
 p.setStrokeColor('#B1BEC2');p.line(x,y,x+w,y);p.line(x,y,x,y+h)
 label(x-29,y-3,'0',9);label(x-29,y+h-3,f'{ymax:.1f}',9)
 for a,c in enumerate(colors):
  p.setStrokeColor(c);p.setFillColor(c); p.setLineWidth(1.55)
  xy=[(x+12+j*(w-24)/11,y+h*float(v)/ymax) for j,v in enumerate(err[:,a])]
  for r,t in zip(xy,xy[1:]):p.line(*r,*t)
  for r,t in xy:p.circle(r,t,2.6,stroke=0,fill=1)
 label(x+5,y-17,'1',9);label(x+w-23,y-17,'12',9)
 label(x+69,y-33,'Fixed decision cutoff',10)
 med=np.median(err,axis=0)
 label(x,y-52,f'Medians: {med[0]:.3f} (scatter), {med[1]:.3f} (gap)',10)
label(44,60,'0/12 argmax changes for either model or mask. No labels were read.',12,bold=True)
label(44,37,'Compare mask types within each panel. Logits are not calibrated across models.',10)
p.showPage();p.save()
