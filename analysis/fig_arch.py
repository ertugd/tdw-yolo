"""Fig. 1 of the paper, the architecture of TDW-YOLO."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import DATA, OUT
import matplotlib; matplotlib.use('Agg'); matplotlib.rcParams['pdf.fonttype']=42
matplotlib.rcParams['font.family']='serif'; matplotlib.rcParams['font.serif']=['STIXGeneral','DejaVu Serif']
matplotlib.rcParams['mathtext.fontset']='stix'
import matplotlib.pyplot as plt, numpy as np, cv2
from matplotlib.patches import FancyBboxPatch, Rectangle
C={'conv':('#a8d8ea','#2f7f9f'),'c3k2':('#f9c74f','#b8860b'),'cat':('#b8a9d9','#5b4a8b'),'up':('#e3e3e3','#7a7a7a'),
   'down':('#d6ecf7','#4a8db0'),'sppf':('#ded7ee','#6f6290'),'c2psa':('#ded7ee','#6f6290'),'c2d':('#f8c8a0','#b06a2c'),'dw':('#bfe3d0','#3d8b63')}
RED='#c0392b'; BLUE='#1f5fbf'; VIO='#7b2cbf'
C['dys']=('#cfe0fb','#1f5fbf')
fig,ax=plt.subplots(figsize=(7.2,4.6)); ax.set_xlim(-0.3,20.2); ax.set_ylim(-1.45,12.3); ax.axis('off')
def blk(x,y,t,kind,w=1.75,h=0.62,fs=6.6,new=False,rot=0,edge=None):
    fc,ec=C[kind]
    e=edge or (RED if new else None)
    ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle='round,pad=0.02,rounding_size=0.12',fc=fc,ec=e or ec,lw=1.6 if e else 0.7,zorder=3))
    ax.text(x,y,t,ha='center',va='center',fontsize=fs,zorder=4,rotation=rot)
    return (x,y,w,h)
def ln(pts,c='k',arrow=True,lw=0.8):
    pts=np.array(pts,float)
    ax.plot(pts[:-1,0] if arrow else pts[:,0],pts[:-1,1] if arrow else pts[:,1],c=c,lw=lw,zorder=2,solid_capstyle='round') if len(pts)>2 or not arrow else None
    if arrow:
        a,b=pts[-2],pts[-1]
        ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='-|>',color=c,lw=lw,mutation_scale=7,shrinkA=0,shrinkB=0),zorder=2)
def lab(x,y,t,c='k',ha='left',fs=6.4): ax.text(x,y,t,fontsize=fs,color=c,ha=ha,va='bottom',zorder=5)
H=0.62; hh=H/2
# ---------------- backbone column 1 (upwards)
x1=1.55
img=cv2.imread(str(DATA['visdrone']/'images'/'test'/'0000320_04050_d_0000012.jpg'))[:,:,::-1]; h0,w0=img.shape[:2]; img=img[:, (w0-h0)//2:(w0-h0)//2+h0]
ax.imshow(img,extent=(x1-0.8,x1+0.8,-1.25,0.35),zorder=3)
ax.text(0.38,-0.45,'Input, 640 × 640',rotation=90,ha='center',va='center',fontsize=6.0)
b_c1=blk(x1,1.2,'Conv','conv'); lab(x1+0.95,1.25,'P1/2')
b_c2=blk(x1,2.5,'Conv','conv'); lab(x1+0.95,2.55,'P2/4')
b_b2=blk(x1,3.8,'C3k2','c3k2')
b_c3=blk(x1,5.1,'Conv','conv')
ln([(x1,0.38),(x1,1.2-hh)]); ln([(x1,1.2+hh),(x1,2.5-hh)]); ln([(x1,2.5+hh),(x1,3.8-hh)]); ln([(x1,3.8+hh),(x1,5.1-hh)])
# ---------------- backbone column 2 (downwards)
x2=4.35
b_b3=blk(x2,8.9,'C3k2','c3k2')
blk(x2,7.6,'Conv','conv'); b_b4=blk(x2,6.3,'C3k2','c3k2'); blk(x2,5.0,'Conv','conv'); blk(x2,3.7,'C3k2','c3k2')
blk(x2,2.45,'SPPF','sppf'); b_b5=blk(x2,1.2,'C2PSA','c2psa')
ln([(x1,5.1+hh),(x1,8.9),(x2-0.875,8.9)])
for ya,yb in [(8.9,7.6),(7.6,6.3),(6.3,5.0),(5.0,3.7),(3.7,2.45),(2.45,1.2)]: ln([(x2,ya-hh),(x2,yb+hh)])
# ---------------- neck top-down column 3 (upwards)
x3=7.45
blk(x3,2.45,'DySample ×2','dys',fs=6.0,edge=BLUE); c31=blk(x3,3.7,'Concat','cat'); t4=blk(x3,4.95,'C3k2','c3k2')
blk(x3,6.2,'DySample ×2','dys',fs=6.0,edge=BLUE); c32=blk(x3,7.45,'Concat','cat'); t3=blk(x3,8.7,'C3k2','c3k2')
blk(x3,9.95,'DySample ×2','dys',fs=6.0,edge=BLUE); c33=blk(x3,11.2,'Concat','cat',new=True)
for ya,yb in [(2.45,3.7),(3.7,4.95),(4.95,6.2),(6.2,7.45),(7.45,8.7)]: ln([(x3,ya+hh),(x3,yb-hh)])
ln([(x3,8.7+hh),(x3,9.95-hh)],c=RED); ln([(x3,9.95+hh),(x3,11.2-hh)],c=RED)
# B5 -> up1 and -> N5 concat
ln([(x2+0.875,1.2),(5.9,1.2),(5.9,2.45),(x3-0.875,2.45)]); lab(6.05,1.27,'C5: P5/32',fs=5.8)
# B4 -> concat1
ln([(x2+0.875,6.3),(5.65,6.3),(5.65,3.7),(x3-0.875,3.7)]); lab(5.27,6.37,'C4: P4/16',fs=5.8)
# B3 -> concat2
ln([(x2+0.875,8.9),(6.15,8.9),(6.15,7.45),(x3-0.875,7.45)]); lab(5.27,8.97,'C3: P3/8',fs=5.8)
# B2 -> concat3 (red)
ln([(x1-0.875,3.8),(0.15,3.8),(0.15,11.2),(x3-0.875,11.2)],c=RED); lab(0.3,11.27,'C2: P2/4',c=RED)
# ---------------- neck bottom-up column 4 (downwards)
x4=10.45
n2=blk(x4,11.2,'C3k2','c3k2',new=True)
ln([(x3+0.875,11.2),(x4-0.875,11.2)],c=RED)
blk(x4,9.95,'Down-Sample ×2','down',fs=5.8,new=True); c41=blk(x4,8.7,'Concat','cat',new=True); n3=blk(x4,7.45,'C3k2','c3k2',new=True)
blk(x4,6.2,'Down-Sample ×2','down',fs=5.8); c42=blk(x4,4.95,'Concat','cat'); n4=blk(x4,3.7,'C3k2','c3k2')
blk(x4,2.45,'Down-Sample ×2','down',fs=5.8); c43=blk(x4,1.2,'Concat','cat'); n5=blk(x4,-0.05,'C3k2','c3k2')
ln([(x4,11.2-hh),(x4,9.95+hh)],c=RED); ln([(x4,9.95-hh),(x4,8.7+hh)],c=RED); ln([(x4,8.7-hh),(x4,7.45+hh)],c=RED)
for ya,yb in [(7.45,6.2),(6.2,4.95),(4.95,3.7),(3.7,2.45),(2.45,1.2),(1.2,-0.05)]: ln([(x4,ya-hh),(x4,yb+hh)])
ln([(x3+0.875,8.7),(x4-0.875,8.7)])
ln([(x3+0.875,4.95),(x4-0.875,4.95)])
ln([(5.9,1.2),(x4-0.875,1.2)])
# ---------------- heads
xh0=12.75
def head(yc,name,new=False):
    ec=RED if new else '#555555'
    ax.add_patch(Rectangle((xh0-0.15,yc-0.78),6.05,1.56,fill=False,ls=(0,(3,2)),ec=ec,lw=1.2 if new else 0.8,zorder=1))
    for dy,k1,t1,k2,t2 in [(0.38,'conv','Conv','conv','Conv'),(-0.38,'dw','DWConv+Conv','dw','DWConv+Conv')]:
        y=yc+dy; e=VIO if dy<0 else None
        f=5.6 if dy>0 else 5.2; blk(xh0+0.95,y,t1,k1,w=1.55,h=0.5,fs=f,new=new,edge=e); blk(xh0+2.75,y,t2,k2,w=1.55,h=0.5,fs=f,new=new,edge=e); blk(xh0+4.45,y,'Conv2d','c2d',w=1.2,h=0.5,fs=5.6,new=new,edge=e)
        ln([(xh0+0.17,y),(xh0+0.95-0.775,y)],c=ec); ln([(xh0+1.725,y),(xh0+1.975,y)],c=ec); ln([(xh0+3.525,y),(xh0+3.85,y)],c=ec)
    ax.text(xh0+5.35,yc+0.38,'Box',fontsize=5.6,va='center'); ax.text(xh0+5.35,yc-0.38,'Class',fontsize=5.6,va='center',color=VIO)
    ax.plot([xh0+0.17,xh0+0.17],[yc-0.38,yc+0.38],c=ec,lw=0.8)
    ax.text(xh0+6.35,yc,name,rotation=90,ha='center',va='center',fontsize=6.4,color=RED if new else 'k')
    return yc
head(11.2,'H/4 × W/4\nDetectW P2',new=True); head(7.45,'H/8 × W/8\nDetectW P3'); head(3.7,'H/16 × W/16\nDetectW P4'); head(-0.05,'H/32 × W/32\nDetectW P5')
for y,nm,new in [(11.2,'P2/4',True),(7.45,'P3/8',False),(3.7,'P4/16',False),(-0.05,'P5/32',False)]:
    ln([(x4+0.875,y),(xh0+0.17,y)],c=RED if new else 'k'); lab(x4+0.93,y+0.07,nm,c=RED if new else 'k',fs=5.8)
# legend
for i,(e,t) in enumerate([(RED,'T: tiny-object path, stride 4'),(BLUE,'D: DySample'),(VIO,'W: class branch, 64 channels or more, class-weighted loss')]):
    x0=[3.0,7.6,10.9][i]
    ax.add_patch(FancyBboxPatch((x0,-1.3),0.5,0.3,boxstyle='round,pad=0.01',fc='white',ec=e,lw=1.6)); ax.text(x0+0.65,-1.15,t,fontsize=6.0,va='center',color=e)
plt.tight_layout(pad=0.1); plt.savefig(OUT/'arch.pdf',bbox_inches='tight'); plt.savefig(OUT/'arch.png',dpi=150,bbox_inches='tight')
