import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams['font.family']='serif'
plt.rcParams['font.serif']=['Times New Roman','Liberation Serif','DejaVu Serif']
INK='#1f2937'; BLUE=INK; GR='#f3f4f6'; LB=GR

def box(ax,x,y,w,h,t,fc=GR,ec=INK,fs=9,bold=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.02,rounding_size=0.08',fc=fc,ec=ec,lw=2.2 if bold else 1.2))
    ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs,color=INK,fontweight='bold' if bold else 'normal',linespacing=1.25)
def arr(ax,a,b,ls='-',c=INK):
    ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='-|>',color=c,lw=1.3,ls=ls,shrinkA=0,shrinkB=0))

# Fig 1
f,ax=plt.subplots(figsize=(7.2,3.7)); ax.set_xlim(0,12); ax.set_ylim(0,6.2); ax.axis('off')
xs=[0.1,2.5,4.9,7.3,9.7]; w=2.0; y=4.0; h=1.5
labs=['Network\npackets','Stage 1\nMalicious packet\nclassifier','Stage 2\nAnomaly detector\n(autoencoder)','Stage 3\nNovelty detector\n(autoencoder)','Human analyst\n(levels 1 and 2)\nlabels packets']
for x,t in zip(xs,labs): box(ax,x,y,w,h,t,fs=8)
for i in range(4): arr(ax,(xs[i]+w+0.03,y+h/2),(xs[i+1]-0.03,y+h/2))
y2=0.6
box(ax,9.0,y2,2.8,1.5,'Labelled buffers\nB$_{benign}$, B$_{attack}$, B$_{adv}$')
box(ax,5.4,y2,2.9,1.5,'Draw h samples\nfrom each buffer\n(proposed study)',fc=LB,ec=BLUE,bold=True)
box(ax,0.8,y2,3.8,1.5,'One-shot hybrid retraining\nof the DNNs (add layer,\nunfreeze neurons)',fs=8.5)
arr(ax,(10.7,y),(10.4,y2+1.5+0.03))
arr(ax,(9.0-0.03,y2+0.75),(8.3+0.03,y2+0.75))
arr(ax,(5.4-0.03,y2+0.75),(4.6+0.03,y2+0.75))
arr(ax,(2.7,y2+1.5+0.03),(3.5,y-0.03),ls='--',c=BLUE)
ax.text(2.4,3.05,'updated models',fontsize=8,color=BLUE,ha='right',va='center')
ax.text(7.2,2.95,'Evaluation after each retraining:\nin-distribution, OOD, zero-day',fontsize=8.5,ha='center',color=INK,style='italic')
f.savefig('fig/fig1.png',dpi=250,bbox_inches='tight',facecolor='white'); plt.close(f)

# Fig 2
f,ax=plt.subplots(figsize=(7.2,5.3)); ax.set_xlim(0,12); ax.set_ylim(0,9.6); ax.axis('off')
def col(x0,title,steps,fills):
    ax.text(x0+2.6,9.25,title,ha='center',fontsize=10,fontweight='bold',color=INK)
    n=len(steps); hh=0.95; gap=0.32; top=8.7
    for i,(s,fc) in enumerate(zip(steps,fills)):
        yy=top-i*(hh+gap)-hh
        box(ax,x0,yy,5.2,hh,s,fc=fc,ec=BLUE if fc==LB else INK,fs=8.3)
        if i<n-1: arr(ax,(x0+2.6,yy-0.02),(x0+2.6,yy-gap+0.02))
s1=['Input: sample-size list H,\nrepeats R, buffers, test sets','For each h in H','Repeat r = 1 to R:\ndraw h samples from each buffer','Retrain with the hybrid update\n(start from the same base models)','Test on in-distribution,\nOOD and zero-day sets','Record accuracy, trainable\nparameters, retraining time','Average over R repeats\nOutput: results table']
col(0.2,'Algorithm 1: sample-size study',s1,[GR,GR,LB,LB,GR,GR,GR])
s2=['Input: averaged results, tolerance ε','Take accuracy at the largest h','Find the smallest h whose accuracy\nis within ε of the largest-h accuracy','Check that in-distribution\naccuracy has not decreased','Compare h with the fixed\n20% / 25% shares','Output: selected size h*']
col(6.6,'Algorithm 2: choosing the sample size',s2,[GR,GR,LB,GR,GR,GR])
f.savefig('fig/fig2.png',dpi=250,bbox_inches='tight',facecolor='white'); plt.close(f)

# Fig 3 placeholder
f,ax=plt.subplots(figsize=(6.2,3.0))
ax.set_xlabel('Retraining sample size h (per buffer)'); ax.set_ylabel('Detection accuracy (%)')
ax.set_xticks([]); ax.set_yticks([])
for s in ax.spines.values(): s.set_color('#9ca3af')
ax.text(0.5,0.5,'[Placeholder: replace with measured accuracy versus h\nfor the four test sets after the experiments are run]',ha='center',va='center',transform=ax.transAxes,fontsize=10,color='#6b7280')
f.savefig('fig/fig3.png',dpi=250,bbox_inches='tight',facecolor='white'); plt.close(f)
