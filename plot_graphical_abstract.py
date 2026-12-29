"""Optional data plot. Run with Python, NumPy and Matplotlib, passing a new PDF filename.
A 130 mm vector drawing directly from the 49 saved travel stations.
"""
from pathlib import Path
import numpy as np, matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,Normalize
import csv,sys,json
import separation
root=Path(__file__).resolve().parent
def make(dst):
    with (root/'tables/stations.csv').open() as f: raw=list(csv.DictReader(f))
    dim,metrics=separation.calc()
    arrays={}
    audit={}
    for r in 'RP':
        v=dim['base',r]
        a=[b for b in raw if b['rule']==r]
        u,x,c,t=[np.asarray([float(z[k])for z in a]).reshape((49,140))for k in ('travel_um','station_um','line_current_A_per_um','strip_min_K')]
        assert np.all(x==x[0]) and np.all(u==v['x'][:,None])
        assert np.all(np.diff(x[0])==1.5625) and np.all(np.diff(u[:,0])==1.5625)
        np.testing.assert_allclose(c.sum(1)*1.5625,16.9,rtol=0,atol=1e-8)
        np.testing.assert_allclose(np.sum(c*(x<u-51.5625),1)*1.5625,v['rear'],rtol=0,atol=1e-10)
        np.testing.assert_allclose(np.min(np.where(abs(x-u)<9.375,t,np.inf),axis=1),v['T'],rtol=0,atol=1.e-9)
        assert c.min()>=0 and c.max()*1000<=360
        arrays[r]=(x[0],u[:,0],c*1.e3)
        audit[r]={'rear_max_residual_A':float(abs(np.sum(c*(x<u-51.5625),1)*1.5625-v['rear']).max()),'T_max_residual_K':float(abs(np.min(np.where(abs(x-u)<9.375,t,np.inf),axis=1)-v['T']).max()),'end_local_W':float(v['W'][-1]),'end_joint_K':float(v['T'][-1]),'end_rear_A':float(v['rear'][-1]),'samples':int(c.size),'max_supply_residual_A':float(np.max(np.abs(c.sum(1)*1.5625-16.9)))}
    mpl.rcParams.update({'font.sans-serif':['Arial','DejaVu Sans'],'pdf.fonttype':42,'pdf.compression':7,
        'axes.labelsize':7.8,'font.size':7.8,'axes.linewidth':0.53,'xtick.major.size':2.2,'ytick.major.size':2.2,
        'xtick.major.width':.55,'ytick.major.width':.55,'xtick.major.pad':2,'ytick.major.pad':2,
        'xtick.labelsize':7.15,'ytick.labelsize':7.15,'text.color':'#181818','axes.edgecolor':'#181818'})
    red='#B21822';blue='#174E9B';black='#171717'
    wid=130;ht=85.
    fig=plt.figure(figsize=(wid/25.4,ht/25.4),facecolor='white')
    def box(x,y,w,h):return fig.add_axes([x/wid,(ht-y-h)/ht,w/wid,h/ht])
    def label(x,y,s,sz=8.2,col=black,b=False,ha='left'):
        return fig.text(x/wid,1-y/ht,s,ha=ha,va='center',fontsize=sz,fontweight='bold' if b else 'normal',color=col)
    label(1,3.2,'Persistent rear conduction reduces heating at the moving joint',10.95,b=True)
    label(1,8.6,'Sliding-pressure Joule heating of Ti–6Al–4V   ·   16.90 A   ·   800 mm/min   ·   Reference grid',7.75)
    cc=LinearSegmentedColormap.from_list('current',['#ffffff','#c9e1f3','#6095c3','#234e88','#15244a'])
    label(1,15,'Current into plate (A/mm)',7.6,b=True)
    bar=box(36,13.4,23.5,2.5)
    cb=fig.colorbar(mpl.cm.ScalarMappable(norm=Normalize(0,360),cmap=cc),cax=bar,orientation='horizontal',ticks=[0,180,360])
    cb.outline.set_linewidth(.38)
    bar.tick_params(labelsize=7,pad=1,length=1.7)
    label(65,15,'R',8.3,blue,True);label(68.5,15,'Reversible',7.8,black)
    label(91,15,'P',8.3,red,True);label(94.5,15,'Persistent',7.8,black)
    def ticks(a):
        a.set_xticks([20,40,60,80]);a.set_xlim(17.96875,94.53125)
    axes=[]
    for n,r in enumerate('RP'):
        y=[25.5,55.5][n];h=19.7
        col=blue if not n else red
        a=box(11.3,y,48.2,h);axes.append(a)
        x,u,c=arrays[r]
        a.pcolormesh(np.r_[u-.78125,u[-1]+.78125],np.r_[x-.78125,x[-1]+.78125],c.T,cmap=cc,vmin=0,vmax=360,
                shading='flat',rasterized=True,antialiased=False,edgecolors='none')
        ticks(a);a.set_ylim(-62.5,156.25);a.set_yticks([-50,0,50,100,150])
        for shift in [-51.5625,51.5625]:
            a.plot(u,u+shift,color='#111111',lw=.56,dashes=(2.4,2.1))
        label(11.3,y-2.7,('a)  R    Final rear current  '+f'{audit[r]["end_rear_A"]:.2f} A') if not n else ('b)  P    Final rear current  '+f'{audit[r]["end_rear_A"]:.2f} A'),8.0,col,True)
        if n:a.set_xlabel('Electrode travel (µm)',labelpad=1.8)
    fig.text(1.6/wid,1-50.35/ht,'Plate position (µm)',ha='center',va='center',rotation=90,fontsize=7.8)
    for n,(k,ttl,ylim,yticks) in enumerate([('W','c)  Plate Joule power under band (W)',(1.,3.6),[1,2,3]),('T','d)  Minimum joint temperature (K)',(1300,2160),[1400,1600,1800,2000])]):
        y=[25.5,55.5][n]
        a=box(77,y,43.5,19.7);axes.append(a)
        label(66.1,y-2.7,ttl,8.0,black,True)
        a.set_ylim(ylim);a.set_yticks(yticks);ticks(a)
        a.spines[['right','top']].set_visible(False)
        if n:a.set_xlabel('Electrode travel (µm)',labelpad=1.8)
        for r,color,m in [('R',blue,'^'),('P',red,'o')]:
            v=dim['base',r]
            a.plot(v['x'],v[k],color=color,marker=m,lw=1.04,markersize=3,markevery=(0,8),mec=color,mew=.79,mfc='white',ls='-'if r=='R' else (0,(3.4,1.65)))
            z=v[k][-1]
            a.text(97,z,f'{z:.2f}' if k=='W'else f'{z:.0f}',fontsize=7.5,ha='left',va='center',color=color,fontweight='bold')
    fig.savefig(dst,dpi=720,metadata={'Title':'Heat partition in sliding-pressure Joule-heated wire deposition','Creator':'Matplotlib '+mpl.__version__,'CreationDate':None,'ModDate':None})
    plt.close(fig)
    print(json.dumps({'backend':mpl.__version__,'size_mm':[wid,ht],'final_values':audit},indent=1))
if __name__=='__main__':
    if len(sys.argv)!=2: raise SystemExit('Pass a PDF output path.')
    target=Path(sys.argv[1]);assert target.suffix.lower()=='.pdf'
    make(target)

