"""Run from project root after producing the paired series and offshore cases."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json
from matplotlib.collections import LineCollection
coastlines = json.loads(Path(__file__).with_name('coastline.json').read_text())['lines']
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
out = Path(__file__).resolve().parents[1] / 'reports/figures'
out.mkdir(exist_ok=True,parents=True)
keys=['lat','lon']
def plot(data,cols,titles,labels,limits,name,north=False):
    fig,axs=plt.subplots(2 if north else 1,1 if north else len(cols),figsize=(7.4,7.6) if north else (4.45*len(cols),4.6),layout='constrained')
    for ax,c,t,label,lim in zip(axs,cols,titles,labels,limits):
        grid=data[c].unstack().reindex(index=np.arange(5 if north else -31,26,2),columns=np.arange(51,100,2))
        ax.set_facecolor('#d5d7da')
        im=ax.pcolormesh(grid.columns,grid.index,grid.values,shading='nearest',cmap=('RdBu' if north else 'RdBu_r') if lim[0]<0 else 'viridis',vmin=lim[0],vmax=lim[1])
        # Keep full cell values, including mixed land/ocean cells. Draw only the physical coast.
        ax.add_collection(LineCollection(coastlines, colors='#25343d', linewidths=.56 if north else .48,
                                         capstyle='round', joinstyle='round', zorder=3), autolim=False)
        ax.set_xlim(50,100)
        ax.set_ylim(4 if north else -32,26)
        ax.set(aspect='equal',xlabel=r'Longitude ($^\circ$E)',ylabel=r'Latitude ($^\circ$N)',title=t)
        fig.colorbar(im,ax=ax,shrink=.8,pad=.025,label=label,extend='both' if lim[0]<0 else 'max')
        if north: ax.scatter([71,77],[19,7],marker='s',facecolor='none',edgecolor='black',linewidth=1.6,s=75,zorder=4)
    fig.savefig(out/(name+'.pdf'),bbox_inches='tight')
    plt.close(fig)
def check(s,test):
    native=pd.read_csv(f'data/cowclip_phase1/processed/cowclip/cowclip_swh_ACCESS-CM2_CDFAC108_{s}_2015-2025.csv').dropna(subset=['swh'])
    native['t']=native.time.str[:7]
    native['a']=2*np.ceil(native.lat/2)-1
    native['b']=2*np.ceil(native.lon/2)-1
    stats=[]
    for t,g in test.groupby(test.time.str[:7]):
        pts=g[keys].values
        v=g.MLP.values
        n=native[native.t==t].copy()
        ids=pd.MultiIndex.from_frame(n[['a','b']])
        ix=pd.MultiIndex.from_frame(g[keys]).get_indexer(ids)
        n=n.loc[ix>=0].copy()
        ix=ix[ix>=0]
        xy=n[keys].values
        f=LinearNDInterpolator(pts,v)(xy)
        bad=~np.isfinite(f)
        if bad.any(): f[bad]=NearestNDInterpolator(pts,v)(xy[bad])
        def avg(x,pooled):
            if pooled: return np.bincount(ix,x)/np.bincount(ix)
            return pd.Series(np.asarray(x)).groupby([ix,n.lon.values]).mean().groupby(level=0).mean().values
        for pooled in [False,True]:
            base=avg(n.swh,pooled)
            adj=f+(v-avg(f,pooled))[ix]
            delta=avg(n.swh.values+adj,pooled)-(base+v)
            stats.append([s,t,pooled,len(v),max(abs(base-g.model_swh.values)),max(abs(delta)),np.mean((base+v-g.obs_swh.values)**2)])
    return stats
if __name__=='__main__':
    rows=[]
    for s in ['ssp126','ssp585']:
        a=pd.read_csv(f'data/final_swh_processed/paired_swh_{s}_2015-2025.csv')
        b=pd.read_csv(f'results/bias_correction/{s}/final/test_corrections.csv')
        assert len(b)==37560 and len(a)==82632
        a['bias']=a.model_swh-a.obs_swh
        b['raw']=b.model_swh-b.obs_swh
        b['corrected']=b.raw+b.MLP
        z=b.groupby(keys)[['raw','corrected']]
        bias=(-.85,.85)
        plot(a.groupby(keys).mean(numeric_only=True),['obs_swh','model_swh','bias'],['Altimeter','Raw model','Mean bias'],['SWH (m)','SWH (m)','Bias (m)'],[(0,3.5),(0,3.5),bias],'fig01_climatology_'+s)
        plot(z.mean(),['raw','corrected'],['Raw model','MLP'],['Bias (m)']*2,[bias]*2,'fig06_bias_maps_'+s)
        q=b[['raw','corrected']].abs().groupby([b.lat,b.lon]).quantile(.9)
        plot(q,['raw','corrected'],['Raw model','MLP'],['P90 absolute error (m)']*2,[(0,1.35)]*2,'fig10_spatial_p90_'+s)
        rows+=check(s,b)
    df=pd.DataFrame(rows,columns=['scenario','month','pooled','cells','max_input_difference','max_residual','mse'])
    df.to_csv(out.parent / 'grid_check.csv',index=False)
    print(df.groupby(['scenario','pooled']).max(),df.groupby(['scenario','pooled']).mse.mean()**.5)
    print(df.groupby(['scenario','pooled']).max_input_difference.max())
    h=pd.read_csv(out.parent / 'present_wave_exposure.csv').groupby(keys).mean(numeric_only=True)
    print(h.nsmallest(6,'absolute_error_reduction').absolute_error_reduction)
    plot(h,['observed','absolute_error_reduction'],['(a) Observed monsoon mean','(b) Reduction in absolute error after MLP correction'],['SWH (m)','Error reduction (m)'],[(0,3.5),(-.7,.7)],'offshore_wave_exposure',True)
