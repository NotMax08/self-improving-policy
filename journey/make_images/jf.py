import os,glob,json,sys,numpy as np,pandas as pd,av,csv
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from huggingface_hub import hf_hub_download
L=os.path.expanduser("~/.cache/huggingface/lerobot/notmaxxx/"); O=os.path.expanduser("~/self-improving-policy/journey/images/")
BG,FG,MU="#191919","#efefef","#9c9c9c"; C=["#338ced","#e76624","#00a888","#9887ef"]
plt.rcParams.update({"font.family":"DejaVu Sans","figure.facecolor":BG,"savefig.facecolor":BG,"axes.facecolor":BG,"text.color":FG,"axes.labelcolor":MU,"xtick.color":MU,"ytick.color":MU,"axes.edgecolor":"#444444","axes.spines.top":False,"axes.spines.right":False})
def meta(D): return pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(L+D+"/meta/episodes/**/*.parquet",recursive=True))]).set_index("episode_index")
def data(D): return pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(L+D+"/data/**/*.parquet",recursive=True))]).sort_values("index")
def frames(D,ep,cam,ts):
    x=meta(D).loc[ep]; c=f"videos/observation.images.{cam}/"; t0=x[c+"from_timestamp"]
    fs=sorted(glob.glob(f"{L}{D}/videos/observation.images.{cam}/chunk-{int(x[c+'chunk_index']):03d}/file-{int(x[c+'file_index']):03d}.mp4"))
    if not fs: fs=sorted(glob.glob(f"{L}{D}/videos/observation.images.{cam}/**/*.mp4",recursive=True))[:1]
    v=av.open(fs[0]); s=v.streams.video[0]; out=[]
    for t in ts:
        v.seek(int((t0+t)/s.time_base),stream=s)
        for f in v.decode(s):
            if f.time>=t0+t-.017: out.append(f.to_ndarray(format="rgb24")); break
    return out
def title(fig,a,b,y=.965,dy=.05): fig.text(.02,y,a,fontsize=17,weight="bold",va="top"); fig.text(.02,y-dy,b,fontsize=12.5,color=MU,va="top")
def show(ax,im,lab=None): ax.imshow(im); ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]; lab and ax.set_title(lab,fontsize=12,color=FG,loc="left",pad=6)
