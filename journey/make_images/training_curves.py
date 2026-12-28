from jf import *
R=[("One instruction","pi05_airpods_manipulation_delta"),("Four stages","pi05_airpods_manipulation_subtasks_delta"),("+ 52 brighter pickup demos","pi05_airpods_v2_delta"),("+ 20 DAgger corrections","pi05_airpods_v2_dagger_delta")]
fig,ax=plt.subplots(1,2,figsize=(14,6.2),sharey=True)
for i,(n,r) in enumerate(R):
    x=list(csv.DictReader(open(hf_hub_download("notmaxxx/"+r,"train_log.csv",revision="main")))); s=np.array([int(q["step"]) for q in x]); tr=np.array([float(q["train_loss"]) for q in x]); v=np.array([(int(q["step"]),float(q["val_loss"])) for q in x if q.get("val_loss")])
    a=ax[i//2]; sm=pd.Series(tr).rolling(200,min_periods=100).mean(); a.plot(s,sm,color=C[i%2],lw=1.5,alpha=.55,ls=(0,(4,2))); a.plot(*v.T,color=C[i%2],lw=2.2,marker="o",ms=4.5,label=n); k=v[:,1].argmin(); a.plot(*v[k],marker="o",ms=11,mfc="none",mec=FG,mew=1.6); print(n,v[k],sm.iloc[-1])
for a,t in zip(ax,("First 63 demos (3 held-out episodes)","More data (6 held-out episodes, a different set each run)")): a.set_title(t,loc="left",fontsize=12.5,pad=8); a.set_ylim(0.01,.06); a.grid(axis="y",color="#333333",lw=.7); a.set_xlabel("training step"); a.set_axisbelow(True); a.legend(frameon=False,fontsize=12,loc="upper right",labelcolor=FG)
ax[0].set_ylabel("loss (lower is better)"); fig.subplots_adjust(.06,.1,.985,.79,.05); title(fig,"After about 2,000 steps, longer training barely helped","Solid: loss on held-out episodes, best point circled. Dashed: loss on the training data. Only the left panel's two lines share a test set.",dy=.065); fig.savefig(O+"06_training_curves.png",dpi=130)
