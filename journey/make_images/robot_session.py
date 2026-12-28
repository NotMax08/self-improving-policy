"""Map of the robot session of 2026-12-28: where the case was, and whether the policy picked it up.
Needs recordings/analysis/ (only on the laptop) and matplotlib (see the notebook)."""
import json,pickle,sys,numpy as np
from pathlib import Path
from scipy.optimize import least_squares
R=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(R/"pi05_finetune"))
from arm_view import ArmView
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
BG,FG,MU,HIT,MISS="#191919","#efefef","#9c9c9c","#338ced","#e76624"
plt.rcParams.update({"font.family":"DejaVu Sans","text.color":FG})
v=ArmView(); A=R/"recordings/analysis"
cm=lambda px: least_squares(lambda q:v.pixels(np.array([q[0],q[1],.01]))-px,[.15,.2]).x*100
lamp=lambda u:465<u[0]<520 and 250<u[1]<312       # the lamp's reflection, taken for the case in 20 demos
demos=[(r[0],cm(r[1])) for r in pickle.load(open(A/"demo_case_positions.pkl","rb")) if r[1] is not None and not lamp(r[1])]
old=np.array([p for e,p in demos if e<115]); new=np.array([p for e,p in demos if e>=115]); mid=np.median(old,0)
tries=[r for r in json.loads((A/"results.json").read_text()) if r["case_xy_cm"]]
print("demos",len(old),len(new),"middle",mid.round(1),"attempts",len(tries))
at=lambda p:(mid[1]-np.asarray(p)[...,1],np.asarray(p)[...,0]-mid[0])      # as the top camera sees it: right, up
fig,ax=plt.subplots(figsize=(12,7.4),facecolor=BG); ax.set_facecolor(BG); fig.subplots_adjust(.07,.09,.98,.80)
ax.axvspan(-3,3,color="#ffffff",alpha=.05,lw=0)
ax.scatter(*at(old),s=34,color="#8a8a8a",lw=0,label=f"Older demos ({len(old)})")
ax.scatter(*at(new),s=34,facecolor="none",edgecolor="#8a8a8a",lw=1.2,label=f"Demos at new positions ({len(new)})")
hit=np.array([r["case_xy_cm"] for r in tries if r["pickup"]]); miss=np.array([r["case_xy_cm"] for r in tries if not r["pickup"]])
ax.scatter(*at(hit),s=190,color=HIT,edgecolor=BG,lw=2,zorder=3,label=f"Picked up ({len(hit)})")
ax.scatter(*at(miss),s=150,marker="X",color=MISS,edgecolor=BG,lw=1.5,zorder=3,label=f"Missed ({len(miss)})")
near=[r for r in tries if abs(r["case_xy_cm"][1]-mid[1])<=3]; far=[r for r in tries if r not in near]
n=lambda q:f"{sum(r['pickup'] for r in q)} of {len(q)}"
ax.set_aspect("equal"); ax.margins(.06); y=ax.get_ylim()[1]
ax.text(0,y+.25,f"within 3 cm: {n(near)}",ha="center",va="bottom",color=FG,fontsize=12)
ax.text(ax.get_xlim()[0],y+.25,f"further to the sides: {n(far)}",ha="left",va="bottom",color=FG,fontsize=12)
ax.set_xlabel("cm left (−) or right (+) of the older demos' middle",color=MU); ax.set_ylabel("cm nearer (−) or farther (+)",color=MU)
ax.tick_params(colors=MU,length=0); ax.grid(color="#2a2a2a",lw=.8); ax.set_axisbelow(True)
for s in ax.spines.values(): s.set_visible(False)
ax.legend(loc="lower left",bbox_to_anchor=(0,1.06),ncol=4,frameon=False,fontsize=11,labelcolor=FG,handletextpad=.4,columnspacing=1.6,borderaxespad=0)
fig.text(.02,.97,"Near the middle it mostly works, to the sides it mostly doesn't",fontsize=17,weight="bold",va="top")
fig.text(.02,.92,"Where the AirPods case was in 23 attempts on the real arms, seen from the top camera",fontsize=12.5,color=MU,va="top")
fig.savefig(R/"journey/images/13_robot_session_map.png",dpi=130,facecolor=BG)
