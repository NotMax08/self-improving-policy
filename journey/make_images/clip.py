"""clip.py ATTEMPT OUT.gif T0 T1 [SPEED] [overlay] ["8.5:first caption" "14:second caption" ...]
A small GIF of a recorded attempt: top camera + right wrist, or overlay.mp4. Each caption shows until its time."""
import subprocess,sys,cv2,numpy as np
from pathlib import Path
a=sys.argv[1:]; over="overlay" in a; a=[x for x in a if x!="overlay"]
caps=[x.split(":",1) for x in a if ":" in x]; a=[x for x in a if ":" not in x]
d,out,t0,t1=Path(a[0]),a[1],float(a[2]),float(a[3]); speed=float(a[4]) if len(a)>4 else 2
src=[cv2.VideoCapture(str(d/f"{n}.mp4")) for n in (["overlay"] if over else ["top","right_wrist"])]
fps,W=8,720; step=30*speed/fps; H=406 if over else 326
p=subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","bgr24","-s",f"{W}x{H}","-r",str(fps),"-i","-","-vf",
  "split[a][b];[a]palettegen=max_colors=64:stats_mode=diff[p];[b][p]paletteuse=dither=none:diff_mode=rectangle",out],stdin=subprocess.PIPE)
i,nxt=0,t0*30
while True:
    f=[s.read() for s in src]
    if not all(ok for ok,_ in f) or i>t1*30: break
    if i>=nxt:
        nxt+=step
        im=cv2.resize(f[0][1],(W,H),interpolation=cv2.INTER_AREA) if over else np.hstack([cv2.resize(x,(w,H),interpolation=cv2.INTER_AREA) for (_,x),w in zip(f,(436,284))])
        c=next((c for t,c in caps if i/30<float(t)),None)
        for text,at,s in ((c,(12,H-14),.62),(f"{speed:g}x",(W-44,H-14),.5)):
            if text:
                for col,w in (((0,0,0),4),((255,255,255),1)): cv2.putText(im,text,at,cv2.FONT_HERSHEY_SIMPLEX,s,col,w,cv2.LINE_AA)
        p.stdin.write(im.tobytes())
    i+=1
p.stdin.close(); p.wait(); print(out,round(Path(out).stat().st_size/1e6,1),"MB")
