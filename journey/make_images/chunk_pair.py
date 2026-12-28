"""chunk_pair.py OUT.gif: two recorded attempts side by side with their action chunks, up to the moment each gripper closes."""
import subprocess,sys,cv2,numpy as np
from pathlib import Path
R=Path(__file__).resolve().parents[2]/"recordings/20261228-182454"
pair=[("attempt_06",8.2,"Picked up: the options agree on the case"),("attempt_09",7.1,"Missed: the options agree on the wrong spot")]
def frames(name,close,text):
    v=cv2.VideoCapture(str(R/name/"overlay.mp4")); out=[]; i=0; a,b=int((close-3.6)*30),int((close+.3)*30)
    while i<=b:
        ok,f=v.read()
        if not ok: break
        if i>=a and (i-a)%4==0:
            f=cv2.resize(f[150:640,60:713],(440,330),interpolation=cv2.INTER_AREA)
            for col,w in (((0,0,0),4),((255,255,255),1)): cv2.putText(f,text,(10,318),cv2.FONT_HERSHEY_SIMPLEX,.52,col,w,cv2.LINE_AA)
            out.append(f)
        i+=1
    return out+[out[-1]]*8
A,B=(frames(*p) for p in pair); n=min(len(A),len(B)); gap=np.full((330,8,3),255,np.uint8)
p=subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","bgr24","-s","888x330","-r","5","-i","-","-vf",
  "split[a][b];[a]palettegen=max_colors=96:stats_mode=diff[p];[b][p]paletteuse=dither=none:diff_mode=rectangle",sys.argv[1]],stdin=subprocess.PIPE)
for a,b in zip(A[:n],B[:n]): p.stdin.write(np.hstack([a,gap,b]).tobytes())
p.stdin.close(); p.wait(); print(n,"frames",round(Path(sys.argv[1]).stat().st_size/1e6,1),"MB")
