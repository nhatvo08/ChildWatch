"""Two-window decision support. No model state is a human label."""
from dataclasses import dataclass,field
from functools import cache
import numpy as np
import torch

from src.perception.dyad import body,tensor
from src.temporal.fusion import fuse_scores,joint_visibility
from src.temporal.train import load_model

network = cache(load_model)


@torch.inference_mode()
def score(x,model=None):
    model = network() if model is None else model
    arg = torch.from_numpy(x[None]).to(next(model.parameters()).device)
    return float(model(arg).softmax(1)[0,1])


def aftermath(d,t,channel="K"):
    rows = [(s,j) for s,j in d.history if s >= t-1.5-1e-6]
    if not rows or t-rows[0][0] < 1.25 or any(b[0]-a[0]>.35 for a,b in zip(rows,rows[1:])):
        return False,False
    joints = np.stack([j for _,j in rows])
    centers,heights = body(joints)
    scale = np.maximum(np.median(heights,axis=0),5)
    velocity = (centers[-1]-centers[0])/scale[:,None]
    speed = np.linalg.norm(velocity,axis=1)
    cosine = np.dot(*velocity)/max(.0001,np.prod(speed))
    walking = min(speed)>.35 and cosine>.7
    separation = np.linalg.norm(centers[:,0]-centers[:,1],axis=1)/scale.mean()
    # Two stationary people staying well separated after a brief K-channel flick.
    still_distant = (channel=="K" and not d.surrounded
                     and float(speed.max())<.20 and float(separation.min())>1.4)
    half = len(centers)//2
    early = np.linalg.norm(centers[half]-centers[0],axis=1)/scale
    late = np.linalg.norm(centers[-1]-centers[half],axis=1)/scale
    chase = (early.argmax()!=late.argmax() and min(early.max(),late.max())>.5
             and separation[-1]-separation.min()>.7)
    asymmetric = max(speed)>.6 and max(speed)>2*min(speed)
    # Both wrists remain close to the head, with visible pose landmarks.
    close = np.linalg.norm(joints[:,:,9:11,:2]-joints[:,:,:1,:2],axis=3) < .65*scale[None,:,None]
    seen = (joints[:,:,9:11,2]>.45) & (joints[:,:,:1,2]>.45)
    guarded = ((close&seen).all(2).mean(0)>.45).any()
    return bool(walking or chase or still_distant),bool(d.surrounded or asymmetric or guarded)


@dataclass
class Observation:
    key: tuple
    start: float
    channel: str
    stage: str = "OBSERVING"
    scores: list = field(default_factory=list)
    features: object = None
    next_at: float = 1.
    last: float = 0.
    interrupted: bool = False
    missing_pair: bool = False
    scores_2a: list = field(default_factory=list)
    scores_2b: list = field(default_factory=list)


class Monitor:
    def __init__(self,predict=score,threshold=.5,*,tier2b=None,alpha=.5):
        self.states,self.cooldown = {},{}
        self.predict,self.threshold = predict,threshold
        self.tier2b,self.alpha = tier2b,alpha
        self.last = None
        self.impacts = {}

    def finish(self):
        partial = []
        for state in self.states.values():
            if state.stage=="YELLOW_WATCH":
                state.stage = "YELLOW_LOG"
                state.interrupted = True
                state.features = None
                partial.append(state)
        self.states.clear()
        return partial

    def tick(self,t,ranked,*,roi_buffer=None):
        if self.last is not None and (t<=self.last or t-self.last>1):
            self.states.clear()
            self.cooldown.clear()
            self.impacts.clear()
        self.last = t
        current = {d.key:d for d in ranked}
        self.cooldown = {k:v for k,v in self.cooldown.items() if v>t}
        self.impacts = {k:at for k,at in self.impacts.items() if t-at<=.5}
        for d in ranked:
            if d.trigger=="K" and d.crowded:
                # Suppress isolated joint jitter and require reliable history in crowds.
                previous = self.impacts.get(d.key)
                self.impacts[d.key] = t
                if len(d.history)<6 or (previous is None and d.impulse<5):
                    continue
            if d.trigger and d.key not in self.states and d.key not in self.cooldown:
                self.states[d.key] = Observation(d.key,t,d.trigger,last=t)
        done = []
        for key,s in list(self.states.items()):
            d = current.get(key)
            age = t-s.start
            if t-s.last>.35:
                s.interrupted = True
            if d:
                s.last = t
            if age+1e-6 < s.next_at:
                continue
            final = age+1e-6 >= 2.5
            value = None
            val_2a = None
            val_2b = None
            if d and len(d.history)>=6:
                x = tensor(d.history)
                val_2a = self.predict(x)
                if not np.isfinite(val_2a):
                    raise ValueError("Điểm bất thường")
                if self.tier2b is not None and roi_buffer is not None:
                    val_2b = self.tier2b.score_pair(roi_buffer,key,t)
                value = fuse_scores(val_2a,val_2b,self.alpha,
                                    visibility=joint_visibility(x))
                if value>=self.threshold and s.features is None:
                    s.features = x
            s.scores_2a.append(val_2a)
            s.scores_2b.append(val_2b)
            s.scores.append(value)
            s.next_at += .5
            if not final:
                if value is not None and value>=self.threshold:
                    s.stage = "YELLOW_WATCH"
                continue
            high = lambda v:v is not None and v>=self.threshold
            veto,evidence = aftermath(d,t,s.channel) if d else (False,False)
            scored = [v for v in s.scores if v is not None]
            high_count = sum(high(v) for v in scored)
            consistent = high_count>=2 or (len(scored)==1 and high_count==1)
            if veto:
                s.stage = "PLAY_VETOED"
            elif (high(s.scores[0]) and high(value) and len(s.scores)==4 and evidence
                  and not s.interrupted and age<=2.8):
                s.stage = "RED_CONFIRMED"
            elif consistent:
                s.stage = "YELLOW_LOG"
            else:
                s.stage = "NORMAL"
            if s.interrupted:
                s.features = None
            done.append(s)
            del self.states[key]
            # An interrupted or inconclusive track should not mask a new impact.
            self.cooldown[key] = t+(.5 if s.stage in ("NORMAL","YELLOW_LOG") else 3.)
        return done
