"""Offline teacher only. Never imported by submission.py."""
from skills import NAMES,OPTIONS,feature,flags
import numpy as np
import random
def label(task,v,f,last,jam,rep,picked,pitch,u):
    l1,l2,l3,p2,p3,p4,p6,p8,stick,table,near,pick,sword,using,held,coal,stone,torch,meat,hungry,hand,water,late=f
    power,center,dx,dy,close=v
    if water:return "pivot" if jam>1 else "roam"
    if task in ("hunt","eat"):
        if task=="eat" and meat:
            if not hand:return "equip_meat"
            if hungry:return "eat"
            return "pivot" if jam or last=="run" and rep>=5 else "run"
        if jam>=3:return "pivot"
        if last=="strike" and (power<.42 or rep>=2):return "touch"
        if last=="touch" and power<.4:return "collect"
        if power>=.39:
            if abs(dx)>.45:return "track"
            if center>=.38 or close>.59:
                if last=="touch" or center>=.53:return "strike"
                return "touch"
            if last=="pursue" and rep>=2:return "touch"
            return "pursue"
        if jam>=2 or abs(pitch)>45 or rep>=6:return "pivot"
        return "roam"
    if task=="torch":
        if torch:return "place_torch"
        if pick:
            if coal and stick and stone:return "craft_torch"
            if not using:return "equip_pickaxe"
            if not stone or last=="dig_down" and rep<3 or last=="bore" and rep>=5:return "dig_down"
            return "bore"
    if task=="tools" and sword and pick and not held:return "equip_sword"
    if task!="wood":
        if near:
            if task=="tools" and not sword and stick and p2:return "craft_sword"
            if task in ("tools","torch") and not pick and stick and p3:return "craft_pickaxe"
        if table:
            if last=="place_table" and rep>=3:return "back"
            return "place_table"
        if l3 or p2 or stick or (task=="craft" and late and l1):
            if l1:return "craft_planks"
            if p2 and not stick:return "craft_stick"
            if p4 and not near:return "craft_table"
    if last=="fell":
        if picked or jam>=1 or close>.6:return "low"
        return "collect"
    if last=="low":return "under"
    if last=="under":return "above"
    if last=="above":
        if rep<4 and (picked or center>.35 or rep<2):return "above"
        return "pivot"
    if jam>=3 or rep>=6:return "pivot"
    if last=="collect" and picked and abs(pitch)<25:return "low"
    if power>.47 or center>.43:
        if center>.43 and (close>.42 or jam or last=="align" or abs(pitch)>20):return "fell"
        if last=="align" and rep>=2:
            if center>.28:return "fell"
            return "pivot" if jam else "advance"
        if abs(dx)>.39 or jam or close>.61:return "align"
        return "advance"
    if jam>=2 or abs(pitch)>42:return "pivot"
    return "roam"
# Inventory examples from legitimate intermediate crafting states. No world interaction.
def synthetic(n,seed):
    g=random.Random(seed);rand=g.random;choose=g.choice
    xs=[];ys=[]
    for i in range(n):
        task=choose(NAMES)
        animal=task in ("hunt","eat")
        last=choose(("roam","pursue","strike","touch","track","run","pivot","collect","") if animal else
                 ("roam","align","advance","fell","collect","under","above","low","advance","roam","pivot",""))
        rep=choose([1,1,1,1,2,2,3,4,5,6])
        jam=choose([0,0,0,0,0,1,2,3])
        picked=last in ("fell","above","low","collect","under") and rand()<.55
        pitch=choose([0,0,0,5,15,rand()*95-45]) if last!="above" else -89
        log=choose([0,0,0,1,2]) if not animal else 0
        pl=stick=table=near=pick=sword=using=held=coal=stone=torch=meat=hand=0
        hungry=rand()<.5;late=rand()<.45;water=rand()<.025
        if task=="eat" and rand()<.54:
            meat=1;hand=rand()<.65
            if hand:last=choose(["equip_meat","run","run","pivot","eat"])
        if task in ("tools","craft","torch") and rand()<.58:
            step=g.randrange({"craft":6,"tools":9,"torch":14}[task])
            log=max(0,3-step)
            if step<4:pl=4*step
            else:
                stick=1;pl=10 if step==4 else 6
                table=step==5
                near=step>=6
                if task=="tools":
                    sword=step>=7;pick=step>=8
                    pl-=2*sword+3*pick
                if task=="torch":
                    pick=step>=7;pl-=3*pick
                    using=step>=8;stone=step>=9;coal=step==12;torch=step==13
            last=choose(("above","fell","low","collect","advance")) if step==0 else (
                "craft_planks" if step<=3 else "craft_stick" if step==4 else choose(("craft_table","place_table","back")) if step==5 else
                "place_table" if step==6 else ("craft_sword" if step==7 else "craft_pickaxe") if task=="tools" else
                "craft_pickaxe" if step==7 else choose(["equip_pickaxe","dig_down","bore","craft_torch"]))
        f=[log>=k for k in (1,2,3)]+[pl>=k for k in (2,3,4,6,8)]+[
            stick,table,near,pick,sword,using,held,coal,stone,torch,meat,hungry,hand,water,late]
        power=choose([rand(),rand()**3,1-rand()**3])
        center=choose([rand()*power,0,power])
        dx,dy=rand()*1.8-.9,rand()*1.8-.9
        if center>.4:dx*=.21;dy*=.34
        v=[power,center,dx,dy,choose([rand(),0,1])]
        args=(task,v,f,last,jam,rep,picked,pitch,rand())
        xs.append(feature(*args));ys.append(OPTIONS.index(label(*args)))
    return np.array(xs,np.float32),np.array(ys)
def actual(records,signals,idx):
    xs=[];ys=[];sources=[];last="";rep=jam=0
    for i in idx:
        seed,r=records[i]
        s=r["state"]
        task={451:["wood","craft","tools"][seed%3],452:"eat",453:"torch"}[seed//100]
        if not r["t"]:last="";rep=jam=0;prev=s
        v=signals[i,int(task=="eat")]
        if last in ("advance","pursue","touch","collect","roam","under","run"):
            jam=jam+1 if np.hypot(s["x"]-prev["x"],s["z"]-prev["z"])<.27 else 0
        if last=="pivot":jam=0
        args=(task,v,flags(s),last,jam,rep,s["log"]>prev["log"],s["pitch"],.5)
        a=r["action"];target=label(*args)
        src="relabel"
        if a in ("equip_meat","eat","craft_torch","place_torch","equip_pickaxe","equip_sword","craft_pickaxe","place_table","craft_table","craft_planks","craft_stick") or a=="craft_sword" and task=="tools":
            target=a;src="teacher"
        elif a=="attack" and task=="eat":target="strike";src="teacher"
        elif a=="chop" and r["ray"].get("type")=="log" and not s["wooden_pickaxe"]:target="fell";src="teacher"
        xs.append(feature(*args));ys.append(OPTIONS.index(target));sources.append(src)
        rep=rep+1 if last==target else 1;last=target;prev=s
    return np.array(xs,np.float32),np.array(ys),np.array(sources)
