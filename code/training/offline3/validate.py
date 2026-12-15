from data import *
from skills import Skill,OPTIONS,flags,feature,Actor
from vision import features
from mc_rl.macros import action_mask,MACRO_INDEX
from mc_rl.features import MEAT_ITEMS
import torch
def main():
    open_training()
    torch.set_num_threads(4)
    g=np.random.default_rng(270819)
    model=Skill(D/"skill.pt","wood")
    x,y,val,rows=dataset()
    v=features(x[val])
    stats={}
    for j,k in enumerate(("log","animal")):
        ray=np.array([rows[i][1]["ray"].get("type") in (("log",) if not j else ("Chicken","Pig","Sheep","Cow","Rabbit")) for i in np.flatnonzero(val)])
        pred=v[:,j,1]>.43
        stats[k]=dict(hit=int(sum(pred&ray)),total=int(sum(ray)),pred=int(sum(pred)),coverage=float((v[:,j,0]>.45).mean()))
    cases=[]
    def case(task,last,name,**kw):
        cases.append((task,last,name,kw))
    case("wood","fell","low",log=1)
    case("wood","low","under",log=2)
    case("wood","under","above",log=2)
    for task in ["craft","tools","torch"]:
        case(task,"above","craft_planks",log=3)
        case(task,"craft_planks","craft_stick",planks=12)
        case(task,"craft_stick","craft_table",planks=10,stick=4)
        case(task,"craft_table","place_table",planks=6,stick=4,crafting_table=1)
    case("tools","place_table","craft_sword",planks=6,stick=4,table_near=1)
    case("tools","craft_sword","craft_pickaxe",planks=4,stick=3,table_near=1,wooden_sword=1)
    case("tools","craft_pickaxe","equip_sword",planks=1,stick=1,table_near=1,wooden_pickaxe=1,wooden_sword=1)
    case("torch","place_table","craft_pickaxe",planks=6,stick=4,table_near=1)
    case("torch","craft_pickaxe","equip_pickaxe",planks=3,stick=2,table_near=1,wooden_pickaxe=1)
    case("torch","equip_pickaxe","dig_down",planks=3,stick=2,table_near=1,wooden_pickaxe=1,hand="wooden_pickaxe")
    case("torch","bore","craft_torch",planks=3,stick=2,coal=1,cobblestone=5,wooden_pickaxe=1,hand="wooden_pickaxe")
    case("torch","craft_torch","place_torch",planks=3,stick=1,torch=4,cobblestone=5,wooden_pickaxe=1,hand="wooden_pickaxe")
    case("eat","touch","equip_meat",meat=1,chicken=1)
    case("eat","equip_meat","run",meat=1,chicken=1,hand="chicken")
    case("eat","run","eat",meat=1,chicken=1,hand="chicken",food=19)
    zero={k:0 for k in "log planks stick crafting_table table_near wooden_pickaxe wooden_sword coal cobblestone torch meat dirt furnace raw_meat".split()}
    with torch.no_grad():
        for task,last,name,kw in cases:
            s={**zero,"hand":"other","ticks":1000,"air":300,"food":20,**kw}
            mask=action_mask(s)
            legal=torch.tensor([bool(k not in MACRO_INDEX or mask[MACRO_INDEX[k]]) for k in OPTIONS])
            samples=[feature(task,f,flags(s),last,0,1,last in ("fell","low"),-89 if last=="above" else 0,g.random()) for f in v[::9,int(task=="eat")]]
            logits=model.actor(torch.tensor(samples,dtype=torch.float32)).masked_fill(~legal,-torch.inf)
            pred=logits.argmax(1)
            stats[task+"_"+name]=round(float((pred==OPTIONS.index(name)).float().mean()),4)
    print(stats)
    write("validation.json",stats)
    check()
if __name__=="__main__":main()
