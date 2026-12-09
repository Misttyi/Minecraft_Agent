"""Build a two-pass reviewer worksheet using only standard observations before the queried action."""

import base64, json, io, random
import numpy as np
from PIL import Image
from mc_rl.macros import MACROS
from .coverage import HERE, ROOT, BASE

# ID, row, contrast, teacher-side explanation (historical evidence; internal target was not logged).
SPECS = [
    (
        "3955_offset",
        28,
        "木 A",
        "当前准星仍命中 2.9 格的原木，前一宏动作在砍同一块，下一步继续砍。",
        "近期历史有帮助",
    ),
    (
        "3955_offset",
        21,
        "木 A",
        "起点两次挥击命中高草，接手后重新找树。具体左转方向可能依赖网格。",
        "近期历史有帮助",
    ),
    ("3958_obstacle", 5, "木 B", "近处白桦仍被瞄准，接续上一拍采集。", "当前观察足够"),
    ("3958_obstacle", 3, "木 B", "连续两次击中泥土且木未增，随后重新调整朝向。", "近期历史有帮助"),
    (
        "3924_dusk",
        433,
        "时段 A",
        "同一局近似库存，白天继续活动；路径转向本身可能有多种选择。",
        "多种动作都合理",
    ),
    ("3924_dusk", 1278, "时段 A", "已经跨过阈值且朝向地面，随后第一次实际下挖。", "当前观察足够"),
    ("3142", 415, "时段 B", "白天活动对照，可从标准时间检查。", "当前观察足够"),
    (
        "3142",
        916,
        "时段 B",
        "到达 10800 刻，老师要找安全站位；仅凭一次转向不能区分寻找站位与之前的移动。",
        "证据不足",
    ),
    (
        "3142",
        941,
        "深度",
        "处于井口以下两格，仍需继续下挖；相对出生高度不必然等于井口深度。",
        "近期历史有帮助",
    ),
    ("3142", 942, "深度", "抵达三格，应停止继续深挖，尝试封顶；第一次封顶不一定成功。", "近期历史有帮助"),
    (
        "3958_obstacle",
        67,
        "材料",
        "8 板、3 原木时继续补木，配方能做与全天老师是否现在做是不同条件。",
        "当前观察足够",
    ),
    ("3958_obstacle", 69, "材料", "8 板、4 原木时可动用一根合成木板。", "当前观察足够"),
]


def image(a):
    b = io.BytesIO()
    Image.fromarray(a).save(b, format="PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def build():
    specs = SPECS.copy()
    random.Random(913).shuffle(specs)
    public = []
    answers = []
    for j, (name, i, group, why, rating) in enumerate(specs):
        p = next(
            iter(BASE.glob(f"*/raw/survive_day_{name}.npz")),
            ROOT / f"runs/demo/route3_fresh/survive_day_{name}.npz",
        )
        with np.load(p) as f:
            vec = f["vec"]
            mask = f["mask"]
            pov = f["pov"]
            acts = f["labels"]
            if "trace" in f:
                t = json.loads(str(f["trace"]))
            else:
                with np.load(BASE / "replays" / p.name) as q:
                    t = json.loads(str(q["meta"]))["trace"]
        frames = []
        for k in range(max(0, i - 8), i + 1):
            frames.append(
                dict(
                    pov=image(pov[k]),
                    vec=vec[k].round(5).tolist(),
                    mask=mask[k].tolist(),
                    ticks=int(t[k]["ticks"]),
                    logs=int(t[k]["log"]),
                    boards=int(t[k]["planks"]),
                    pitch=round(t[k]["pitch"]),
                    dy=t[k].get("dy"),
                    stuck=round(float(vec[k, 15]) * 8, 2),
                    action=MACROS[acts[k]] if k < i else None,
                )
            )
        ident = f"Q{j+1:02}"
        public.append(dict(id=ident, frames=frames))
        answers.append(
            dict(
                id=ident,
                pair=group,
                source=p.relative_to(ROOT).as_posix(),
                row=i,
                tick=int(t[i]["ticks"]),
                action=MACROS[acts[i]],
                ray=t[i].get("sight", t[i].get("ray")),
                reason=why,
                preliminary=rating,
                after={k: t[i + 1].get(k) for k in ("ticks", "log", "shaft", "overhead", "dirt")},
            )
        )
    (HERE / "answers.jsonl").write_text(
        "".join(json.dumps(a, ensure_ascii=False) + "\n" for a in answers), encoding="utf8"
    )
    page = """<!doctype html><meta charset=utf-8><title>采木与黄昏双轮盲看</title><style>body{max-width:900px;margin:2rem auto;color:#18312e;font:16px system-ui}img{width:128px;image-rendering:pixelated}section{display:inline-block;vertical-align:top;padding:7px;width:148px}button,input{padding:8px;margin:6px}pre{white-space:pre-wrap}</style><h1>采木与黄昏双轮盲看</h1><p>先独立填写当前观察能解释的高层行为，再看前八个实际动作与观察。最后导出结果，对照同目录 answers.jsonl。左右两条安全路线都合理时请写明。页面只在本浏览器保存答案。</p><h2 id=title></h2><main></main><p><input id=a placeholder="单帧判断与依据"><button onclick="save(1)">锁定并查看历史</button></p><p><input id=b placeholder="看过历史后的判断"><button onclick="save(2)">保存并进入下一题</button></p><button onclick="exportFile()">导出判断</button><script>
const questions=DATA,key='wood-audit-913-v1',ans=JSON.parse(localStorage.getItem(key)||'{}');let ix=questions.findIndex(v=>!ans[v.id]?.second);if(ix<0)ix=questions.length;
function show(){if(ix>=questions.length){document.querySelector('main').textContent='已完成，请导出判断。';return}let q=questions[ix],saved=ans[q.id]||{},rows=saved.first?q.frames:q.frames.slice(-1);document.querySelector('#title').textContent=q.id;document.querySelector('#a').value=saved.first||'';document.querySelector('#a').disabled=!!saved.first;document.querySelector('#b').value='';document.querySelector('#b').disabled=!saved.first;document.querySelector('main').innerHTML=rows.map(f=>'<section><img src="'+f.pov+'"><p>刻 '+f.ticks+' · 原木 '+f.logs+' · 板 '+f.boards+' · 俯仰 '+f.pitch+' · stuck '+f.stuck+'</p><p>'+ (f.action||'待判断')+'</p><details><summary>标准向量和掩码</summary><pre>'+JSON.stringify([f.vec,f.mask])+'</pre></details></section>').join('')}
function save(n){if(ix>=questions.length)return;let id=questions[ix].id,r=ans[id]||{};if(n===1&&!r.first){let s=document.querySelector('#a').value.trim();if(!s)return;r.first=s}else if(n===2&&r.first){let s=document.querySelector('#b').value.trim();if(!s)return;r.second=s;ix++}ans[id]=r;localStorage.setItem(key,JSON.stringify(ans));show()}
function exportFile(){let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(ans,null,2)]));a.download='agent3_blind_responses.json';a.click()}show()</script>"""
    (HERE / "blind.html").write_text(page.replace("DATA", json.dumps(public)), encoding="utf8")


if __name__ == "__main__":
    build()
