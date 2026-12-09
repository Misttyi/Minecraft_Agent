"""Export one case as an offline scrubber, including the actual prefix and all subsequent decision frames."""

import argparse, json
from pathlib import Path
import numpy as np
from .blind_review import image
from .coverage import HERE, MACROS


def export(case, destination):
    with np.load(HERE / "trials" / (case + ".npz")) as f:
        rec = json.loads(str(f["record"]))
        ims = f["pov"]
        acts = rec["actions"]
        states = rec["states"]
        start = max(0, (rec["trigger"] or 0) - 8)
        rows = []
        for i in range(start, len(states)):
            v = states[i]
            a = acts[i] if i < len(acts) else None
            rows.append(
                dict(
                    row=i,
                    pic=image(ims[i]),
                    tick=v["t"],
                    inventory=v["inv"],
                    air=v["air"],
                    feet=v["foot"],
                    ground=v["ground"],
                    ray=v["ray"],
                    pose=v["pose"],
                    actual=MACROS[a["actual"]] if a else None,
                    teacher=MACROS[a["q"]] if a else None,
                    source=a["source"] if a else "end",
                )
            )
    html = """<!doctype html><meta charset=utf-8><title>采木配对逐步回放</title><style>body{max-width:700px;margin:3em auto;font:16px system-ui}img{width:280px;image-rendering:pixelated}input{width:90%}</style><h2>CASE</h2><p>当前画面在动作之前。右移一格查看结果。</p><img><pre></pre><input type=range min=0 value=0><button onclick="go(-1)">上一步</button><button onclick="go(1)">下一步</button><script>let a=PAYLOAD,i=document.querySelector('input');i.max=a.length-1;function show(){let {pic,...r}=a[+i.value];document.querySelector('img').src=pic;document.querySelector('pre').textContent=JSON.stringify(r,null,1)}function go(n){i.value=+i.value+n;show()}i.oninput=show;show()</script>"""
    Path(destination).write_text(
        html.replace("CASE", case).replace("PAYLOAD", json.dumps(rows)), encoding="utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("case")
    p.add_argument("destination")
    a = p.parse_args()
    export(a.case, a.destination)
