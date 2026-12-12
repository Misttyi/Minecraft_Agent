"""Export explicitly reviewed student boundary rows with source separation."""
import hashlib,json
from pathlib import Path
import numpy as np
from .review import rows
from mc_rl.macros import MACRO_INDEX
H=Path(__file__).resolve().parent
def main():
    decisions=json.loads((H/'admission_review.json').read_text(encoding='utf8'))
    vocab=json.loads((H.with_name('phase2_expert_repair')/'runtime_snapshot/runs/bc/phase1_1_bc/condition_map.json').read_text())
    out=H/'targeted_data';out.mkdir(exist_ok=True);manifest=[]
    for d in decisions['accepted_boundaries']:
        f=H/d['folder'];r=rows(f/'completed.jsonl.gz');x=r[d['index']]
        assert x['actual_policy_input'] and x['failure'] and x['query']['roi']
        assert not any(y['source']=='expert' for y in r[:d['index']])
        assert not x.get('interrupted') and x['tick_after']>x['tick_before']
        with np.load(f/'pre.npz') as z:a={k:z[k][d['index']] for k in ('pov','vec','mask')}
        assert a['mask'][MACRO_INDEX[x['action']]]
        assert hashlib.sha256(a['pov'].tobytes()+a['vec'].tobytes()).hexdigest()==x['pre_sha256']
        cid=vocab['conditions'][x['condition']]['id'];name=d['id']+'.npz'
        np.savez_compressed(out/name,pov=a['pov'][None],vec=a['vec'][None],mask=a['mask'][None],
            action=np.array([MACRO_INDEX[x['action']]],np.int64),condition_id=np.array([cid],np.int64),
            student_action=np.array([MACRO_INDEX[x['student_action']]],np.int64))
        manifest.append(dict(d,condition=x['condition'],condition_id=cid,action=x['action'],
            original_student_action=x['student_action'],tick=x['tick_before'],pre_sha256=x['pre_sha256'],
            dataset=name,dataset_sha256=hashlib.sha256((out/name).read_bytes()).hexdigest(),
            source_registration_sha256=hashlib.sha256((f/'registration.json').read_bytes()).hexdigest()))
    result=dict(schema='agent2.phase2.completion.v1',count=len(manifest),rows=manifest,
        natural_corrections=sum(x['origin']=='natural_student_rollin' for x in manifest),
        controlled_student_corrections=sum(x['origin']=='controlled_real_student' for x in manifest),
        training_updates=0,automatic_training_admission=False,
        prior_tree_row='../phase2_expert_followup/targeted_data/manifest.json',
        isolation='Controlled recipe family92022001 is capability evidence, not independent held-out generalization evaluation. Do not silently mix it into natural-rollin data.',
        continuation='Only the first actual student boundary is exported. All subsequent expert actions remain raw diagnostics.')
    (out/'manifest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps(dict(count=result['count'],natural=result['natural_corrections'],controlled=result['controlled_student_corrections'])))
if __name__=='__main__':main()
