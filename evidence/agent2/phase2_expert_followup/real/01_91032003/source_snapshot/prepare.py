import hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent
OLD=H.with_name('phase2_expert_repair')
def main():
    reg=dict(status='confirmed_by_user_task_and_budget_waiver',
        user_instruction='为什么补采后还是0条合格数据？请明确说明现在到底卡在哪里，怎样才能解决原木拾取和目标辨认问题，哪些能在本轮范围内继续修复，不要只停在报告上。',
        budget_override='Prior user instruction waiving project remaining balance still applies; no reset of earlier expenditure.',
        prior_published_commit='7bfe0b7087e044d23e349c0c041baa442f773cbe',
        prior_spend=json.loads((OLD/'budget_closeout.json').read_text()),
        entrypoint='evidence.agent2.phase2_expert_followup.runtime',
        batch_limits=dict(starts=2,macros=1200,wall_seconds=1800,concurrency=1),seeds=[91032003],
        purpose='Validate calibrated visible-tree correction and bounded typed-log pickup; stop on first inventory gain or abstention, at most 48 expert macros.',
        training_gate='Only first takeover row is a real student candidate; actual policy input, visible pixel ROI, legal action and actual effect all required. Every continuation is diagnostic only.',
        student='CBC1.1+M1.2 unchanged',frozen_dependencies='../phase2_expert_repair/runtime_snapshot',
        camera=dict(options_fov=1.5,vertical_fov_degrees=130,bobView=False,source='camera_source.txt'),
        source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in H.glob('*.py')})
    (H/'registration.json').write_text(json.dumps(reg,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
if __name__=='__main__':main()
