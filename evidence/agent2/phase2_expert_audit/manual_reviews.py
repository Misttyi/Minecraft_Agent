"""Persist the human/model visual review of native-pixel contact sheets.
No historical labels or raw records are overwritten.
"""
import json
from .audit_history import H,write

def run():
    rows=json.loads((H/'dagger27_checks.json').read_text())
    descriptions=[
        'Tree trunks visible among foliage, but selected target and post-action pixels/geometry absent.',
        'Multiple trunks and uneven grassy slope visible; selected target and verified angular progress absent.',
        'Stone gully and dirt banks dominate; no identifiable intended trunk in this pre-frame.',
        'Forward view along narrow stone gully; foliage opening is not a verified trunk target.',
        'Dirt wall fills view; navigation intent, no identified visible trunk target.',
        'Stone gully/dirt wall with foliage above; navigation intent, no verified trunk target.',
        'Forward along stone gully with low overhang; no trunk target established.',
        'Trunk on upper bank visible, but intended target not archived and intent is navigation.',
        'Trunks above dirt bank visible; intended target not archived and intent is navigation.',
        'Dirt/stone banks dominate; no identifiable intended trunk.',
        'Dirt and stone gully; selected trunk not identifiable.',
        'Several trunks visible, but the selected +63.4 degree target cannot be uniquely matched to a visible trunk.',
        'Trees in view do not establish selected target: target center is behind the camera at -131.8 degrees.',
        'Grass, leaf canopy and sky; selected +64.3 degree trunk is not identifiable.',
        'Dirt slope and dense leaves occlude a reliable identification of the selected trunk.',
        'Dirt/foliage dominate; selected target center is behind camera at +121.3 degrees.',
        'Leaf blocks and grass; selected -49.2 degree trunk cannot be uniquely identified.',
        'Visible distant trunks are not selected target: selected center behind at +104.9 degrees.',
        'Trees and grass visible; selected target identity/direction not established; navigation intent.',
        'Grass slope/foliage; selected target identity not established; navigation intent.',
        'Dirt and grass ahead; selected center behind at -158.3 degrees.',
        'Slope and leaves; selected center behind at -156.8 degrees.',
        'Close cut log face visible; selected +74.0 degree target is not independently matched; navigation intent.',
        'Trees in forward view do not establish selected center behind at +148.6 degrees.',
        'Close leaf blocks; selected trunk identity/visibility unconfirmed; navigation intent.',
        'Dirt wall/foliage; selected center behind at -127.8 degrees.',
        'Close trunk at right edge and dirt gully; exact selected target correspondence unconfirmed; navigation intent.',
    ]
    out=[]
    for r,note in zip(rows,descriptions):
        reasons=[]
        if r['intent']['skill_id']!='gathering':reasons.append('teacher_intent_not_gathering_agent3_condition_issue')
        if r['target'] is None:reasons.append('selected_target_geometry_and_post_pixels_not_archived')
        behind=r['pre_yaw_error'] is not None and abs(r['pre_yaw_error'])>90
        if behind:reasons.append('selected_target_center_behind_camera')
        else:reasons.append('selected_target_not_uniquely_verified_in_pre_pov')
        out.append(dict(row_id=r['row_id'],index=r['index'],seed=r['seed'],tick=r['tick'],
            action=r['action'],pre_sha256=r['pre_sha256'],
            sheet=f'visual_review/dagger27_{r["index"]//9}.png',cell=r['index']%9,
            visual_evidence=note,reasons=reasons,
            verdict='exclude_current_gathering_positive' if behind or r['intent']['skill_id']!='gathering' else 'hold_for_target_visibility_and_progress_evidence',
            direct_reuse=False,diagnostic_reuse=True,
            caution='This is not a claim that all actions were ineffective or that no tree exists in the image.'))
    write(H/'dagger27_reuse.json',out)
    examples=json.loads((H/'phase0_harvest_candidates.json').read_text())
    reuse=[]
    for i,r in enumerate(examples):
        reuse.append(dict(episode=r['episode'],step=r['step'],split=r['split'],tick=r['tick'],
            source=r['before_file'],source_sha256=r['before_sha256'],
            original_eligibility=r['action']['eligibility'],
            visual_review='visible_trunk_chop_and_inventory_gain_confirmed' if i<6 else 'not_visually_reviewed_this_audit',
            use='capability_and_existing_demo_review_evidence_only',dagger_eligible=False,
            reason='Teacher rollout, not a student failure pre-state; preserve original teacher_only and world split.'))
    write(H/'phase0_reuse.json',reuse)
    write(H/'visual_review/receipt.json',dict(reviewer='agent2',method='native 64x64 POV enlarged with nearest-neighbor; no enhancement',
        dagger_indices=list(range(27)),phase0_harvest_pairs=[dict(episode=r['episode'],step=r['step']) for r in examples[:6]],
        night_frames=json.loads((H/'night_failure.json').read_text())['retained_frames'],
        night_observation='Dark dirt/water confinement; late frames show a pale skeletal figure and bow-like object. Enemy exact position and damage source not certified by pixels.',
        no_new_environment=True))
if __name__=='__main__':run()
