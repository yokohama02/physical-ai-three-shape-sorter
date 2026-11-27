#!/usr/bin/env python3
"""OP010: repeat Stage6 AI MuJoCo pick-and-place under unchanged fixed conditions.

Four NEW no-video physics repetitions per shape plus the verified Stage6 baseline
provide five trials per shape. This is a fixed-condition repeatability test, NOT
proof of generalization to new lighting, positions, masses or hardware.
All file I/O is limited to the unique Stage7 output folder. No physical robot IO.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import traceback

STAGE6_ID='OP009_20261122_162816_33c5b70d'
STAGE5_ID='OP008A_20261122_162014_9c8ebaed'
STAGE6_CODE_HASHES={
    'stage6_ai_pick_place.py':'4e325257f95aac15837c6c8c9da59da6db9d46ca7bfb3aff16de214b075c62aa',
    'stage6_cube_core.py':'86e0950b8e2731a1f978bbf583fbdb6af620c95a000fdc3ebb049be813f3082a',
    'stage6_cylinder_core.py':'84e4e7f73f92f74ef57985214bebb8fe0dd364d8a1a17e9f9c365637b8a96397'
}
NEW_REPEATS_PER_CLASS=4
MIN_ACCURACY=.95


def require(value,message):
    if not value: raise RuntimeError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pre_motion_authorized(decision,prediction,confidence,model_ok=True,report_ok=True,task_ok=True):
    return (decision=='GO' and prediction in ('cube','cylinder')
            and type(confidence) in (int,float) and math.isfinite(confidence)
            and .60<=confidence<=1.0 and bool(model_ok and report_ok and task_ok))


def offline_safety_tests():
    cases=[
        ('go_cube','GO','cube',.95,True,True,True,True),
        ('go_cylinder','GO','cylinder',.95,True,True,True,True),
        ('low_conf','STOP_UNCERTAIN','cube',.59,True,True,True,False),
        ('bad_label','GO','alien',.99,True,True,True,False),
        ('nan_conf','GO','cube',float('nan'),True,True,True,False),
        ('inf_conf','GO','cube',float('inf'),True,True,True,False),
        ('missing_model','GO','cube',.99,False,True,True,False),
        ('inadequate_report','GO','cube',.99,True,False,True,False),
        ('unsafe_state','GO','cylinder',.99,True,True,False,False),
        ('missing_prediction','GO',None,.99,True,True,True,False),
        ('explicit_stop','STOP','cube',.99,True,True,True,False),
        ('unknown_conf','GO','cube',None,True,True,True,False),
        ('over_one','GO','cube',1.01,True,True,True,False),
        ('under_zero','GO','cube',-.01,True,True,True,False),
    ]
    checked=0
    for name,decision,prediction,conf,model,report,task,expected in cases:
        result=pre_motion_authorized(decision,prediction,conf,model,report,task)
        require(result==expected,'OFFLINE safety case failed: '+name)
        checked+=1
    print(f'AI_FAIL_CLOSED_OFFLINE_TESTS: {checked}/{checked} PASS',flush=True)
    # Reuse the exact Stage6 AI and gripper guard unit tests; no simulation stepping.
    import stage6_ai_pick_place
    stage6_ai_pick_place.selftest()
    import stage7_cube_core
    import stage7_cylinder_core
    require(stage7_cube_core.LIGHTWEIGHT_MODE and stage7_cylinder_core.LIGHTWEIGHT_MODE,'Duplicate-video mode not disabled')
    stage7_cube_core.selftest()
    stage7_cylinder_core.selftest()
    print('STAGE7_OFFLINE_SELFTEST: PASS',flush=True)
    return checked


def validate_metrics(row):
    require(row.get('result')=='PASS','Physical trial failure')
    require(row.get('ai_inference')=='INTEGRATED' and row.get('destination_selection')=='AI_SVM_IMAGE_ONLY', 'AI routing evidence missing')
    require(row.get('ai_predicted_class')==row.get('shape'),'Predicted class mismatch')
    require(row.get('ai_shape_input_provided') is False and row.get('ai_oracle_used_for_routing') is False,'Ground truth routing detected')
    conf=float(row.get('ai_confidence'))
    require(math.isfinite(conf) and conf>=.60,'AI confidence below threshold')
    require(float(row.get('lift_min_m'))>=.05,'Insufficient lift')
    require(float(row.get('hold_height_drift_m'))<=.008,'Excessive hold drift')
    require(float(row.get('bilateral_contact_fraction'))>=.9,'Grasp contact below threshold')
    require(float(row.get('transport_bilateral_fraction'))>=.9,'Transport contact below threshold')
    require(float(row.get('place_xy_max_error_m'))<=.025,'Placement XY exceeds tolerance')
    require(float(row.get('place_z_max_error_m'))<=.006,'Placement Z exceeds tolerance')
    require(float(row.get('place_max_speed_m_s'))<=.01,'Placed object not stable')
    require(float(row.get('place_support_fraction'))>=.95 and row.get('place_hands_clear') is True,'Support or hand-clearance failure')


def summary_csv_row(shape,repeat_id,kind,result):
    return dict(shape=shape,repeat=repeat_id,evidence=kind,result=result['result'],
                ai_prediction=result['ai_predicted_class'],ai_confidence=result['ai_confidence'],
                lift_min_m=result['lift_min_m'],hold_drift_m=result['hold_height_drift_m'],
                grasp_contact_fraction=result['bilateral_contact_fraction'],
                transport_contact_fraction=result['transport_bilateral_fraction'],
                place_xy_error_m=result['place_xy_max_error_m'],
                place_z_error_m=result['place_z_max_error_m'],
                place_max_speed_m_s=result['place_max_speed_m_s'])


def csv_save(dst,rows):
    fields=['shape','repeat','evidence','result','ai_prediction','ai_confidence','lift_min_m',
            'hold_drift_m','grasp_contact_fraction','transport_contact_fraction',
            'place_xy_error_m','place_z_error_m','place_max_speed_m_s']
    with dst.open('w',newline='',encoding='utf-8-sig') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run(root,out):
    root=root.resolve(); out=out.resolve()
    require(out != root and root in out.parents,'Output must be inside the project')
    require(not out.exists(),'Output exists; refusing overwrite')
    out.mkdir(parents=True)
    meta={'operation':'OP010','result':'FAIL','simulation_only':True,
          'new_repetitions_per_shape':NEW_REPEATS_PER_CLASS,
          'baseline_repetitions_per_shape':1,
          'test_scope':'FIXED_CONDITION_REPRODUCIBILITY',
          'videos_recorded_in_this_operation':0,
          'offline_fault_tests':False,'dynamic_fault_injection':'NOT_RUN',
          'trials':[],'limitations':['No changed pose, object mass, illumination, or physical hardware tested']}
    rows=[]
    report_file=out/'stage7_reliability_report.json'
    csv_file=out/'stage7_trials.csv'
    try:
        require(sys.version_info[:2]==(3,13),'Python 3.13 required')
        import mujoco as mj
        require(mj.__version__=='3.14.0','MuJoCo 3.14.0 required')
        import stage6_ai_pick_place as s6
        import stage7_cube_core as cube_core
        import stage7_cylinder_core as cylinder_core
        model_file=root/'stage5'/'outputs'/STAGE5_ID/'stage5_ai_model_v2.joblib'
        stage5report=root/'stage5'/'outputs'/STAGE5_ID/'stage5_ai_report_v2.json'
        stage6report=root/'stage6'/'outputs'/STAGE6_ID/'stage6_ai_integration_report.json'
        scene=root/'assets'/'mujoco_menagerie'/'franka_emika_panda'/'scene.xml'
        require(all(p.is_file() for p in [model_file,stage5report,stage6report,scene]),'Stage5/6 model/evidence/scene missing')
        code_dir=root/'stage6'/'code'
        for name,h in STAGE6_CODE_HASHES.items():
            p=code_dir/name
            require(p.is_file() and sha(p)==h,'Protected Stage6 code differs: '+name)
        print('PROTECTED_STAGE6_SOURCES: PASS',flush=True)
        evidence6=json.loads(stage6report.read_text(encoding='utf8'))
        evidence5=json.loads(stage5report.read_text(encoding='utf8'))
        require(evidence6.get('status')=='PASS' and evidence6.get('ai_integrated') is True,'Stage6 integration baseline not PASS')
        require(evidence6.get('model_sha256')==sha(model_file),'AI model changed since Stage6')
        v=float(evidence5['validation_accuracy']); t=float(evidence5['heldout_test_accuracy'])
        recall=list(map(float,evidence5['heldout_class_recall']))
        require(len(recall)==2 and s6.accuracy_policy(v,t,recall),'95-percent AI gate failed')
        print('AI_ACCURACY_95_GATE: PASS',f'VAL={v:.4f}',f'HELDOUT={t:.4f}',f'RECALL={recall}',flush=True)
        baseline=[]
        for shape in ('cube','cylinder'):
            p=root/'stage6'/'outputs'/STAGE6_ID/shape/f'stage6_{shape}_ai_pick_place.mp4'
            require(p.is_file() and p.stat().st_size>2000,'Missing Stage6 baseline video: '+shape)
            trial=evidence6.get(shape)
            require(isinstance(trial,dict),'Missing Stage6 baseline trial: '+shape)
            validate_metrics(trial)
            baseline.append(trial)
        print('PRIOR_STAGE6_TWO_VIDEO_BASELINE: PASS',flush=True)
        protected_files=[model_file,stage5report,stage6report,scene]
        protected_files += [code_dir/name for name in STAGE6_CODE_HASHES]
        protected={str(f):sha(f) for f in protected_files}
        for trial in baseline:
            row=summary_csv_row(trial['shape'],1,'STAGE6_BASELINE',trial)
            rows.append(row)
            meta['trials'].append(row)
        meta['baseline_reuse_confirmed']=True
        checked=offline_safety_tests()
        meta['offline_fault_tests']=True
        meta['offline_fault_test_count']=checked
        print('SIMULATION_REPEAT_TARGET: CUBE=4 NEW; CYLINDER=4 NEW; BASELINE=1 EACH',flush=True)
        # Alternate shapes to avoid treating one shape's success as evidence for the other.
        for repetition in range(2,NEW_REPEATS_PER_CLASS+2):
            for shape,core in [('cube',cube_core),('cylinder',cylinder_core)]:
                dirname=f'{shape}_repeat_{repetition:02d}'
                print('STAGE7_REPEAT_START:',shape,repetition,flush=True)
                trial=core.run_trial(root,out/dirname,shape,model_file)
                validate_metrics(trial)
                row=summary_csv_row(shape,repetition,'NEW_PHYSICS_RUN',trial)
                rows.append(row);meta['trials'].append(row)
                meta['completed_new_runs']=len(rows)-2
                csv_save(csv_file,rows)
                report_file.write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding='utf8')
                print('STAGE7_REPEAT:',shape,repetition,'PASS',
                      'PLACE_XY_MM:',round(float(trial['place_xy_max_error_m'])*1000,3),flush=True)
        require(all(sha(Path(f))==h for f,h in protected.items()),'Original sources or baseline evidence changed')
        print('PROTECTED_PRIOR_EVIDENCE_INTEGRITY: PASS',flush=True)
        require(len(rows)==10,'Unexpected trial count')
        by_shape={shape:[r for r in rows if r['shape']==shape] for shape in ('cube','cylinder')}
        require(all(len(x)==5 and all(r['result']=='PASS' for r in x) for x in by_shape.values()),'Five-per-shape trial gate failed')
        meta['overall_success']='10/10'
        meta['per_shape_success']={shape:'5/5' for shape in by_shape}
        meta['max_xy_error_m']={shape:max(float(r['place_xy_error_m']) for r in rs) for shape,rs in by_shape.items()}
        meta['result']='PASS'
        print('STAGE7_REPEATABILITY: PASS; CUBE=5/5; CYLINDER=5/5',flush=True)
        print('OP010_RESULT: PASS',flush=True)
        print('STAGE7_RESULT: PASS',flush=True)
        return 0
    except Exception as exc:
        meta['failure']=str(exc)
        traceback.print_exc()
        print('SIMULATION_STEPPING_STOPPED: YES',flush=True)
        print('OP010_RESULT: FAIL',flush=True)
        print('STAGE7_RESULT: BLOCKED',flush=True)
        return 1
    finally:
        csv_save(csv_file,rows)
        report_file.write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding='utf8')
        print('REPORT_SAVED:',report_file,flush=True)
        print('CSV_SAVED:',csv_file,flush=True)
        print('OUTPUT_DIRECTORY:',out,flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--selftest',action='store_true')
    p.add_argument('--root',type=Path)
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    try:
        root=(args.root or (Path.home()/'Downloads'/'PAI_HandSort_2026')).resolve()
        for path in (root/'stage5'/'code',root/'stage6'/'code'):
            sys.path.insert(0,str(path))
        offline_safety_tests()
        if args.selftest:return 0
        require(args.root is not None and args.out is not None,'--root and --out required')
        return run(root,args.out)
    except Exception:
        traceback.print_exc()
        print('OP010_RESULT: FAIL',flush=True)
        return 1


if __name__=='__main__':
    sys.exit(main())
