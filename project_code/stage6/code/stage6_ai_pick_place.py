#!/usr/bin/env python3
"""OP009: integrate Stage5 image-only SVM routing into known Stage4 MuJoCo motions.

Simulation only, independent accuracy gate 95%; no physical robot commands.
Successful Stage4 cube/cylinder control algorithms are preserved as separate Stage6 modules.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import traceback


def need(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def accuracy_policy(val, heldout, recall):
    return all(isinstance(x, (float, int)) and x >= .95 and x <= 1.0 for x in [val,heldout,*recall])


def safety_gate(decision, prediction, confidence):
    return decision=='GO' and prediction in ('cube','cylinder') and isinstance(confidence,(float,int)) and confidence>=.60 and confidence<=1.


def selftest():
    assert accuracy_policy(.95,.95,[.95,.95])
    assert accuracy_policy(1.,1.,[1.,1.])
    for bad in [(.9499,1.,[1.,1.]),(1.,.9499,[1.,1.]),(1.,1.,[.94,1.]),(1.,1.,[1.,.94])]:
        assert not accuracy_policy(*bad)
    assert safety_gate('GO','cube',.61)
    assert safety_gate('GO','cylinder',.99)
    assert not safety_gate('STOP_UNCERTAIN','cube',.59)
    assert not safety_gate('GO','unknown',.99)
    assert not safety_gate('GO','cube',0.5)
    print('ACCURACY_95_POLICY_SELFTEST: PASS',flush=True)
    print('AI_STOP_PRIORITY_SELFTEST: PASS',flush=True)
    import stage6_cube_core
    import stage6_cylinder_core
    stage6_cube_core.selftest()
    stage6_cylinder_core.selftest()
    print('STAGE4_CONTROL_CORE_SELFTEST: PASS',flush=True)


def run(root, output):
    root=root.resolve(); output=output.resolve()
    need(not output.exists(),'Output directory exists; no overwrite authorized')
    output.mkdir(parents=True)
    meta={'status':'FAIL','operation':'OP009','simulation_only':True,'accuracy_threshold':.95,'ai_integrated':False}
    try:
        import mujoco as mj
        need(sys.version_info[:2]==(3,13),'Python 3.13 required')
        need(mj.__version__=='3.14.0','MuJoCo version must be 3.14.0')
        stage5=root/'stage5'/'outputs'/'OP008A_20261122_162014_9c8ebaed'
        report_path=stage5/'stage5_ai_report_v2.json'
        model=stage5/'stage5_ai_model_v2.joblib'
        check=[root/'stage4'/'code'/'stage4_pick_place.py',
               root/'stage4'/'code'/'stage4_pick_place_recovery_d.py',
               root/'stage5'/'code'/'stage5_ai_camera_v2.py',
               root/'stage5'/'code'/'stage5_infer_image_v2.py',
               report_path,model,
               root/'stage4'/'outputs'/'OP007D_20261121_180139_c7f98f3b'/'stage4_summary.json']
        for f in check: need(f.is_file(),'Required source or report missing: '+str(f))
        protected={f:sha(f) for f in check}
        expected={
            'stage4_pick_place.py':'324a5b0fe13585f80a64b0a74ee31efccdc8731262ea36f8ce1d41a3114af8a3',
            'stage4_pick_place_recovery_d.py':'8e94a46c976c0a75b5b5990d5837d75de5504dcf03d2ce576fe5fc2779c25d77',
            'stage5_ai_camera_v2.py':'ded91a3dfac0a3b08279d626f2d55e873540c5bc43e6eb8104f38a6983af5288',
            'stage5_infer_image_v2.py':'65e667fc496a89633cceebb12f817f1dbd8755247538a80608b14a21ea069f66',
        }
        for f in check[:4]:
            need(protected[f]==expected[f.name],'Stage4/Stage5 protected source SHA256 mismatch: '+f.name)
        print('PROTECTED_STAGE4_STAGE5_SOURCES: PASS',flush=True)
        summary=json.loads(check[-1].read_text(encoding='utf-8'))
        need(summary.get('result')=='PASS','Stage4 final success report invalid')
        report=json.loads(report_path.read_text(encoding='utf-8'))
        need(report.get('result')=='PASS' and report.get('label_free_inference_probe') is True,'Stage5 training evidence not PASS')
        need(report.get('train_count')==160 and report.get('validation_count')==40 and report.get('heldout_test_count')==60,'Stage5 dataset count changed')
        val=float(report['validation_accuracy']); test=float(report['heldout_test_accuracy']); recall=list(map(float,report['heldout_class_recall']))
        need(len(recall)==2 and accuracy_policy(val,test,recall),'Stage5 accuracy gates below revised 95 percent; motion blocked')
        print('REVISED_AI_ACCURACY_GATE_95: PASS','VAL:',round(val,4),'TEST:',round(test,4),'RECALL:',recall,flush=True)
        print('STAGE5_MODEL: VERIFIED',model,flush=True)
        # Only trusted locally trained artifact is loaded, never arbitrary downloaded pickle.
        import joblib
        artifact=joblib.load(model)
        need(tuple(artifact['labels'])==('cube','cylinder'),'Unexpected AI class ordering')
        need(float(artifact['confidence_threshold'])>=.60,'AI confidence gate weakened')
        print('IMAGE_ONLY_MODEL_METADATA: PASS',flush=True)
        # Stage5 inference consumes only the camera PNG. True class is never passed to infer().
        sys.path.insert(0,str(root/'stage5'/'code'))
        import stage6_cube_core
        import stage6_cylinder_core
        for shape,core in [('cube',stage6_cube_core),('cylinder',stage6_cylinder_core)]:
            print('AI_PHYSICAL_TRIAL_START:',shape,flush=True)
            report_trial=core.run_trial(root,output/shape,shape,model)
            need(report_trial.get('result')=='PASS','Physical task did not pass: '+shape)
            need(report_trial.get('ai_inference')=='INTEGRATED' and report_trial.get('destination_selection')=='AI_SVM_IMAGE_ONLY','AI route evidence missing')
            need(report_trial.get('ai_predicted_class')==shape,'Trial observed incorrect AI route')
            meta[shape]=report_trial
            print('AI_PHYSICAL_TRIAL:',shape,'PASS',flush=True)
        need(all(sha(p)==h for p,h in protected.items()),'Prior Stage4/Stage5 evidence changed')
        print('PROTECTED_PRIOR_EVIDENCE_INTEGRITY: PASS',flush=True)
        meta.update(status='PASS',ai_integrated=True,ai_model_path=str(model),model_sha256=protected[model],val_accuracy=val,heldout_accuracy=test,class_recall=recall)
        print('AI_DESTINATION_ROUTING: PASS',flush=True)
        print('BOTH_SHAPES_AI_PHYSICAL_SORT: PASS',flush=True)
        print('OP009_RESULT: PASS',flush=True)
        print('STAGE6_RESULT: PASS',flush=True)
        return 0
    except Exception as exc:
        meta.update(status='FAIL',failure=str(exc))
        traceback.print_exc()
        print('SIMULATION_MOTION_STOPPED: YES',flush=True)
        print('OP009_RESULT: FAIL',flush=True)
        print('STAGE6_RESULT: BLOCKED',flush=True)
        return 1
    finally:
        (output/'stage6_ai_integration_report.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding='utf-8')
        print('REPORT_SAVED:',output/'stage6_ai_integration_report.json',flush=True)
        print('OUTPUT_DIRECTORY:',output,flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--selftest',action='store_true')
    a=p.parse_args()
    try:
        selftest()
        if a.selftest:return 0
        need(a.root is not None and a.out is not None,'Required --root and --out')
        return run(a.root,a.out)
    except Exception:
        traceback.print_exc()
        print('OP009_RESULT: FAIL',flush=True)
        return 1


if __name__=='__main__':
    sys.exit(main())
