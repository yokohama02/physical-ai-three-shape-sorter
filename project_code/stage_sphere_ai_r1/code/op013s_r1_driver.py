#!/usr/bin/env python3
"""OP013S-R1: three-class image-only SVM sorting; simulation-only, fail-closed."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import traceback

sys.dont_write_bytecode=True
SOURCES={'stage6_cube_core.py': '86e0950b8e2731a1f978bbf583fbdb6af620c95a000fdc3ebb049be813f3082a', 'stage6_cylinder_core.py': '84e4e7f73f92f74ef57985214bebb8fe0dd364d8a1a17e9f9c365637b8a96397', 'sphere_pick_place_op012s_r1.py': 'ad20bb8a14dac52f0c404a4af2d2a3ced199f93ae1bc9eb3d4b80285f73c3756'}
STAGE5_SPHERE_RUN='OP010S_20261123_184532_818dafbf'
STAGE6_RUN='OP009_20261122_162816_33c5b70d'
SPHERE_R1_RUN='OP012S_R1_20261123_191044_84e70994'
LABELS=('cube','cylinder','sphere')

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def pass95(value):
    try:
        x=float(value)
    except (TypeError,ValueError):
        return False
    return math.isfinite(x) and .95<=x<=1.

def validate_model_report(report):
    return (report.get('status')=='PASS' and
            list(report.get('class_names',[]))==list(LABELS) and
            report.get('train_count')==480 and report.get('validation_count')==120 and report.get('test_count')==180 and
            pass95(report.get('val_accuracy')) and pass95(report.get('test_accuracy')) and
            len(report.get('val_recall',[]))==3 and len(report.get('test_recall',[]))==3 and
            all(pass95(x) for x in report['val_recall']+report['test_recall']))

def selftest():
    from op013s_infer import selftest as infer_selftest
    import op013s_cube_core as cube
    import op013s_cylinder_core as cylinder
    import op013s_sphere_core as sphere
    infer_selftest()
    valid={'status':'PASS','class_names':list(LABELS),'train_count':480,
           'validation_count':120,'test_count':180,'val_accuracy':.95,'test_accuracy':.95,
           'val_recall':[.95]*3,'test_recall':[.95]*3}
    require(validate_model_report(valid),'95 gate rejected exact boundary')
    for name,val in [('test_accuracy',.949),('val_accuracy',.949)]:
        bad=dict(valid);bad[name]=val
        require(not validate_model_report(bad),'95 gate ignored '+name)
    bad=dict(valid);bad['test_recall']=[1.,.949,1.]
    require(not validate_model_report(bad),'95 recall gate not applied')
    bad=dict(valid);bad['test_accuracy']=float('nan')
    require(not validate_model_report(bad),'NaN confidence accuracy incorrectly accepted')
    print('THREE_CLASS_ACCURACY_95_SELFTEST: PASS',flush=True)
    cube.selftest()
    cylinder.selftest()
    sphere.selftest()
    print('THREE_CLASS_PHYSICAL_CORE_OFFLINE_SELFTEST: PASS',flush=True)

def run(root, output, trained):
    import joblib
    import mujoco as mj
    root=root.resolve(); output=output.resolve()
    require(not output.exists(),'Refusing overwrite: existing output directory')
    model=trained/'threeclass_matched_model_r1.joblib'
    report_path=trained/'op013s_r1_training_report.json'
    baseline6=root/'stage6'/'outputs'/STAGE6_RUN/'stage6_ai_integration_report.json'
    sphere_previous=root/'stage_sphere_transport'/'outputs'/SPHERE_R1_RUN/'sphere_pick_place_report.json'
    protected_paths={root/'stage6'/'code'/name:name for name in ('stage6_cube_core.py','stage6_cylinder_core.py')}
    protected_paths[root/'stage_sphere_transport'/'code'/'sphere_pick_place_op012s_r1.py']='sphere_pick_place_op012s_r1.py'
    for p in (model,report_path,baseline6,sphere_previous):
        protected_paths[p]=None
    for p,k in protected_paths.items():
        require(p.is_file(),'Protected input missing: '+str(p))
        if k is not None:
            require(sha(p)==SOURCES[k],'Original source SHA256 mismatch: '+str(p))
    protected={p:sha(p) for p in protected_paths}
    require(mj.__version__=='3.14.0','Unexpected MuJoCo version')
    report5=json.loads(report_path.read_text(encoding='utf-8'))
    report6=json.loads(baseline6.read_text(encoding='utf-8'))
    reports=json.loads(sphere_previous.read_text(encoding='utf-8'))
    require(validate_model_report(report5),'Three-class training accuracy below 95%; motion blocked')
    require(report6.get('status')=='PASS' and report6.get('ai_integrated') is True,'Previous Stage6 evidence invalid')
    require(reports.get('result')=='PASS' and reports.get('place_xy_max_error_m',1)<=.025 and reports.get('rolling_contact_dim')==6,'Prior sphere placement evidence invalid')
    require(Path(report5.get('model_path','')).resolve()==model,'AI model file mismatch')
    print('THREE_CLASS_AI_95_GATE: PASS VAL:',report5['val_accuracy'],'TEST:',report5['test_accuracy'], 'RECALL:',report5['test_recall'],flush=True)
    bundle=joblib.load(model)  # Project-trained trusted model; existing file protected by hashing.
    require(tuple(bundle.get('labels',()))==LABELS and bundle.get('input_kind')=='RGB image pixels','Invalid 3-class bundle')
    require(float(bundle.get('confidence_threshold',0))>=.8,'AI minimum confidence weakened')
    print('PRIOR_STAGE6_TWO_SHAPES: PASS',flush=True)
    print('PRIOR_SPHERE_PLACEMENT: PASS',flush=True)
    output.mkdir(parents=True)
    summary={'operation':'OP013S-R1','status':'FAIL','simulation_only':True,
             'three_class_ai_accuracy_gate':.95,'confidence_gate':.80,'routing_by_ai_only':True,
             'model_sha256':protected[model], 'model_path':str(model), 'trials':{}}
    try:
        sys.path.insert(0,str(root/'stage5'/'code'))
        import op013s_cube_core as cube
        import op013s_cylinder_core as cylinder
        import op013s_sphere_core as sphere
        # Do not proceed to next shape after any failure. Each core also checks source hashes and physics guards.
        for shape, fn in (('sphere',sphere.run_trial),('cube',cube.run_trial),('cylinder',cylinder.run_trial)):
            print('THREE_CLASS_AI_PHYSICAL_TRIAL_START:',shape,flush=True)
            if shape=='sphere':
                result=fn(root,output/shape,model)
            else:
                result=fn(root,output/shape,shape,model)
            require(result.get('result')=='PASS','Physical sorting did not PASS: '+shape)
            require(result.get('ai_inference')=='INTEGRATED' and result.get('destination_selection')=='AI_SVM_IMAGE_ONLY', 'AI route evidence missing: '+shape)
            require(result.get('ai_predicted_class')==shape and result.get('ai_shape_input_provided') is False and result.get('ai_oracle_used_for_routing') is False,'True label leakage/routing mismatch: '+shape)
            require(result.get('place_xy_max_error_m',1)<=.025,'Placement exceeded 25mm: '+shape)
            summary['trials'][shape]=result
            print('THREE_CLASS_AI_PHYSICAL_TRIAL:',shape,'PASS',flush=True)
        require(all(sha(p)==h for p,h in protected.items()),'Previous source/evidence was modified')
        print('PROTECTED_BASELINE_INTEGRITY: PASS',flush=True)
        summary['status']='PASS'
        print('THREE_CLASS_AI_ROUTING: PASS',flush=True)
        print('THREE_SHAPES_AI_PHYSICAL_SORT: PASS',flush=True)
        print('OP013S_R1_RESULT: PASS',flush=True)
        print('SPHERE_STAGE_SA4_R1_RESULT: PASS',flush=True)
        return 0
    except Exception as exc:
        summary['failure']=str(exc)
        traceback.print_exc()
        print('SIMULATION_STEPPING_STOPPED: YES',flush=True)
        print('OP013S_R1_RESULT: FAIL',flush=True)
        print('SPHERE_STAGE_SA4_R1_RESULT: BLOCKED',flush=True)
        return 1
    finally:
        (output/'op013s_r1_three_class_integration_report.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
        print('REPORT_SAVED:',output/'op013s_r1_three_class_integration_report.json',flush=True)
        print('OUTPUT_DIRECTORY:',output,flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--trained',type=Path)
    p.add_argument('--selftest',action='store_true')
    a=p.parse_args()
    try:
        selftest()
        if a.selftest: return 0
        require(a.root is not None and a.out is not None and a.trained is not None,'Missing --root, --out or --trained')
        return run(a.root,a.out,a.trained)
    except Exception:
        traceback.print_exc()
        print('OP013S_R1_RESULT: FAIL',flush=True)
        return 1

if __name__=='__main__':
    sys.exit(main())
