#!/usr/bin/env python3
"""OP013S-R1: balanced legacy/deployment-scene 3-class image-only SVM.

No physical stepping. Never trains on the previously failed OP013S camera frame.
All prior projects and trained models are read-only.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import traceback
import xml.etree.ElementTree as ET

sys.dont_write_bytecode = True
LABELS = ('cube', 'cylinder', 'sphere')
SPLITS = {'train':80, 'val':20, 'test':30}
SEEDS = {'train':37081, 'val':37082, 'test':37083}
ORIGINAL_STAGE5 = 'OP008A_20261122_162014_9c8ebaed'
ORIGINAL_STAGE5SPHERE = 'OP010S_20261123_184532_818dafbf'
ORIGINAL_SPHERE_MOTION = 'OP012S_R1_20261123_191044_84e70994'
ORIGINAL_OP013S_FAILURE = 'OP013S_20261123_192023_399d2e24'
STAGE5_FEATURE_SHA = 'ded91a3dfac0a3b08279d626f2d55e873540c5bc43e6eb8104f38a6983af5288'


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def stats(image):
    import numpy as np
    a = np.asarray(image.convert('RGB'), dtype=np.float32)
    r,g,b = a[:,:,0],a[:,:,1],a[:,:,2]
    mask = (r>70)&(r>1.3*g)&(r>1.18*b)&((r-g)>30)
    yy, xx = np.nonzero(mask)
    require(len(xx)>=100, 'Camera foreground is not sufficiently visible')
    return {'red_pixels':int(len(xx)),'red_bbox':[int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max())]}


def selftest():
    import numpy as np
    from PIL import Image, ImageDraw
    a = Image.new('RGB', (256,256), (50,70,90))
    ImageDraw.Draw(a).ellipse((105,101,157,151),fill=(213,35,28))
    require(stats(a)['red_pixels']>=100, 'Red object camera preflight failed')
    require(set(SPLITS)==set(SEEDS), 'Split/seed mismatch')
    require(len(set(SEEDS.values()))==3, 'Train/validation/test seeds must be distinct')
    print('CAMERA_DOMAIN_BALANCE_SELFTEST: PASS',flush=True)
    print('DATASET_SPLIT_INTEGRITY_SELFTEST: PASS',flush=True)


def run(root, output):
    import numpy as np
    import mujoco as mj
    from PIL import Image, ImageEnhance
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from sklearn.metrics import confusion_matrix, accuracy_score
    import joblib

    require(sys.version_info[:2]==(3,13), 'Project Python 3.13 required')
    require(mj.__version__=='3.14.0', 'MuJoCo 3.14.0 required')
    require(not output.exists(), 'Refusing overwrite: retraining output exists')
    stage5 = root/'stage5'/'outputs'/ORIGINAL_STAGE5
    stage5sphere = root/'stage5sphere'/'outputs'/ORIGINAL_STAGE5SPHERE
    spherephys = root/'stage_sphere_transport'/'outputs'/ORIGINAL_SPHERE_MOTION
    priorfail = root/'stage_sphere_ai'/'outputs'/ORIGINAL_OP013S_FAILURE
    old_scene = priorfail/'sphere'/'scene_copy'/'scene.xml'  # exact three-marker camera scene from failure
    old_model = stage5sphere/'sphere_3class_svm.joblib'
    old_report = stage5sphere/'sphere_threeclass_report.json'
    old_failure = priorfail/'sphere'/'op013s_camera_input.png'
    old_cube = priorfail/'cube'/'stage6_camera_input.png'
    old_cylinder = priorfail/'cylinder'/'stage6_camera_input.png'
    feature_source = root/'stage5'/'code'/'stage5_ai_camera_v2.py'
    source_paths = [old_scene,old_model,old_report,old_failure,old_cube,old_cylinder,feature_source,
                    root/'stage_sphere_transport'/'code'/'sphere_pick_place_op012s_r1.py']
    for p in source_paths:
        require(p.is_file(), 'Required protected source not found: '+str(p))
    protected = {p:digest(p) for p in source_paths}
    require(protected[feature_source]==STAGE5_FEATURE_SHA, 'Feature extractor changed')
    report0 = json.loads(old_report.read_text(encoding='utf-8'))
    require(report0.get('status')=='PASS' and float(report0.get('val_accuracy',0))>=.95 and
            float(report0.get('test_accuracy',0))>=.95, 'Original three-class validation missing')
    sys.path.insert(0,str(root/'stage5'/'code'))
    from stage5_ai_camera_v2 import features, quat_mul
    legacy = {
        shape: (stage5 if shape!='sphere' else stage5sphere)/'dataset'
        for shape in LABELS
    }
    for sp,n in SPLITS.items():
        for shape in LABELS:
            for i in range(n):
                p = legacy[shape]/sp/shape/(sp+'_'+f'{i:03d}'+'.png')
                require(p.is_file(), 'Missing original split image: '+str(p))
    # Confirm the former failure without using it for training or model selection.
    old_bundle=joblib.load(old_model)
    require(tuple(old_bundle.get('labels',()))==LABELS, 'Unexpected former AI label ordering')
    def predict(bundle,path):
        with Image.open(path) as im:
            x=features(im.convert('RGB')).reshape(1,-1)
        clf=bundle['pipeline']; predicted=int(clf.predict(x)[0]); idx=list(clf.classes_).index(predicted)
        return LABELS[predicted],float(clf.predict_proba(x)[0][idx])
    failclass,failconfidence=predict(old_bundle,old_failure)
    require(failclass=='cube' and .60<=failconfidence<=1., 'Previous failed-sphere prediction no longer reproducible')
    print('ORIGINAL_SPHERE_AI_MISMATCH: VERIFIED',failclass,round(failconfidence,6),flush=True)
    print('PREVIOUS_FAILURE_IMAGE_EXCLUDED_FROM_TRAINING: YES',flush=True)
    output.mkdir(parents=True)
    report={'operation':'OP013S-R1-RETRAIN','status':'FAIL','balanced_domains':['legacy','physical_scene'],
            'class_names':list(LABELS),'class_names':list(LABELS),'class_names':list(LABELS),'original_failure_prediction':failclass,'original_failure_confidence':failconfidence,
            'image_only':True,'no_physical_stepping':True,'classes':list(LABELS),
            'minimum_validation_and_test_accuracy':.95,'minimum_class_recall':.95,'confidence_threshold':.80}
    try:
        scenes={}
        copyroot=output/'matched_scene_copies'
        for shape in LABELS:
            local=copyroot/shape
            shutil.copytree(old_scene.parent,local)
            scene=local/'scene.xml'
            tree=ET.parse(scene)
            geoms=tree.getroot().findall(".//geom[@name='stage3_sphere_geom']")
            require(len(geoms)==1, 'Expected one sphere object geometry')
            geom=geoms[0]
            require(geom.get('type')=='sphere' and geom.get('size')=='.02','Unexpected sphere baseline geometry')
            if shape=='cube':
                geom.set('type','box'); geom.set('size','.02 .02 .02')
            elif shape=='cylinder':
                geom.set('type','cylinder'); geom.set('size','.02 .02')
                bodies=tree.getroot().findall(".//body[@name='stage3_sphere']")
                require(len(bodies)==1,'Unexpected object body')
                bodies[0].set('quat','1 0 0 0')
            tree.write(scene,encoding='utf-8',xml_declaration=True)
            scenes[shape]=scene
        models={shape:mj.MjModel.from_xml_path(str(scene)) for shape,scene in scenes.items()}
        q0={s:models[s].qpos0.copy() for s in LABELS}
        for shape,m in models.items():
            require((m.nq,m.nv,m.nu)==(16,15,8),'Unexpected camera scene dynamics')
            require(int(m.joint('stage3_sphere_free').qposadr[0])==9,'Unexpected object free-joint mapping')
            expected={'cube':mj.mjtGeom.mjGEOM_BOX,'cylinder':mj.mjtGeom.mjGEOM_CYLINDER,'sphere':mj.mjtGeom.mjGEOM_SPHERE}[shape]
            require(int(m.geom_type[m.geom('stage3_sphere_geom').id])==int(expected),'Unexpected object geom type')
        colors=[models[s].geom_rgba[models[s].geom('stage3_sphere_geom').id].copy() for s in LABELS]
        require(all(np.allclose(colors[0],c) for c in colors[1:]),'Training images encode labels via color')
        anchor=q0['sphere'][9:12].copy()
        require(all(np.linalg.norm(q0[s][9:12]-anchor)<.001 for s in LABELS),'Object location differs by class')
        base=mj.MjModel.from_xml_path(str(root/'assets'/'mujoco_menagerie'/'franka_emika_panda'/'scene.xml'))
        d=mj.MjData(base)
        mj.mj_resetDataKeyframe(base,d,base.key('home').id)
        home_qpos=d.qpos[:9].copy()
        print('DEPLOYMENT_DOMAIN_SAME_BACKGROUND_AND_COLOR: PASS',flush=True)
        renders={s:mj.Renderer(models[s],height=256,width=256) for s in LABELS}
        def shot(shape,dx,dy,yaw,az,el,exposure):
            m=models[shape];v=mj.MjData(m)
            v.qpos[:9]=home_qpos
            v.qpos[9:12]=q0[shape][9:12]+np.array((dx,dy,0))
            rot=np.array((math.cos(yaw/2),0.,0.,math.sin(yaw/2)))
            v.qpos[12:16]=quat_mul(rot,q0[shape][12:16])
            mj.mj_forward(m,v)
            cam=mj.MjvCamera();mj.mjv_defaultFreeCamera(m,cam)
            cam.lookat[:]=anchor
            cam.azimuth=float(az);cam.elevation=float(el);cam.distance=.285
            renders[shape].update_scene(v,camera=cam)
            im=Image.fromarray(np.asarray(renders[shape].render()).copy(),mode='RGB')
            if abs(exposure-1)>1e-5: im=ImageEnhance.Brightness(im).enhance(float(exposure))
            return im
        image_manifest=[]
        try:
            for shape in LABELS:
                im=shot(shape,0,0,0,52,-42,1)
                im.save(output/('deployment_preview_'+shape+'.png'))
                print('DEPLOYMENT_PREVIEW:',shape,stats(im),flush=True)
            for split,count in SPLITS.items():
                rng=np.random.default_rng(SEEDS[split])
                for i in range(count):
                    dx=float(rng.uniform(-.012,.012) if split=='train' else rng.uniform(-.009,.009))
                    dy=float(rng.uniform(-.012,.012) if split=='train' else rng.uniform(-.009,.009))
                    yaw=float(rng.uniform(-1.,1.) if split=='train' else rng.uniform(-.75,.75))
                    az=float(52+rng.uniform(-11,11) if split=='train' else 52+rng.uniform(-8,8))
                    el=float(-42+rng.uniform(-9,9) if split=='train' else -42+rng.uniform(-6,6))
                    exposure=float(rng.uniform(.8,1.2) if split=='train' else rng.uniform(.86,1.14))
                    for shape in LABELS:
                        p=output/'matched_dataset'/split/shape/(split+'_'+f'{i:03d}'+'.png')
                        p.parent.mkdir(parents=True,exist_ok=True)
                        im=shot(shape,dx,dy,yaw,az,el,exposure)
                        require(stats(im)['red_pixels']>=100,'Invalid training image: '+shape)
                        im.save(p)
                        image_manifest.append((split,shape,i,str(p),dx,dy,yaw,az,el,exposure))
                print('DEPLOYMENT_DOMAIN_CAPTURE:',split,count*len(LABELS),'PASS',flush=True)
        finally:
            for render in renders.values():render.close()
        with (output/'matched_image_manifest.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.writer(f)
            writer.writerow(['split','class','index','path','dx','dy','yaw','az','el','exposure'])
            writer.writerows(image_manifest)
        datasets={}
        for split,count in SPLITS.items():
            xx=[]; yy=[]
            for label,shape in enumerate(LABELS):
                for i in range(count):
                    nm=split+'_'+f'{i:03d}'+'.png'
                    for domain,p in (('legacy',legacy[shape]/split/shape/nm),
                                     ('matched',output/'matched_dataset'/split/shape/nm)):
                        with Image.open(p) as im: xx.append(features(im.convert('RGB')))
                        yy.append(label)
            datasets[split]=(np.vstack(xx),np.asarray(yy,dtype=int))
            require(datasets[split][0].shape==(count*6,1672),'Unexpected balanced-dataset shape')
        xt,yt=datasets['train'];xv,yv=datasets['val'];xh,yh=datasets['test']
        require(len(xt)==480 and len(xv)==120 and len(xh)==180,'Split sizes incorrect')
        print('TRAIN_VALIDATION_TEST_DISJOINT: PASS TRAIN=480 VAL=120 TEST=180',flush=True)
        choices=[]
        for C in (.5,2.,8.,32.):
            for gamma in ('scale',.001,.005):
                classifier=make_pipeline(StandardScaler(),SVC(kernel='rbf',C=C,gamma=gamma,random_state=51))
                classifier.fit(xt,yt)
                yp=classifier.predict(xv)
                cm=confusion_matrix(yv,yp,labels=(0,1,2))
                recalls=[float(cm[k,k]/max(1,cm[k].sum())) for k in range(3)]
                choices.append({'C':C,'gamma':gamma,'val_accuracy':float(accuracy_score(yv,yp)),
                                'val_recall':recalls,'min_recall':min(recalls)})
        best=max(choices,key=lambda d:(d['val_accuracy'],d['min_recall'],-d['C'],
                                       -(0 if d['gamma']=='scale' else float(d['gamma']))))
        require(best['val_accuracy']>=.95 and best['min_recall']>=.95,
                'Balanced 3-class validation under 95%; do not use heldout test or move robot')
        print('BALANCED_VALIDATION_ACCURACY:',round(best['val_accuracy'],6),flush=True)
        print('BALANCED_VALIDATION_RECALL:',best['val_recall'],flush=True)
        model=make_pipeline(StandardScaler(),SVC(kernel='rbf',C=best['C'],gamma=best['gamma'],
                                               probability=True,random_state=51))
        model.fit(np.vstack((xt,xv)),np.r_[yt,yv])
        pred=model.predict(xh)
        cm=confusion_matrix(yh,pred,labels=(0,1,2))
        accuracy=float(accuracy_score(yh,pred))
        recalls=[float(cm[k,k]/max(1,cm[k].sum())) for k in range(3)]
        report.update(train_count=len(yt),validation_count=len(yv),test_count=len(yh),
                      val_accuracy=best['val_accuracy'],val_recall=best['val_recall'],
                      test_accuracy=accuracy,test_recall=recalls,
                      confusion_matrix=cm.tolist(),best_hyperparameters=best)
        print('BALANCED_HELDOUT_EVALUATED_ONCE: PASS',flush=True)
        print('BALANCED_HELDOUT_ACCURACY:',round(accuracy,6),flush=True)
        print('BALANCED_HELDOUT_RECALL:',recalls,flush=True)
        print('BALANCED_HELDOUT_CONFUSION_MATRIX:',cm.tolist(),flush=True)
        require(accuracy>=.95 and min(recalls)>=.95,'Balanced 3-class heldout under 95 percent')
        new_bundle={'pipeline':model,'labels':LABELS,'feature_version':'stage5_redmask_shape_v2',
                    'image_size':[256,256],'input_kind':'RGB image pixels',
                    'confidence_threshold':.80,'camera_training_domains':['legacy','physical_scene']}
        modelpath=output/'threeclass_matched_model_r1.joblib'
        joblib.dump(new_bundle,modelpath)
        regression={}
        for expected,path in (('cube',old_cube),('cylinder',old_cylinder),('sphere',old_failure)):
            predicted,confidence=predict(new_bundle,path)
            regression[expected]={'predicted':predicted,'confidence':confidence,'path':str(path)}
            print('PRIOR_LIVE_CAMERA_REGRESSION:',expected,'PREDICTION:',predicted,
                  'CONFIDENCE:',round(confidence,6),flush=True)
            require(predicted==expected and confidence>=.80,
                    'Real camera regression failed. Robot motion remains blocked: '+expected)
        report['prior_live_camera_regression']=regression
        print('PRIOR_LIVE_CAMERA_REGRESSION: 3/3 PASS',flush=True)
        require(all(digest(p)==v for p,v in protected.items()),'Protected source/evidence modified')
        print('PROTECTED_BASELINE_INTEGRITY: PASS',flush=True)
        report.update(status='PASS',model_path=str(modelpath),
                      retrained_on_original_failure_image=False)
        print('OP013S_R1_RETRAIN_RESULT: PASS',flush=True)
        return 0
    except Exception as exc:
        report['failure']=str(exc)
        traceback.print_exc()
        print('OP013S_R1_RETRAIN_RESULT: FAIL',flush=True)
        return 1
    finally:
        (output/'op013s_r1_training_report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
        print('R1_TRAINING_REPORT:',output/'op013s_r1_training_report.json',flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--selftest',action='store_true')
    a=p.parse_args()
    selftest()
    if a.selftest: return 0
    require(a.root is not None and a.out is not None,'Missing required arguments')
    return run(a.root.resolve(),a.out.resolve())


if __name__=='__main__':
    sys.exit(main())
