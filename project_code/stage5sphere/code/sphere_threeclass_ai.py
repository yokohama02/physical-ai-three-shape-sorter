#!/usr/bin/env python3
"""OP010S - Optional sphere AI expansion, simulation-only, NO robot motion.

Train a NEW 3-class image-only SVM using original OP008A cube/cylinder RGB
training captures and fresh sphere camera images under matched camera poses.
The existing two-class model, ROS/Gazebo files, Stage 1-7 codes, and videos
are neither modified nor overwritten. All final acceptance gates are >=95%.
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
LABELS = ('cube','cylinder','sphere')
COUNTS = {'train':80,'val':20,'test':30}
SEEDS = {'train':34081,'val':34082,'test':34083}
BASELINE = 'OP008A_20261122_162014_9c8ebaed'
ORIGINAL_CUBE = 'OP007_20261121_174808_08d1adaf'


def require(test, message):
    if not test:
        raise RuntimeError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def accuracy_gate(val, test, recalls):
    return (len(recalls)==3 and 0.95 <= val <= 1.0
            and 0.95 <= test <= 1.0
            and all(0.95 <= float(x) <= 1.0 for x in recalls))


def selftest(root):
    import numpy as np
    from PIL import Image, ImageDraw
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    sys.path.insert(0,str(root/'stage5'/'code'))
    from stage5_ai_camera_v2 import features
    require(accuracy_gate(.95,.95,[.95,.95,.95]), '95 percent gate failed valid boundary')
    for v,t,rec in ((.949,1,[1,1,1]),(1,.949,[1,1,1]),(1,1,[1,.949,1])):
        require(not accuracy_gate(v,t,rec),'95 percent gate accepted invalid input')
    points=[]; labels=[]
    for cls in range(3):
        for i in range(9):
            img=Image.new('RGB',(256,256),(75,85,90))
            d=ImageDraw.Draw(img)
            x=i%3-1
            if cls==0:
                d.rectangle((92+x,94,167+x,168),fill=(210,39,27))
            elif cls==1:
                d.rounded_rectangle((99+x,79,160+x,186),radius=15,fill=(210,39,27))
            else:
                d.ellipse((91+x,92,167+x,168),fill=(210,39,27))
            ft=features(img)
            require(ft.shape==(1672,) and bool(np.isfinite(ft).all()),'Feature selftest failed')
            points.append(ft);labels.append(cls)
    x=np.vstack(points);y=np.asarray(labels)
    p=make_pipeline(StandardScaler(),SVC(kernel='rbf',C=3,gamma='scale',random_state=51))
    p.fit(x,y)
    require(np.array_equal(p.predict(x),y),'Three-class offline classifier selftest failed')
    print('THREE_CLASS_FEATURE_SELFTEST: PASS',flush=True)
    print('THREE_CLASS_SVM_SELFTEST: PASS',flush=True)
    print('ACCURACY_95_GATE_SELFTEST: PASS',flush=True)
    print('NO_SIMULATION_STEPPING: YES',flush=True)


def run(root, output):
    import numpy as np
    import mujoco as mj
    from PIL import Image, ImageEnhance
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from sklearn.metrics import confusion_matrix, accuracy_score
    import joblib
    sys.path.insert(0,str(root/'stage5'/'code'))
    from stage5_ai_camera_v2 import features, quat_mul

    require(sys.version_info[:2]==(3,13),'Project Python 3.13 required')
    require(mj.__version__=='3.14.0','Project MuJoCo 3.14.0 required')
    require(not output.exists(),'New output directory already exists; no overwrite')
    output.mkdir(parents=True)
    report={'operation':'OP010S','status':'FAIL','class_names':LABELS,
            'simulation_only':True,'no_robot_motion':True,
            'three_class_new_model':True,'required_accuracy':.95}
    protected={}
    try:
        ai_base=root/'stage5'/'outputs'/BASELINE
        old_report=ai_base/'stage5_ai_report_v2.json'
        old_model=ai_base/'stage5_ai_model_v2.joblib'
        camera_code=root/'stage5'/'code'/'stage5_ai_camera_v2.py'
        inference_code=root/'stage5'/'code'/'stage5_infer_image_v2.py'
        stage6_report=root/'stage6'/'outputs'/'OP009_20261122_162816_33c5b70d'/'stage6_ai_integration_report.json'
        cube_scene=root/'stage4'/'outputs'/ORIGINAL_CUBE/'cube'/'scene_copy'/'scene.xml'
        cylinder_scene=root/'stage4'/'outputs'/'OP007D_20261121_180139_c7f98f3b'/'cylinder'/'scene_copy'/'scene.xml'
        core_src=root/'assets'/'mujoco_menagerie'/'franka_emika_panda'/'scene.xml'
        checkfiles=[old_report,old_model,camera_code,inference_code,stage6_report,cube_scene,cylinder_scene,core_src]
        for p in checkfiles:
            require(p.is_file(),'Required protected input missing: '+str(p))
            protected[p]=sha(p)
        require(protected[camera_code]=='ded91a3dfac0a3b08279d626f2d55e873540c5bc43e6eb8104f38a6983af5288',
                'Baseline Stage5 feature code changed')
        require(protected[inference_code]=='65e667fc496a89633cceebb12f817f1dbd8755247538a80608b14a21ea069f66',
                'Baseline Stage5 inference code changed')
        j5=json.loads(old_report.read_text(encoding='utf-8'))
        j6=json.loads(stage6_report.read_text(encoding='utf-8'))
        require(j5.get('result')=='PASS','Original 2-class model evaluation not PASS')
        require(j6.get('status',j6.get('result'))=='PASS','Stage6 integrated physical sorting not PASS')
        require(float(j5['validation_accuracy'])>=.95 and float(j5['heldout_test_accuracy'])>=.95,
                'Original 2-class 95 percent evidence missing')
        print('PRIOR_TWO_CLASS_AI_EVIDENCE: PASS',flush=True)
        print('PRIOR_STAGE6_PHYSICAL_SORT_EVIDENCE: PASS',flush=True)

        # Copy a previously successful cube scene and change only its local geom
        # type/size. All stage4 scene files are read-only, and there is no physical
        # robot command, joint controller or mj_step call in this script.
        workscene=output/'sphere_scene_copy'
        shutil.copytree(cube_scene.parent,workscene)
        local_xml=workscene/'scene.xml'
        tree=ET.parse(local_xml)
        elems=tree.getroot().findall(".//geom[@name='stage3_cube_geom']")
        require(len(elems)==1, 'Original object geom not unique')
        elem=elems[0]
        require(elem.get('type')=='box' and elem.get('size')=='.02 .02 .02',
                'Unexpected original cube geometry; stop instead of modifying')
        elem.set('type','sphere')
        elem.set('size','.020')    # radius 20mm, diameter 40mm
        elem.set('mass','.015')    # consistent with prior 15g objects
        elem.set('friction','2 .015 .002')
        tree.write(local_xml,encoding='utf-8',xml_declaration=True)
        print('SPHERE_SCENE_LOCAL_COPY: PASS',flush=True)
        base=mj.MjModel.from_xml_path(str(core_src));dat=mj.MjData(base)
        mj.mj_resetDataKeyframe(base,dat,base.key('home').id)
        home_qpos=dat.qpos[:9].copy()
        scenes={'cube':cube_scene,'cylinder':cylinder_scene,'sphere':local_xml}
        models={k:mj.MjModel.from_xml_path(str(v)) for k,v in scenes.items()}
        q0={k:models[k].qpos0.copy() for k in LABELS}
        for shape,m in models.items():
            require(m.nq==16 and m.nu==8 and m.nv==15,'Unexpected model dimensions: '+shape)
            expect={'cube':mj.mjtGeom.mjGEOM_BOX,'cylinder':mj.mjtGeom.mjGEOM_CYLINDER,'sphere':mj.mjtGeom.mjGEOM_SPHERE}[shape]
            require(int(m.geom_type[m.geom('stage3_cube_geom').id])==int(expect),'Unexpected geom type: '+shape)
            require(int(m.joint('stage3_cube_free').qposadr[0])==9,'Object free joint mapping changed: '+shape)
        red=[models[s].geom_rgba[models[s].geom('stage3_cube_geom').id].copy() for s in LABELS]
        require(all(np.allclose(red[0],x,atol=1e-6) for x in red[1:]),'Class color differs')
        anchor=q0['cube'][9:12].copy()
        require(all(np.linalg.norm(q0[s][9:12]-anchor)<.003 for s in LABELS),
                'Object initial position mismatch')
        require(np.isclose(models['sphere'].geom_size[models['sphere'].geom('stage3_cube_geom').id][0],.02),
                'Sphere radius is not 20mm')
        print('SPHERE_GEOMETRY_40MM: PASS',flush=True)
        print('THREE_CLASSES_SAME_RED: PASS',flush=True)

        render=mj.Renderer(models['sphere'],height=256,width=256)
        paths={s:{l:[] for l in LABELS} for s in COUNTS}
        manifest=[]
        try:
            def shot(dx,dy,yaw,az,el,exposure):
                model=models['sphere'];v=mj.MjData(model)
                v.qpos[:9]=home_qpos
                v.qpos[9:12]=q0['sphere'][9:12]+np.array((dx,dy,0.))
                rot=np.array((math.cos(yaw/2),0.,0.,math.sin(yaw/2)))
                v.qpos[12:16]=quat_mul(rot,q0['sphere'][12:16])
                mj.mj_forward(model,v)
                cam=mj.MjvCamera();mj.mjv_defaultFreeCamera(model,cam)
                cam.lookat[:]=anchor
                cam.azimuth=az;cam.elevation=el;cam.distance=.285
                render.update_scene(v,camera=cam)
                im=Image.fromarray(np.asarray(render.render()).copy(),mode='RGB')
                if abs(exposure-1.)>1e-4:
                    im=ImageEnhance.Brightness(im).enhance(exposure)
                return im
            preview=shot(0,0,0,52.,-42.,1.)
            preview.save(output/'preview_sphere.png')
            require(features(preview).shape==(1672,),'Sphere image foreground/feature preflight failed')
            print('SPHERE_CAMERA_PREFLIGHT: PASS',flush=True)
            for split,count in COUNTS.items():
                rng=np.random.default_rng(SEEDS[split])
                for i in range(count):
                    dx=float(rng.uniform(-.009,.009) if split=='train' else rng.uniform(-.006,.006))
                    dy=float(rng.uniform(-.009,.009) if split=='train' else rng.uniform(-.006,.006))
                    yaw=float(rng.uniform(-.8,.8) if split=='train' else rng.uniform(-.55,.55))
                    az=float(52+(rng.uniform(-10,10) if split=='train' else rng.uniform(-7,7)))
                    el=float(-42+(rng.uniform(-7,7) if split=='train' else rng.uniform(-5,5)))
                    exposure=float(rng.uniform(.82,1.18) if split=='train' else rng.uniform(.88,1.12))
                    fn=f'{split}_{i:03d}.png'
                    spherepath=output/'dataset'/split/'sphere'/fn
                    spherepath.parent.mkdir(parents=True,exist_ok=True)
                    shot(dx,dy,yaw,az,el,exposure).save(spherepath)
                    for cls in LABELS:
                        p=(ai_base/'dataset'/split/cls/fn) if cls!='sphere' else spherepath
                        require(p.is_file(),'Missing source AI image: '+str(p))
                        paths[split][cls].append(p)
                        manifest.append([split,cls,i,str(p),dx,dy,yaw,az,el,exposure])
                print('IMAGE_CAPTURE_AND_REUSE:',split,'COUNT:',count*3,'PASS',flush=True)
        finally:
            render.close()
        with (output/'image_manifest_3class.csv').open('w',encoding='utf-8',newline='') as f:
            w=csv.writer(f)
            w.writerow(['split','class','index','image_path','dx_m','dy_m','yaw_rad','azimuth_deg','elevation_deg','exposure'])
            w.writerows(manifest)
        sets={}
        for split in COUNTS:
            xx=[];yy=[]
            for label,cls in enumerate(LABELS):
                for p in paths[split][cls]:
                    with Image.open(p) as im: xx.append(features(im))
                    yy.append(label)
            sets[split]=(np.vstack(xx),np.asarray(yy,dtype=int))
            expected=COUNTS[split]*3
            require(sets[split][0].shape==(expected,1672),'Wrong dataset shape: '+split)
        train_x,train_y=sets['train']
        val_x,val_y=sets['val']
        test_x,test_y=sets['test']
        candidates=[]
        for c in (.5,2.,8.,32.):
            for gamma in ('scale',.001,.005):
                estimator=make_pipeline(StandardScaler(),SVC(kernel='rbf',C=c,gamma=gamma,random_state=51))
                estimator.fit(train_x,train_y)
                yp=estimator.predict(val_x)
                cm=confusion_matrix(val_y,yp,labels=(0,1,2))
                recalls=[float(cm[k,k]/max(1,cm[k].sum())) for k in range(3)]
                candidates.append({'C':c,'gamma':gamma,'val_accuracy':float(accuracy_score(val_y,yp)),
                                   'min_recall':min(recalls)})
        best=max(candidates,key=lambda d:(d['val_accuracy'],d['min_recall'],-d['C'],
                                          -(0 if d['gamma']=='scale' else float(d['gamma']))))
        val_model=make_pipeline(StandardScaler(),SVC(kernel='rbf',C=best['C'],gamma=best['gamma'],random_state=51))
        val_model.fit(train_x,train_y)
        validation_cm=confusion_matrix(val_y,val_model.predict(val_x),labels=(0,1,2))
        val_acc=float(best['val_accuracy'])
        val_recall=[float(validation_cm[k,k]/max(1,validation_cm[k].sum())) for k in range(3)]
        print('MODEL_SELECTION_VALIDATION_ONLY: PASS',flush=True)
        print('VALIDATION_ACCURACY:',f'{val_acc:.4f}',flush=True)
        print('VALIDATION_CLASS_RECALL:',json.dumps([round(x,4) for x in val_recall]),flush=True)
        report.update(train_count=len(train_y),validation_count=len(val_y),test_count=len(test_y),
                      val_accuracy=val_acc,val_recall=val_recall,best_hyperparams=best,
                      validation_model_selection=candidates)
        require(val_acc>=.95 and min(val_recall)>=.95,
                'Three-class validation under 95 percent: no final test evaluated')

        # Held-out test is evaluated only once, after model selection and refit.
        model=make_pipeline(StandardScaler(),SVC(kernel='rbf',C=best['C'],gamma=best['gamma'],
                                                  probability=True,random_state=51))
        model.fit(np.vstack((train_x,val_x)),np.r_[train_y,val_y])
        predictions=model.predict(test_x)
        matrix=confusion_matrix(test_y,predictions,labels=(0,1,2))
        test_acc=float(accuracy_score(test_y,predictions))
        test_recall=[float(matrix[k,k]/max(1,matrix[k].sum())) for k in range(3)]
        report.update(test_accuracy=test_acc,test_recall=test_recall,confusion_matrix=matrix.tolist())
        print('HELDOUT_TEST_EVALUATED_ONCE: PASS',flush=True)
        print('HELDOUT_TEST_ACCURACY:',f'{test_acc:.4f}',flush=True)
        print('HELDOUT_TEST_CONFUSION_MATRIX:',json.dumps(matrix.tolist()),flush=True)
        print('HELDOUT_CLASS_RECALL:',json.dumps([round(x,4) for x in test_recall]),flush=True)
        require(accuracy_gate(val_acc,test_acc,test_recall) and min(val_recall)>=.95,
                'Three-class >=95 percent accuracy/recall gates not met')
        model_path=output/'sphere_3class_svm.joblib'
        bundle={'pipeline':model,'labels':LABELS,'feature_version':'stage5_redmask_shape_v2',
                'image_size':[256,256],'input_kind':'RGB image pixels',
                'confidence_threshold':.60}
        joblib.dump(bundle,model_path)
        for label,cls in enumerate(LABELS):
            probe=output/('probe_'+('abc'[label])+'.png')
            shutil.copyfile(paths['test'][cls][0],probe)
            infer=int(model.predict(features(Image.open(probe)).reshape(1,-1))[0])
            require(infer==label,'Blind 3-class inference mismatch: '+cls)
            p=model.predict_proba(features(Image.open(probe)).reshape(1,-1))[0]
            conf=float(p[infer])
            print('BLIND_PROBE:',probe.name,'PREDICTION:',LABELS[infer],
                  'CONFIDENCE:',round(conf,4),flush=True)
        for p,oldhash in protected.items():
            require(sha(p)==oldhash,'Protected evidence modified: '+str(p))
        print('PROTECTED_BASELINE_INTEGRITY: PASS',flush=True)
        print('SPHERE_PHYSICS_GRASP: NOT_TESTED',flush=True)
        print('SPHERE_AI_ROBOT_INTEGRATION: NOT_TESTED',flush=True)
        print('THREE_CLASS_AI_95_GATE: PASS',flush=True)
        report.update(status='PASS',model_path=str(model_path),three_class_image_only=True,
                      sphere_grasp=False,sphere_sort=False,original_two_class_model_modified=False)
        print('OP010S_RESULT: PASS',flush=True)
    except Exception as exc:
        report.update(status='FAIL',failure=str(exc))
        traceback.print_exc()
        print('OP010S_RESULT: FAIL',flush=True)
        raise
    finally:
        (output/'sphere_threeclass_report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
        print('REPORT_SAVED:',output/'sphere_threeclass_report.json',flush=True)
        print('OUTPUT_DIRECTORY:',output,flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--selftest',action='store_true')
    args=parser.parse_args()
    root=args.root.resolve()
    if args.selftest:
        selftest(root)
        return 0
    require(args.out is not None,'--out path required')
    try:
        selftest(root)
        run(root,args.out)
        return 0
    except Exception as exc:
        print('OP010S_ERROR:',type(exc).__name__,str(exc),flush=True)
        return 1


if __name__=='__main__':
    sys.exit(main())
