#!/usr/bin/env python3
"""OP008A: train and evaluate an image-only cube/cylinder classifier on MuJoCo camera frames.

Simulation only. Stage 1-4 files and the official model are read-only.  No motion,
control publication, step simulation, or hidden access to object type at inference.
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


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def features(image):
    """Object shape features computed only from RGB image pixels, with no label or geometry input.

    The red mask locates the foreground.  Classification is learned by SVM; there
    is no hand-coded cube/cylinder decision rule.  Both object classes use red.
    """
    import numpy as np
    from PIL import Image
    if not isinstance(image, Image.Image):
        image=Image.fromarray(np.asarray(image,dtype=np.uint8))
    image=image.convert('RGB')
    w,h=image.size
    check(min(w,h)>=128,'Image too small')
    rgb=np.asarray(image,dtype=np.float32)
    r,g,bl=rgb[:,:,0],rgb[:,:,1],rgb[:,:,2]
    mask=(r>70)&(r>1.30*g)&(r>1.18*bl)&((r-g)>30)
    yy,xx=np.nonzero(mask)
    check(len(xx)>=100,'Red object segmentation failed; no valid image-only inference')
    x0,x1=int(xx.min()),int(xx.max()+1)
    y0,y1=int(yy.min()),int(yy.max()+1)
    bw,bh=x1-x0,y1-y0
    side=max(16,int(math.ceil(max(bw,bh)*1.30)))
    cx=(x0+x1)/2;cy=(y0+y1)/2
    left=int(round(cx-side/2));top=int(round(cy-side/2))
    bounds=(left,top,left+side,top+side)
    mask_image=Image.fromarray(np.uint8(mask)*255,mode='L')
    local=np.asarray(mask_image.crop(bounds).resize((48,48),Image.Resampling.BILINEAR),dtype=np.float32)/255.
    red_img=Image.fromarray(np.uint8(np.clip(rgb[:,:,0],0,255)),mode='L')
    red_local=np.asarray(red_img.crop(bounds).resize((32,32),Image.Resampling.BILINEAR),dtype=np.float32)/255.
    # RGB brightness contributes only inside the detected red silhouette.
    shape32=np.asarray(mask_image.crop(bounds).resize((32,32),Image.Resampling.BILINEAR),dtype=np.float32)/255.
    shading32=(red_local*shape32).reshape(16,2,16,2).mean(axis=(1,3))
    gx=np.zeros_like(local);gy=np.zeros_like(local)
    gx[:,1:-1]=local[:,2:]-local[:,:-2]
    gy[1:-1,:]=local[2:,:]-local[:-2,:]
    mag=np.sqrt(gx*gx+gy*gy)
    angle=np.mod(np.arctan2(gy,gx),np.pi)
    bins=np.minimum(8,np.floor(angle*(9/np.pi)).astype(np.int32))
    hist=np.zeros((6,6,9),dtype=np.float32)
    for row in range(6):
        for col in range(6):
            sub_bins=bins[row*8:(row+1)*8,col*8:(col+1)*8].reshape(-1)
            sub_mag=mag[row*8:(row+1)*8,col*8:(col+1)*8].reshape(-1)
            h9=np.bincount(sub_bins,weights=sub_mag,minlength=9).astype(np.float32)
            hist[row,col]=h9/(float(np.linalg.norm(h9))+1.e-5)
    profiles=np.r_[shape32.mean(axis=0),shape32.mean(axis=1)].astype(np.float32)
    geom=np.asarray((float(bw/bh),float(mask.sum()/(bw*bh)),float(bw/w),float(bh/h)),dtype=np.float32)
    vector=np.concatenate((hist.reshape(-1),shape32.reshape(-1),shading32.reshape(-1),profiles,geom)).astype(np.float32)
    check(vector.shape==(1672,) and bool(np.isfinite(vector).all()),'Feature vector invalid')
    return vector


def selftest():
    import numpy as np
    from PIL import Image, ImageDraw
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    # This checks the feature/classifier code. It is NOT the MuJoCo physics/camera acceptance test.
    train=[]; y=[]
    for lab in (0,1):
        for j in range(8):
            im=Image.new('RGB',(256,256),(70,80,90))
            d=ImageDraw.Draw(im)
            if lab==0: d.rectangle((96+j%3,98,155+j%3,157),fill=(220,45,35))
            else: d.ellipse((96+j%3,98,155+j%3,157),fill=(220,45,35))
            train.append(features(im)); y.append(lab)
    model=make_pipeline(StandardScaler(), SVC(kernel='rbf',C=6.0,gamma='scale',probability=True,random_state=51))
    model.fit(np.vstack(train),np.asarray(y,dtype=int))
    check(np.array_equal(model.predict(np.vstack(train)),np.asarray(y)),'Classifier offline test failed')
    print('FEATURE_ONLY_SELFTEST: PASS',flush=True)
    print('CLASSIFIER_OFFLINE_SELFTEST: PASS',flush=True)
    print('FEATURE_LENGTH: 1672',flush=True)


def quat_mul(a,b):
    import numpy as np
    aw,ax,ay,az=a; bw,bx,by,bz=b
    return np.array((aw*bw-ax*bx-ay*by-az*bz,
                     aw*bx+ax*bw+ay*bz-az*by,
                     aw*by-ax*bz+ay*bw+az*bx,
                     aw*bz+ax*by-ay*bx+az*bw),dtype=float)


def collect(root, out):
    import numpy as np
    import mujoco as mj
    from PIL import Image, ImageEnhance, ImageDraw
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
    import joblib

    check(sys.version_info[:2]==(3,13),'Expected the existing project Python 3.13')
    check(mj.__version__=='3.14.0','Expected MuJoCo 3.14.0 from Stage 1')
    root=root.resolve(); out=out.resolve()
    check(not out.exists(),'Output directory already exists; refusal to overwrite')
    out.mkdir(parents=True)
    report={'result':'FAIL','stage':5,'operation':'OP008A','simulation_only':True,'ai_method':'SVC-RBF shape mask v2','ai_input':'RGB camera pixels only','ai_integrated_with_motion':False}
    protected={}
    try:
        base_dir=root/'assets'/'mujoco_menagerie'/'franka_emika_panda'
        base_scene=base_dir/'scene.xml'
        original=root/'stage4'/'code'/'stage4_pick_place.py'
        revision4=root/'stage4'/'code'/'stage4_pick_place_recovery_d.py'
        stage4dir=root/'stage4'/'outputs'
        cube_dir=stage4dir/'OP007_20261121_174808_08d1adaf'/'cube'
        cylinder_dir=stage4dir/'OP007D_20261121_180139_c7f98f3b'/'cylinder'
        summary=stage4dir/'OP007D_20261121_180139_c7f98f3b'/'stage4_summary.json'
        files=[original,revision4,base_scene,summary]
        for shape,p in [('cube',cube_dir),('cylinder',cylinder_dir)]:
            files.extend([p/'scene_copy'/'scene.xml',p/'scene_copy'/'panda.xml',p/'stage4_pick_place_report.json',p/('stage4_'+shape+'_pick_place.mp4')])
        for p in files:
            check(p.is_file(), 'Required protected Stage4 file missing: '+str(p))
            protected[str(p)]=digest(p)
        check(digest(original)=='324a5b0fe13585f80a64b0a74ee31efccdc8731262ea36f8ce1d41a3114af8a3','Original Stage4 source SHA256 mismatch')
        check(digest(revision4)=='8e94a46c976c0a75b5b5990d5837d75de5504dcf03d2ce576fe5fc2779c25d77','Successful Stage4 recovery source SHA256 mismatch')
        summary_data=json.loads(summary.read_text(encoding='utf-8'))
        check(summary_data.get('result')=='PASS','Stage4 combined success report missing')
        for shape,p in [('cube',cube_dir),('cylinder',cylinder_dir)]:
            evidence=json.loads((p/'stage4_pick_place_report.json').read_text(encoding='utf-8'))
            check(evidence.get('result')=='PASS' and evidence.get('shape')==shape,'Prior '+shape+' success evidence invalid')
        print('STAGE4_TWO_SHAPES_EVIDENCE: PASS',flush=True)
        print('PROTECTED_STAGE4_FILES: '+str(len(protected)),flush=True)
        prior_root=root/'stage5'/'outputs'
        prior_candidates=sorted(prior_root.glob('OP008_*'),key=lambda p:p.name,reverse=True)
        prior_ok=False
        for prev in prior_candidates:
            report_file=prev/'stage5_ai_report.json'
            if report_file.is_file():
                previous=json.loads(report_file.read_text(encoding='utf-8'))
                if previous.get('result')=='FAIL' and 'accuracy gates' in str(previous.get('failure','')):
                    check((prev/'dataset'/'train'/'cube').is_dir(),'Prior training images missing')
                    prior_ok=True
                    print('PREVIOUS_OP008_FAILURE: VERIFIED',flush=True)
                    print('PREVIOUS_OP008_OUTPUT: '+str(prev),flush=True)
                    break
        check(prior_ok,'Expected prior OP008 accuracy failure not found; stop before writing outputs')
        oldstage=root/'stage5'/'code'/'stage5_ai_camera.py'
        check(oldstage.is_file() and digest(oldstage)=='a57e583a2839d3a88fee27121ffebf80af8b4e0e9695eae65ab36171c824b197','OP008 original source changed')
        protected[str(oldstage)]=digest(oldstage)

        base=mj.MjModel.from_xml_path(str(base_scene)); data_base=mj.MjData(base)
        mj.mj_resetDataKeyframe(base,data_base,base.key('home').id)
        home_qpos=data_base.qpos[:9].copy()
        scenes={'cube':cube_dir/'scene_copy'/'scene.xml', 'cylinder':cylinder_dir/'scene_copy'/'scene.xml'}
        models={s:mj.MjModel.from_xml_path(str(scene)) for s,scene in scenes.items()}
        q0={s:models[s].qpos0.copy() for s in models}
        for shape,m in models.items():
            check(m.nq==16 and m.nu==8 and m.nv==15,'Augmented model dimensions differ: '+shape)
            expected_type=mj.mjtGeom.mjGEOM_BOX if shape=='cube' else mj.mjtGeom.mjGEOM_CYLINDER
            check(int(m.geom_type[m.geom('stage3_cube_geom').id])==int(expected_type),'Object geometry unexpected: '+shape)
            check(m.joint('stage3_cube_free').qposadr[0]==9,'Object joint address changed: '+shape)
            check(len(m.geom_rgba[m.geom('stage3_cube_geom').id])==4,'Missing object color')
        rgba=[models[s].geom_rgba[models[s].geom('stage3_cube_geom').id][:3] for s in ('cube','cylinder')]
        check(np.allclose(rgba[0],rgba[1],atol=1e-5),'Shapes have different colors; not a shape-only task')
        anchor=q0['cube'][9:12].copy()
        check(np.linalg.norm(anchor-q0['cylinder'][9:12])<.003,'Object initial positions differ too much')
        check(.2<float(anchor[0])<.9 and .2<float(anchor[2])<.9,'Unexpected object camera region')
        print('SAME_COLOR_FOR_BOTH_SHAPES: PASS',flush=True)
        print('CAMERA_LOOKAT_M:',anchor.tolist(),flush=True)
        # The same fixed world-space virtual camera is used for BOTH shapes, with no label-based camera selection.
        rngs={'train':np.random.default_rng(34081), 'val':np.random.default_rng(34082), 'test':np.random.default_rng(34083)}
        counts={'train':80,'val':20,'test':30}
        labels=('cube','cylinder')
        manifest=[]; datasets={s:([],[]) for s in counts}
        renderers={}
        try:
            for shape,m in models.items():
                renderers[shape]=mj.Renderer(m,height=256,width=256)
            def shot(shape,dx,dy,yaw,az,el,exposure):
                m=models[shape]; v=mj.MjData(m)
                v.qpos[:9]=home_qpos
                v.qpos[9:12]=q0[shape][9:12]+np.array((dx,dy,0.))
                qq=np.array((math.cos(yaw/2),0.,0.,math.sin(yaw/2)))
                v.qpos[12:16]=quat_mul(qq,q0[shape][12:16])
                mj.mj_forward(m,v)
                cam=mj.MjvCamera(); mj.mjv_defaultFreeCamera(m,cam)
                cam.lookat[:]=anchor
                cam.azimuth=float(az); cam.elevation=float(el); cam.distance=.285
                renderers[shape].update_scene(v,camera=cam)
                im=Image.fromarray(np.asarray(renderers[shape].render()).copy(),mode='RGB')
                if abs(exposure-1.)>1.e-4: im=ImageEnhance.Brightness(im).enhance(float(exposure))
                return im
            # Preflight: object visibility and class-specific camera pixels. Fail closed if images are blank/occluded.
            samples={shape:shot(shape,0,0,0,52.,-42.,1.) for shape in labels}
            for shape,im in samples.items():
                im.save(out/('preview_'+shape+'.png'))
                rgb=np.asarray(im.convert('RGB'),dtype=np.uint8)[28:228,28:228]
                redmask=(rgb[:,:,0].astype(float)>rgb[:,:,1]*1.35)&(rgb[:,:,0].astype(float)>rgb[:,:,2]*1.2)&(rgb[:,:,0]>70)
                area=int(redmask.sum())
                print('PREVIEW_OBJECT_RED_PIXELS:',shape,area,flush=True)
                check(area>=40,'Object not sufficiently visible in '+shape+' camera preview; inspect preview image')
            difference=float(np.abs(np.asarray(samples['cube'],dtype=float)-np.asarray(samples['cylinder'],dtype=float)).mean())
            print('CAMERA_CLASS_MEAN_ABS_DIFF:',round(difference,3),flush=True)
            check(difference>.30,'Cube and cylinder camera frames indistinguishable; inspect previews')
            print('CAMERA_SCENE_PREFLIGHT: PASS',flush=True)
            for split,count in counts.items():
                rng=rngs[split]
                # Use the same random camera/pose parameters for both classes in each index.
                # This prevents class-label leakage via background, angle, or sampling schedule.
                for i in range(count):
                    dx=float(rng.uniform(-.009,.009) if split=='train' else rng.uniform(-.006,.006))
                    dy=float(rng.uniform(-.009,.009) if split=='train' else rng.uniform(-.006,.006))
                    yaw=float(rng.uniform(-.8,.8) if split=='train' else rng.uniform(-.55,.55))
                    az=float(52+(rng.uniform(-10,10) if split=='train' else rng.uniform(-7,7)))
                    el=float(-42+(rng.uniform(-7,7) if split=='train' else rng.uniform(-5,5)))
                    exposure=float(rng.uniform(.82,1.18) if split=='train' else rng.uniform(.88,1.12))
                    for shape in labels:
                        im=shot(shape,dx,dy,yaw,az,el,exposure)
                        folder=out/'dataset'/split/shape
                        folder.mkdir(parents=True,exist_ok=True)
                        path=folder/(f'{split}_{i:03d}.png')
                        im.save(path)
                        manifest.append((split,shape,i,str(path.relative_to(out)),round(dx,6),round(dy,6),round(yaw,6),round(az,3),round(el,3),round(exposure,3)))
                        datasets[split][0].append(features(im))
                        datasets[split][1].append(labels.index(shape))
                print('IMAGE_CAPTURE:',split,'COUNT:',2*count,'PASS',flush=True)
        finally:
            for r in renderers.values(): r.close()
        with (out/'image_manifest_v2.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f);w.writerow(['split','true_class','index','relative_file','dx_m','dy_m','yaw_rad','camera_azimuth_deg','camera_elevation_deg','brightness_factor']);w.writerows(manifest)
        train_x=np.vstack(datasets['train'][0]);train_y=np.array(datasets['train'][1],dtype=int)
        val_x=np.vstack(datasets['val'][0]);val_y=np.array(datasets['val'][1],dtype=int)
        test_x=np.vstack(datasets['test'][0]);test_y=np.array(datasets['test'][1],dtype=int)
        check(train_x.shape==(160,1672) and val_x.shape==(40,1672) and test_x.shape==(60,1672),'Dataset split/count incorrect')
        # Select model using validation ONLY.  The independent held-out test remains unobserved until final acceptance.
        choices=[]
        for c in (0.5,2.,8.,32.):
            for gamma in ('scale',.001,.005):
                candidate=make_pipeline(StandardScaler(),SVC(kernel='rbf',C=c,gamma=gamma,random_state=51))
                candidate.fit(train_x,train_y)
                yp=candidate.predict(val_x)
                cmv=confusion_matrix(val_y,yp,labels=[0,1])
                rv=[float(cmv[k,k]/max(1,cmv[k].sum())) for k in (0,1)]
                accuracy=float(accuracy_score(val_y,yp))
                choices.append({'C':c,'gamma':gamma,'accuracy':accuracy,'min_recall':min(rv)})
        # Deterministic tie-breaker and simple model favored if otherwise identical.
        chosen=max(choices,key=lambda x:(x['accuracy'],x['min_recall'],-x['C'],-(0 if x['gamma']=='scale' else float(x['gamma']))))
        val_acc=float(chosen['accuracy'])
        print('MODEL_SELECTION_VALIDATION_ONLY: PASS',flush=True)
        print('VALIDATION_ACCURACY:',f'{val_acc:.4f}',flush=True)
        print('SELECTED_HYPERPARAMETERS:',json.dumps(chosen),flush=True)
        report.update(train_count=160,validation_count=40,heldout_test_count=60,validation_accuracy=val_acc,validation_model_selection=choices,selected_hyperparameters=chosen,final_test_seed=34083)
        check(val_acc>=.90 and chosen['min_recall']>=.80,'Validation accuracy gates not met; held-out test NOT evaluated')
        # Refit on train+validation, after selection; no final-test images or labels are used in fitting.
        pipeline=make_pipeline(StandardScaler(),SVC(kernel='rbf',C=chosen['C'],gamma=chosen['gamma'],probability=True,random_state=51))
        pipeline.fit(np.vstack((train_x,val_x)),np.r_[train_y,val_y])
        test_pred=pipeline.predict(test_x)
        test_acc=float(accuracy_score(test_y,test_pred))
        confusion=confusion_matrix(test_y,test_pred,labels=[0,1]);recall=[float(confusion[k,k]/max(1,confusion[k].sum())) for k in range(2)]
        probabilities=pipeline.predict_proba(test_x)
        print('HELDOUT_TEST_EVALUATED_ONCE: PASS',flush=True)
        print('HELDOUT_TEST_ACCURACY:',f'{test_acc:.4f}',flush=True)
        print('HELDOUT_TEST_CONFUSION_MATRIX:',json.dumps(confusion.tolist()),flush=True)
        print('HELDOUT_CLASS_RECALL:',json.dumps([round(x,4) for x in recall]),flush=True)
        report.update(heldout_test_accuracy=test_acc,heldout_confusion_matrix=confusion.tolist(),heldout_class_recall=recall)
        with (out/'heldout_predictions_v2.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f);w.writerow(['sample','true_class_evaluation_only','predicted_class','confidence','pass_threshold_0_60'])
            for i,(truth,pred,proba) in enumerate(zip(test_y,test_pred,probabilities)):
                conf=float(proba[int(pred)]);w.writerow([i,labels[truth],labels[int(pred)],round(conf,6),int(conf>=.60)])
        # Test files use neutral names; production inference never receives true labels or 3D geometry.
        blind_paths=[]
        for shape in labels:
            src=out/'dataset'/'test'/shape/'test_000.png'
            dst=out/('probe_v2_'+('a' if shape=='cube' else 'b')+'.png')
            shutil.copyfile(src,dst);blind_paths.append(dst)
        modelpath=out/'stage5_ai_model_v2.joblib'
        pack={'pipeline':pipeline,'labels':labels,'feature_version':'stage5_redmask_shape_v2','image_size':[256,256], 'input_kind':'RGB image pixels','confidence_threshold':.60}
        joblib.dump(pack,modelpath)
        check(modelpath.stat().st_size>1000,'Model save failed')
        for i,p in enumerate(blind_paths):
            loaded=joblib.load(modelpath)
            ft=features(Image.open(p)).reshape(1,-1)
            pred=int(loaded['pipeline'].predict(ft)[0]);prob=loaded['pipeline'].predict_proba(ft)[0];conf=float(prob[pred])
            print('BLIND_PROBE:',p.name,'PREDICTION:',labels[pred],'CONFIDENCE:',round(conf,4),flush=True)
            expected=int(pipeline.predict(features(Image.open(p)).reshape(1,-1))[0])
            check(pred==expected,'Saved model or feature pipeline prediction changed')
        check(test_acc>=.90 and min(recall)>=.80, 'Image-only AI accuracy gates not met; Stage 5 not PASS')
        print('ACCURACY_GATES: PASS',flush=True)
        # The confidence threshold will be handled by an independent STOP decision in Stage 6.
        report.update(result='PASS',mujoco_version=mj.__version__,sklearn_model='SVC(rbf)',heldout_test_accuracy=test_acc,heldout_confusion_matrix=confusion.tolist(),heldout_class_recall=recall,model_path=str(modelpath),preview_paths={s:str(out/('preview_'+s+'.png')) for s in labels},source_scenes={s:str(p) for s,p in scenes.items()},test_labels_never_model_input=True,label_free_inference_probe=True,threshold=.60)
        print('IMAGE_ONLY_AI_TRAINING: PASS',flush=True)
        print('UNSEEN_IMAGE_INFERENCE: PASS',flush=True)
        print('NO_LABEL_LEAKAGE_IN_MODEL_INPUT: PASS',flush=True)
        for p,hash_before in protected.items():check(digest(Path(p))==hash_before,'Protected Stage4 artifact changed: '+p)
        print('PROTECTED_STAGE4_INTEGRITY: PASS',flush=True)
        print('AI_INFERENCE_IN_ROBOT_CONTROL: NOT_INTEGRATED',flush=True)
        print('OP008A_RESULT: PASS',flush=True)
        print('STAGE5_RESULT: PASS',flush=True)
    except Exception as exc:
        report.update(result='FAIL',failure=str(exc))
        traceback.print_exc()
        print('STAGE5_RESULT: BLOCKED',flush=True)
        print('OP008A_RESULT: FAIL',flush=True)
        raise
    finally:
        (out/'stage5_ai_report_v2.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
        print('REPORT_SAVED:',out/'stage5_ai_report_v2.json',flush=True)
        print('OUTPUT_DIRECTORY:',out,flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--selftest',action='store_true')
    args=parser.parse_args()
    if args.selftest:
        selftest();return 0
    check(args.root is not None and args.out is not None,'Paths required')
    try:
        selftest()
        collect(args.root,args.out)
        return 0
    except Exception:
        return 1

if __name__=='__main__':
    sys.exit(main())
