#!/usr/bin/env python3
"""OP011S-R1: optional sphere physical grasp/lift, sandbox-only. No hardware IO."""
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


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def smooth(t):
    return t*t*(3-2*t)


def selftest():
    assert smooth(0) == 0 and smooth(1) == 1
    assert abs(smooth(.5)-.5) < 1e-12
    assert all(0 <= smooth(i/100) <= 1 for i in range(101))
    print('TRAJECTORY_OFFLINE_TEST: PASS', flush=True)
    from types import SimpleNamespace
    class MockModel:
        def __init__(self, count=1, kind=3, targets=(7,8)):
            self.neq=count
            self.eq_type=[kind]
            self.eq_obj1id=[targets[0]]
            self.eq_obj2id=[targets[1]]
        def joint(self,name):
            return SimpleNamespace(id={'finger_joint1':7,'finger_joint2':8}[name])
    mj_mock=SimpleNamespace(mjtEq=SimpleNamespace(mjEQ_JOINT=3))
    original=MockModel()
    verify_sphere_unconstrained(MockModel(),original,mj_mock)
    for bad in (MockModel(count=2),MockModel(kind=1),MockModel(targets=(7,9))):
        try:
            verify_sphere_unconstrained(bad,original,mj_mock)
        except RuntimeError:
            continue
        raise AssertionError('Invalid equality constraint was accepted')
    print('EQUALITY_TARGET_OFFLINE_TESTS: 4/4 PASS',flush=True)


def verify_sphere_unconstrained(m, baseline, mj):
    # The official Panda model already couples the two finger joints with an
    # equality constraint. Check its targets, not just the number of constraints.
    require(int(m.neq) == int(baseline.neq) == 1,
            'Unexpected equality constraint count')
    expected_type = int(mj.mjtEq.mjEQ_JOINT)
    for model in (baseline, m):
        require(int(model.eq_type[0]) == expected_type,
                'Unexpected equality constraint type')
        expected_fingers = {
            int(model.joint('finger_joint1').id),
            int(model.joint('finger_joint2').id),
        }
        targets = {int(model.eq_obj1id[0]), int(model.eq_obj2id[0])}
        require(targets == expected_fingers,
                'Equality constraint targets differ from the two Panda fingers')
    # No equality constraint can reference the sphere when the only equality
    # targets the pre-existing finger joints.
    print('ORIGINAL_FINGER_COUPLING_CONSTRAINT: PASS',flush=True)
    print('SPHERE_EQUALITY_ATTACHMENT: NONE',flush=True)


def run(root, out):
    import numpy as np
    import mujoco as mj
    import imageio.v2 as imageio
    from PIL import Image
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(root/'stage2'/'code'))
    from stage2_gripper_physics import guard_command, guard_selftests
    selftest()
    guard_selftests()
    require(sys.version_info[:2] == (3, 13), 'Unexpected Python version')
    require(mj.__version__ == '3.14.0', 'Unexpected MuJoCo version')
    old = root/'stage2'/'code'/'stage2_gripper_physics.py'
    baseline = '752e7b0a32d4bebef7f56f3c7154c56e7a1f64580a44af6ed427cb6c3b8e6d34'
    require(digest(old) == baseline, 'Stage2 source changed')
    report2 = json.loads((root/'stage2'/'outputs'/'stage2_gripper_physics_report.json').read_text(encoding='utf-8'))
    op010s=root/'stage5sphere'/'outputs'/'OP010S_20261123_184532_818dafbf'
    reportpath=op010s/'sphere_threeclass_report.json'
    ai3=op010s/'sphere_3class_svm.joblib'
    local_sphere_scene=op010s/'sphere_scene_copy'/'scene.xml'
    require(all(p.is_file() for p in (reportpath,ai3,local_sphere_scene)), 'OP010S 3-class baseline missing')
    r3=json.loads(reportpath.read_text(encoding='utf-8'))
    require(r3.get('status')=='PASS' and r3.get('sphere_grasp') is False, 'Unexpected OP010S baseline result')
    require(r3.get('test_accuracy',0)>=.95 and min(r3.get('test_recall',[0]))>=.95, '3-class AI 95 percent gate not confirmed')
    protected_sphere={p:digest(p) for p in (reportpath,ai3,local_sphere_scene)}
    stage3src=root/'stage3'/'code'/'stage3_grasp.py'
    require(stage3src.is_file() and digest(stage3src)=='87eb6ec2003f3e8667a5d25fdbabe9ff4268226b0299b81cecb6f756cc11638a','Stage3 source integrity failed')
    print('PREVIOUS_3CLASS_AI: PASS',flush=True)
    print('ORIGINAL_STAGE3_SOURCE_INTEGRITY: PASS',flush=True)
    require(report2['physics_actuation'] == 'PASS' and report2['physics_timeout_hold'] == 'PASS', 'Stage2 evidence missing')
    src = root/'assets'/'mujoco_menagerie'/'franka_emika_panda'
    scene = src/'scene.xml'; panda = src/'panda.xml'
    files = {p: digest(p) for p in src.rglob('*') if p.is_file()}
    print('PREVIOUS_STAGE_EVIDENCE: PASS', flush=True)
    base = mj.MjModel.from_xml_path(str(scene)); d = mj.MjData(base)
    require(base.nq == 9 and base.nv == 9 and base.nu == 8, 'Unexpected model dimensions')
    key = base.key('home').id
    mj.mj_resetDataKeyframe(base, d, key); mj.mj_forward(base, d)
    qhome = d.qpos.copy(); chome = d.ctrl.copy()
    q = qhome[:7].copy()
    arm = [base.joint('joint'+str(i)).id for i in range(1,8)]
    require(list(base.jnt_qposadr[arm]) == list(range(7)), 'Arm joint mapping differs')
    require(list(base.jnt_dofadr[arm]) == list(range(7)), 'Arm DOF mapping differs')
    hand = base.body('hand').id
    fingers = [base.body(n).id for n in ('left_finger','right_finger')]
    pads = []
    for b in fingers:
        candidates = [i for i in range(base.ngeom) if base.geom_bodyid[i] == b and base.geom_type[i] == mj.mjtGeom.mjGEOM_BOX and base.geom_contype[i] != 0]
        require(bool(candidates), 'Finger collision pad not found')
        pads.append(max(candidates, key=lambda i: np.prod(base.geom_size[i])))
    refrot = d.xmat[hand].reshape(3,3).copy()
    center = np.mean(d.geom_xpos[pads], axis=0)
    offset = refrot.T @ (center-d.xpos[hand])
    require(refrot[2,2] < -.97, 'Home gripper not downward')
    print('HOME_GRIP_CENTER_M:', center.tolist(), flush=True)
    print('PAD_CENTER_LOCAL_M:', offset.tolist(), flush=True)
    print('GRIPPER_PAD_GEOMS:', pads, flush=True)
    # Lower the grip center by 75 mm; preserve hand orientation.
    target = center + np.array([0.,0.,-.075])
    half = .020
    extent_z = half * sum(abs(refrot[2,:]))
    table_top = float(target[2]-extent_z)
    require(table_top > .07 and target[0] > .20, 'Unsafe table placement geometry')
    lo = np.maximum(base.jnt_range[arm,0], base.actuator_ctrlrange[:7,0])+.01
    hi = np.minimum(base.jnt_range[arm,1], base.actuator_ctrlrange[:7,1])-.01
    require(np.all(q >= lo) and np.all(q <= hi), 'Home joint outside safe margin')
    def fk(q7):
        d.qpos[:] = qhome; d.qpos[:7] = q7
        mj.mj_forward(base,d)
        R = d.xmat[hand].reshape(3,3)
        return d.xpos[hand]+R@offset, R
    def ik(goal, seed):
        v = seed.copy()
        for _ in range(200):
            p,R = fk(v)
            epos = goal-p
            erot = .5*sum((np.cross(R[:,i],refrot[:,i]) for i in range(3)), np.zeros(3))
            if np.linalg.norm(epos)<.00025 and np.linalg.norm(erot)<.002:
                return v.copy()
            jp = np.zeros((3,base.nv)); jr = np.zeros_like(jp)
            mj.mj_jac(base,d,jp,jr,p,hand)
            J = np.vstack((jp[:,:7], .35*jr[:,:7])); e = np.r_[epos,.35*erot]
            dq = J.T @ np.linalg.solve(J@J.T + .003**2*np.eye(6),e)
            v = np.clip(v+np.clip(dq,-.08,.08),lo,hi)
        raise RuntimeError('IK did not converge')
    # Plan a straight Cartesian approach; reversing the path lifts the sphere.
    waypoints = [q.copy()]
    for s in np.linspace(0,1,31)[1:]:
        waypoints.append(ik(center+s*(target-center),waypoints[-1]))
    waypoints = np.asarray(waypoints)
    print('IK_PLAN: PASS', 'WAYPOINTS:',len(waypoints), flush=True)
    # Copy the official model. Edit the copy only. Remove keyframes before adding a free joint.
    local = out/'scene_copy'; shutil.copytree(src,local)
    pxml = ET.parse(local/'panda.xml'); require(pxml.getroot().tag=='mujoco','Invalid Panda XML')
    for k in pxml.getroot().findall('keyframe'): pxml.getroot().remove(k)
    pxml.write(local/'panda.xml',encoding='utf-8',xml_declaration=True)
    sxml = ET.parse(local/'scene.xml'); sr = sxml.getroot()
    require(any(x.get('file')=='panda.xml' for x in sr.findall('include')), 'Unexpected scene include')
    for k in sr.findall('keyframe'): sr.remove(k)
    world = sr.find('worldbody'); require(world is not None,'Missing worldbody')
    def textvec(v): return ' '.join(format(float(x),'.12g') for x in v)
    ET.SubElement(world,'geom',name='stage3_support',type='box',pos=textvec([target[0],target[1],table_top/2]),size=textvec([.11,.11,table_top/2]),rgba='.45 .48 .52 1',friction='1.0 .01 .001')
    quat = np.empty(4); mj.mju_mat2Quat(quat,refrot.flatten())
    sphere = ET.SubElement(world,'body',name='stage3_sphere',pos=textvec(target+np.array([0,0,.0005])),quat=textvec(quat))
    ET.SubElement(sphere,'freejoint',name='stage3_sphere_free')
    ET.SubElement(sphere,'geom',name='stage3_sphere_geom',type='sphere',size='.02',mass='.015',rgba='.9 .17 .08 1',friction='2 .015 .002',condim='4')
    sxml.write(local/'scene.xml',encoding='utf-8',xml_declaration=True)
    m = mj.MjModel.from_xml_path(str(local/'scene.xml'))
    # Runtime-only contact solver change; official Panda sources remain untouched.
    solver_before = dict(cone=int(m.opt.cone), impratio=float(m.opt.impratio), noslip_iterations=int(m.opt.noslip_iterations))
    m.opt.cone = mj.mjtCone.mjCONE_ELLIPTIC
    m.opt.impratio = 10.0
    m.opt.noslip_iterations = 3
    solver_after = dict(cone=int(m.opt.cone), impratio=float(m.opt.impratio), noslip_iterations=int(m.opt.noslip_iterations))
    require(solver_after==dict(cone=int(mj.mjtCone.mjCONE_ELLIPTIC),impratio=10.0,noslip_iterations=3), 'Contact solver setting mismatch')
    print('CONTACT_SOLVER_CONFIGURATION: PASS',flush=True)
    (out/'contact_solver_settings.json').write_text(json.dumps({'before':solver_before,'after':solver_after,'runtime_only':True},indent=2),encoding='utf-8')
    require(int(m.geom_type[m.geom('stage3_sphere_geom').id])==int(mj.mjtGeom.mjGEOM_SPHERE),'Physical object is not sphere')
    require(abs(float(m.geom_size[m.geom('stage3_sphere_geom').id,0])-.02)<1e-8,'Sphere radius mismatch')
    print('PHYSICAL_SPHERE_GEOMETRY_40MM: PASS',flush=True)
    require(m.nq==16 and m.nv==15 and m.nu==8,'Unexpected augmented model dimensions')
    require(np.allclose(m.actuator_ctrlrange,base.actuator_ctrlrange),'Actuator range changed')
    require(m.neq==base.neq,'Unexpected equality constraint added')
    sphereid=m.body('stage3_sphere').id; cg=m.geom('stage3_sphere_geom').id; table=m.geom('stage3_support').id
    fids=[m.body(n).id for n in ('left_finger','right_finger')]
    require(m.joint('stage3_sphere_free').qposadr[0]==9,'Unexpected sphere joint address')
    h=m.body('hand').id
    a=m.actuator('actuator8').id
    require(a==7 and np.allclose(m.actuator_ctrlrange[a],[0,255]),'Gripper mapping changed')
    fj=[m.joint(n).qposadr[0] for n in ('finger_joint1','finger_joint2')]
    def initial():
        v=mj.MjData(m); v.qpos[:9]=qhome; v.ctrl[:]=chome; mj.mj_forward(m,v); return v
    def unsafe_contact(v, allow_sphere):
        for c in v.contact:
            g1,g2=int(c.geom1),int(c.geom2)
            b1,b2=int(m.geom_bodyid[g1]),int(m.geom_bodyid[g2])
            if table in (g1,g2):
                other=b2 if g1==table else b1
                if other not in (0,sphereid) and c.dist<-.0002: return 'ROBOT_SUPPORT_CONTACT'
            if cg in (g1,g2):
                other=b2 if g1==cg else b1
                if other not in (0,sphereid) and (not allow_sphere or other not in fids) and c.dist<-.0002: return 'UNEXPECTED_SPHERE_CONTACT'
        return None
    check=initial()
    for q7 in waypoints:
        check.qpos[:7]=q7; mj.mj_forward(m,check)
        require(not unsafe_contact(check,False),'Preflight collision on open approach')
    print('OPEN_APPROACH_PREFLIGHT: PASS',flush=True)
    verify_sphere_unconstrained(m, base, mj)
    print('OBJECT_FREE_JOINT: PASS; ATTACHMENT_CONSTRAINT: NONE',flush=True)
    v=initial(); dt=float(m.opt.timestep); require(.0001<=dt<=.01,'Unexpected step size')
    def get_center(): return v.xpos[h]+v.xmat[h].reshape(3,3)@offset
    def forces():
        normal=[0.,0.]
        for i,c in enumerate(v.contact):
            g1,g2=int(c.geom1),int(c.geom2)
            if cg not in (g1,g2): continue
            b=int(m.geom_bodyid[g2 if g1==cg else g1])
            if b in fids:
                force=np.zeros(6); mj.mj_contactForce(m,v,i,force); normal[fids.index(b)]+=max(0,float(force[0]))
        return normal
    renderer=mj.Renderer(m,height=480,width=640)
    cam=mj.MjvCamera(); mj.mjv_defaultFreeCamera(m,cam)
    cam.lookat[:]=target+[-.10,0,.10]; cam.azimuth=135; cam.elevation=-20; cam.distance=1.25
    fps=15; next_frame=0.; rows=[]; images={}; phase='INIT'; z0=None; hold=[]; report={}
    video=out/'sphere_grasp_lift.mp4'
    def capture(writer):
        renderer.update_scene(v,camera=cam); img=np.asarray(renderer.render()).copy(); writer.append_data(img); return img
    def ramp(s, reverse=False):
        t=(1-s if reverse else s)*(len(waypoints)-1); j=min(int(t),len(waypoints)-2); f=t-j
        return (1-f)*waypoints[j]+f*waypoints[j+1]
    def segment(writer,name,seconds,arm_fn,grip_fn,allow_sphere):
        nonlocal phase,next_frame
        phase=name; n=max(1,round(seconds/dt))
        for k in range(n):
            s=smooth((k+1)/n); cmd=np.asarray(arm_fn(s),dtype=float); g=float(grip_fn(s))
            require(np.all(np.isfinite(cmd)) and np.all(cmd>=lo) and np.all(cmd<=hi),'Arm command outside safe range')
            status,g,latched=guard_command(g,v.time,v.time,float(np.mean(v.qpos[fj])))
            require(status=='RUN' and not latched,'Gripper guard rejected command')
            v.ctrl[:7]=cmd; v.ctrl[a]=g; prev=float(v.time); mj.mj_step(m,v)
            require(v.time>prev and np.all(np.isfinite(v.qpos)) and np.all(np.isfinite(v.qvel)),'Invalid physics state')
            require(np.all(v.qpos[:7]>=base.jnt_range[arm,0]-.015) and np.all(v.qpos[:7]<=base.jnt_range[arm,1]+.015),'Arm joint limit')
            require(np.max(abs(v.qvel[:7]))<2.5,'Arm velocity limit')
            require(np.all(v.qpos[fj]>=-.002) and np.all(v.qpos[fj]<=.042) and abs(v.qpos[fj[0]]-v.qpos[fj[1]])<.008,'Finger limit or asymmetry')
            require(np.max(abs(v.qpos[:7]-cmd))<.15,'Arm tracking error')
            require(not unsafe_contact(v,allow_sphere),unsafe_contact(v,allow_sphere) or 'Unexpected contact')
            l,r=forces(); xyz=v.xpos[sphereid].copy(); p=get_center(); rel=float(np.linalg.norm(xyz-p))
            if name=='HOLD_LIFT': hold.append((float(xyz[2]),l,r,rel))
            if v.time+1e-9>=next_frame:
                capture(writer); rows.append([name,float(v.time),*xyz,*p,*v.qpos[fj],g,l,r,rel]); next_frame+=1/fps
        img=capture(writer); Image.fromarray(img).save(out/('sphere_'+name.lower()+'.png'))
        print('PHASE_END:',name,'SPHERE_Z_M:',round(float(v.xpos[sphereid,2]),6),'FINGER_FORCE_N:',[round(x,4) for x in forces()],'CENTER_ERROR_M:',round(float(np.linalg.norm(v.xpos[sphereid]-get_center())),6),flush=True)
    try:
        with imageio.get_writer(str(video),fps=fps,codec='libx264',macro_block_size=16) as writer:
            segment(writer,'SETTLE',1.0,lambda s:q,lambda s:255,False)
            z0=float(v.xpos[sphereid,2]); require(abs(z0-(table_top+extent_z))<.004,'Sphere did not settle on support')
            segment(writer,'APPROACH',2.5,lambda s:ramp(s),lambda s:255,False)
            segment(writer,'ALIGN',.6,lambda s:waypoints[-1],lambda s:255,False)
            require(np.linalg.norm(v.xpos[sphereid]-get_center())<.012,'Gripper alignment error')
            segment(writer,'CLOSE',2.0,lambda s:waypoints[-1],lambda s:255*(1-s),True)
            segment(writer,'GRASP_HOLD',.6,lambda s:waypoints[-1],lambda s:0,True)
            require(min(forces())>.02,'Bilateral contact force missing; lift blocked')
            print('BILATERAL_GRASP_CONTACT: PASS',flush=True)
            segment(writer,'LIFT',2.5,lambda s:ramp(s,True),lambda s:0,True)
            segment(writer,'HOLD_LIFT',1.2,lambda s:q,lambda s:0,True)
        hv=np.array(hold); rise=float(np.min(hv[:,0])-z0); drift=float(np.ptp(hv[:,0])); bilateral=float(np.mean(np.min(hv[:,1:3],axis=1)>.02))
        report.update(lift_min_m=rise,hold_height_drift_m=drift,bilateral_contact_fraction=bilateral,max_hold_center_error_m=float(np.max(hv[:,3])),hold_duration_s=len(hold)*dt)
        print('LIFT_MIN_M:',rise,'HOLD_DRIFT_M:',drift,'BILATERAL_FRACTION:',bilateral,flush=True)
        require(rise>=.05,'Sphere lift below 50 mm')
        require(drift<=.008 and bilateral>=.9 and np.max(hv[:,3])<=.025,'Sphere retention check failed')
        require(video.stat().st_size>2000,'Video output missing')
        require(digest(old)==baseline and all(digest(p)==sha for p,sha in files.items()) and digest(stage3src)=='87eb6ec2003f3e8667a5d25fdbabe9ff4268226b0299b81cecb6f756cc11638a' and all(digest(p)==val for p,val in protected_sphere.items()),'Protected source changed')
        report['result']='PASS'
        print('SPHERE_LIFT_50MM: PASS\nSPHERE_HOLD_1_SECOND: PASS\nNO_ATTACHMENT_CONSTRAINT: PASS\nPROTECTED_SOURCE_INTEGRITY: PASS',flush=True)
    except Exception as exc:
        report.update(result='FAIL',failure=str(exc),last_phase=phase)
        raise
    finally:
        renderer.close()
        with (out/'sphere_grasp.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f); w.writerow(['phase','time_s','sphere_x','sphere_y','sphere_z','grip_x','grip_y','grip_z','left_m','right_m','ctrl','left_force_n','right_force_n','center_error_m']); w.writerows(rows)
        report.update(simulation_only=True,ai_inference='NOT_INTEGRATED',contact_solver=solver_after,original_3class_model_preserved=True,sphere_start_z_m=z0,scene=str(local/'scene.xml'),last_sim_time_s=float(v.time))
        (out/'sphere_grasp_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('VIDEO_SAVED:',video,flush=True)
    print('AI_INFERENCE: NOT_INTEGRATED\nOP011S_RESULT: PASS\nSPHERE_GRASP_RESULT: PASS',flush=True)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path); p.add_argument('--out',type=Path); p.add_argument('--selftest',action='store_true'); a=p.parse_args()
    if a.selftest: selftest(); return 0
    try:
        require(a.root is not None and a.out is not None,'Missing path')
        run(a.root,a.out)
        return 0
    except Exception:
        traceback.print_exc(); print('SIMULATION_STEPPING_STOPPED: YES\nOP011S_RESULT: FAIL\nSPHERE_GRASP_RESULT: BLOCKED',flush=True); return 1
if __name__=='__main__': sys.exit(main())
