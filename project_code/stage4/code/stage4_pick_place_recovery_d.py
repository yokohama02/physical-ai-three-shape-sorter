#!/usr/bin/env python3
"""OP007D: preserve cube evidence; contact solver tuning and measured clearance descent. Simulation only."""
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


def release_window(center, bottom, contact, force, lateral, speed):
    return (all(math.isfinite(x) for x in (center, bottom, force, lateral, speed))
            and .006 <= center <= .018 and .003 <= bottom <= .018
            and not contact and force > .02 and lateral < .018 and speed <= .010)


def selftest():
    assert smooth(0) == 0 and smooth(1) == 1
    assert abs(smooth(.5)-.5) < 1e-12
    assert all(0 <= smooth(i/100) <= 1 for i in range(101))
    assert release_window(.012,.008,False,.9,.001,.001)
    for bad in [(0,.008,False,.9,.001,.001),(.012,.0005,False,.9,.001,.001),(.012,.008,True,.9,.001,.001),(.012,.008,False,0,.001,.001),(.021,.008,False,.9,.001,.001),(.012,.008,False,.9,.019,.001),(.012,.008,False,.9,.001,.02),(.012,float('nan'),False,.9,.001,.001)]:
        assert not release_window(*bad)
    print('RELEASE_WINDOW_OFFLINE_TEST: 9/9 PASS',flush=True)
    print('TRAJECTORY_OFFLINE_TEST: PASS', flush=True)


def run_trial(root, out, shape):
    import numpy as np
    import mujoco as mj
    import imageio.v2 as imageio
    from PIL import Image
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(root/'stage2'/'code'))
    from stage2_gripper_physics import guard_command, guard_selftests
    require(shape in ('cube','cylinder'), 'Unknown object shape')
    out.mkdir(parents=True, exist_ok=False)
    guard_selftests()
    print('TRIAL_START:',shape,flush=True)
    require(sys.version_info[:2] == (3, 13), 'Unexpected Python version')
    require(mj.__version__ == '3.14.0', 'Unexpected MuJoCo version')
    old = root/'stage2'/'code'/'stage2_gripper_physics.py'
    baseline = '752e7b0a32d4bebef7f56f3c7154c56e7a1f64580a44af6ed427cb6c3b8e6d34'
    require(digest(old) == baseline, 'Stage2 source changed')
    report2 = json.loads((root/'stage2'/'outputs'/'stage2_gripper_physics_report.json').read_text(encoding='utf-8'))
    require(report2['physics_actuation'] == 'PASS' and report2['physics_timeout_hold'] == 'PASS', 'Stage2 evidence missing')
    old3 = root/'stage3'/'code'/'stage3_grasp.py'
    sha3 = '87eb6ec2003f3e8667a5d25fdbabe9ff4268226b0299b81cecb6f756cc11638a'
    require(digest(old3)==sha3,'Stage3 source changed')
    prior = root/'stage3'/'outputs'/'OP006_20261121_174154_4e9ff0f7'/'stage3_grasp_report.json'
    evidence = json.loads(prior.read_text(encoding='utf-8'))
    require(evidence['result']=='PASS' and evidence['lift_min_m']>=.05 and evidence['hold_height_drift_m']<=.008 and evidence['bilateral_contact_fraction']>=.9, 'Stage3 evidence missing or failed')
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
    extent_z = half * sum(abs(refrot[2,:])) if shape=='cube' else half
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
    # Plan a straight Cartesian approach; reversing the path lifts the cube.
    waypoints = [q.copy()]
    for s in np.linspace(0,1,31)[1:]:
        waypoints.append(ik(center+s*(target-center),waypoints[-1]))
    waypoints = np.asarray(waypoints)
    # Manual destination selection for Stage 4 only. Stage 5/6 will supply AI output.
    destination = target.copy(); destination[1] += -.15 if shape=='cube' else .15
    hover = destination.copy(); hover[2] = center[2]
    release = destination.copy(); release[2] += .015  # Search down to the original geometric endpoint; measured gates remain mandatory.
    print('RELEASE_TARGET_OFFSET_M:',float(release[2]-destination[2]),flush=True)
    def plan(start, goal, seed):
        path=[seed.copy()]
        for t in np.linspace(0,1,31)[1:]: path.append(ik(start+t*(goal-start),path[-1]))
        return np.asarray(path)
    carry_path=plan(center,hover,q)
    descend_path=plan(hover,release,carry_path[-1])
    print('IK_PLAN: PASS','APPROACH_WAYPOINTS:',len(waypoints),'CARRY_WAYPOINTS:',len(carry_path),'DESCEND_WAYPOINTS:',len(descend_path),flush=True)
    print('MANUAL_DESTINATION_M:',destination.tolist(),flush=True)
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
    ET.SubElement(world,'geom',name='stage3_support',type='box',pos=textvec([target[0],target[1],table_top/2]),size=textvec([.11,.25,table_top/2]),rgba='.45 .48 .52 1',friction='1.0 .01 .001')
    quat = np.empty(4); mj.mju_mat2Quat(quat,refrot.flatten())
    cube = ET.SubElement(world,'body',name='stage3_cube',pos=textvec(target+np.array([0,0,.0005])),quat=textvec(quat))
    ET.SubElement(cube,'freejoint',name='stage3_cube_free')
    if shape=='cylinder': cube.set('quat','1 0 0 0')
    ET.SubElement(cube,'geom',name='stage3_cube_geom',type='box' if shape=='cube' else 'cylinder',size='.02 .02 .02' if shape=='cube' else '.02 .02',mass='.015',rgba='.9 .17 .08 1',friction='2 .015 .002',condim='4')
    # Noncolliding markers slightly above the tabletop; never support or attach an object.
    for name,y,col in [('left',target[1]-.15,'.9 .17 .08 .55'),('right',target[1]+.15,'.10 .38 .95 .55')]:
        ET.SubElement(world,'geom',name='marker_'+name,type='box',pos=textvec([target[0],y,table_top+.00015]),size='.038 .038 .0001',rgba=col,contype='0',conaffinity='0')
    sxml.write(local/'scene.xml',encoding='utf-8',xml_declaration=True)
    m = mj.MjModel.from_xml_path(str(local/'scene.xml'))
    # Configure only the newly loaded working model; no changes to the official source.
    # MuJoCo modeling guide: elliptic cone, higher friction impedance, NoSlip post-solve.
    solver_before = dict(cone=int(m.opt.cone), impratio=float(m.opt.impratio), noslip_iterations=int(m.opt.noslip_iterations))
    m.opt.cone = mj.mjtCone.mjCONE_ELLIPTIC
    m.opt.impratio = 10.0
    m.opt.noslip_iterations = 3
    solver_after = dict(cone=int(m.opt.cone), impratio=float(m.opt.impratio), noslip_iterations=int(m.opt.noslip_iterations))
    require(solver_after == dict(cone=int(mj.mjtCone.mjCONE_ELLIPTIC), impratio=10.0, noslip_iterations=3),'Contact solver configuration failed')
    print('CONTACT_SOLVER_BEFORE:',json.dumps(solver_before),flush=True)
    print('CONTACT_SOLVER_AFTER:',json.dumps(solver_after),flush=True)
    (out/'contact_solver_settings.json').write_text(json.dumps({'before':solver_before,'after':solver_after,'cone_name':'elliptic','runtime_override':True},indent=2),encoding='utf-8')
    print('CONTACT_SOLVER_CONFIGURATION: PASS',flush=True)
    require(m.nq==16 and m.nv==15 and m.nu==8,'Unexpected augmented model dimensions')
    require(np.allclose(m.actuator_ctrlrange,base.actuator_ctrlrange),'Actuator range changed')
    require(m.neq==base.neq,'Unexpected equality constraint added')
    cubeid=m.body('stage3_cube').id; cg=m.geom('stage3_cube_geom').id; table=m.geom('stage3_support').id
    fids=[m.body(n).id for n in ('left_finger','right_finger')]
    require(m.joint('stage3_cube_free').qposadr[0]==9 and m.joint('stage3_cube_free').dofadr[0]==9,'Unexpected free joint address')
    h=m.body('hand').id
    a=m.actuator('actuator8').id
    require(a==7 and np.allclose(m.actuator_ctrlrange[a],[0,255]),'Gripper mapping changed')
    fj=[m.joint(n).qposadr[0] for n in ('finger_joint1','finger_joint2')]
    def initial():
        v=mj.MjData(m); v.qpos[:9]=qhome; v.ctrl[:]=chome; mj.mj_forward(m,v); return v
    def unsafe_contact(v, allow_cube):
        for c in v.contact:
            g1,g2=int(c.geom1),int(c.geom2)
            b1,b2=int(m.geom_bodyid[g1]),int(m.geom_bodyid[g2])
            if table in (g1,g2):
                other=b2 if g1==table else b1
                if other not in (0,cubeid) and c.dist<-.0002: return 'ROBOT_SUPPORT_CONTACT'
            if cg in (g1,g2):
                other=b2 if g1==cg else b1
                if other not in (0,cubeid) and (not allow_cube or other not in fids) and c.dist<-.0002: return 'UNEXPECTED_OBJECT_CONTACT'
        return None
    check=initial()
    for q7 in np.vstack((waypoints,waypoints[::-1],carry_path,descend_path,descend_path[::-1],carry_path[::-1])):
        check.qpos[:7]=q7; mj.mj_forward(m,check)
        require(not unsafe_contact(check,False),'Preflight collision on open trajectory')
    print('OPEN_TRAJECTORY_PREFLIGHT: PASS',flush=True)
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
    def release_measure():
        axis_z=min(1.,abs(float(v.geom_xmat[cg].reshape(3,3)[2,2])))
        vertical_extent=float(m.geom_size[cg,1])*axis_z+float(m.geom_size[cg,0])*math.sqrt(max(0.,1.-axis_z*axis_z))
        bottom=float(v.geom_xpos[cg,2])-vertical_extent-table_top
        support=any({int(c.geom1),int(c.geom2)}=={cg,table} for c in v.contact)
        return (float(v.xpos[cubeid,2])-z0,bottom,support,min(forces()),float(np.linalg.norm(v.xpos[cubeid,:2]-destination[:2])),float(np.linalg.norm(v.qvel[9:12])))
    release_samples=[]
    renderer=mj.Renderer(m,height=480,width=640)
    cam=mj.MjvCamera(); mj.mjv_defaultFreeCamera(m,cam)
    cam.lookat[:]=target+[-.07,0,.08]; cam.azimuth=135; cam.elevation=-25; cam.distance=1.40
    fps=15; next_frame=0.; rows=[]; images={}; phase='INIT'; z0=None; hold=[]; carry=[]; placed=[]; report={}
    report['contact_solver_settings']=solver_after
    video=out/('stage4_'+shape+'_pick_place.mp4')
    def capture(writer):
        renderer.update_scene(v,camera=cam); img=np.asarray(renderer.render()).copy(); writer.append_data(img); return img
    def ramp(s, reverse=False, path=waypoints):
        t=(1-s if reverse else s)*(len(path)-1); j=min(int(t),len(path)-2); f=t-j
        return (1-f)*path[j]+f*path[j+1]
    def segment(writer,name,seconds,arm_fn,grip_fn,allow_cube):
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
            require(not unsafe_contact(v,allow_cube),unsafe_contact(v,allow_cube) or 'Unexpected contact')
            l,r=forces(); xyz=v.xpos[cubeid].copy(); p=get_center(); rel=float(np.linalg.norm(xyz-p))
            if name=='HOLD_LIFT': hold.append((float(xyz[2]),l,r,rel))
            if name in ('CARRY','HOVER','DESCEND','ALIGN_PLACE') or name.startswith('ADAPT_'):
                carry.append((float(xyz[2]),l,r,rel))
                require(rel<=.025,'Object slipped during transport')
                require(float(xyz[2])>=z0-.004,'Object fell below initial height')
            if name.startswith('ADAPT_'):
                sample=release_measure()
                require(not sample[2] and sample[1]>=.001,'Support too close during adaptive descent; release blocked')
                require(sample[3]>.02,'Contact lost during adaptive descent')
                if name.startswith('ADAPT_VERIFY'): release_samples.append(sample)
            if name=='VERIFY_PLACE':
                supported=any({int(c.geom1),int(c.geom2)}=={cg,table} for c in v.contact)
                placed.append((*xyz,l,r,supported,float(np.linalg.norm(v.qvel[9:12]))))
            if v.time+1e-9>=next_frame:
                capture(writer); rows.append([name,float(v.time),*xyz,*p,*v.qpos[fj],g,l,r,rel]); next_frame+=1/fps
        img=capture(writer); Image.fromarray(img).save(out/('stage4_'+shape+'_'+name.lower()+'.png'))
        print('PHASE_END:',name,'OBJECT_Z_M:',round(float(v.xpos[cubeid,2]),6),'FINGER_FORCE_N:',[round(x,4) for x in forces()],'CENTER_ERROR_M:',round(float(np.linalg.norm(v.xpos[cubeid]-get_center())),6),flush=True)
    try:
        with imageio.get_writer(str(video),fps=fps,codec='libx264',macro_block_size=16) as writer:
            segment(writer,'SETTLE',1.0,lambda s:q,lambda s:255,False)
            z0=float(v.xpos[cubeid,2]); require(abs(z0-(table_top+extent_z))<.004,'Object did not settle on support')
            segment(writer,'APPROACH',2.5,lambda s:ramp(s),lambda s:255,False)
            segment(writer,'ALIGN',.6,lambda s:waypoints[-1],lambda s:255,False)
            require(np.linalg.norm(v.xpos[cubeid]-get_center())<.012,'Gripper alignment error')
            segment(writer,'CLOSE',2.0,lambda s:waypoints[-1],lambda s:255*(1-s),True)
            segment(writer,'GRASP_HOLD',.6,lambda s:waypoints[-1],lambda s:0,True)
            require(min(forces())>.02,'Bilateral contact force missing; lift blocked')
            print('BILATERAL_GRASP_CONTACT: PASS',flush=True)
            segment(writer,'LIFT',2.5,lambda s:ramp(s,True),lambda s:0,True)
            segment(writer,'HOLD_LIFT',1.2,lambda s:q,lambda s:0,True)
            hv=np.array(hold); rise=float(np.min(hv[:,0])-z0); drift=float(np.ptp(hv[:,0])); bilateral=float(np.mean(np.min(hv[:,1:3],axis=1)>.02))
            report.update(lift_min_m=rise,hold_height_drift_m=drift,bilateral_contact_fraction=bilateral,hold_duration_s=len(hold)*dt)
            require(rise>=.05 and drift<=.008 and bilateral>=.9 and np.max(hv[:,3])<=.025,'Lift/retention gate failed; carry blocked')
            print('LIFT_RETENTION_GATE: PASS','LIFT_MIN_M:',rise,flush=True)
            segment(writer,'CARRY',3.5,lambda s:ramp(s,path=carry_path),lambda s:0,True)
            segment(writer,'HOVER',.6,lambda s:carry_path[-1],lambda s:0,True)
            # A bounded search on the preflight-checked descent path. No teleportation.
            # Stop at the first measured release window; do not descend to a fixed endpoint.
            selected=None
            for j in range(0,len(descend_path),2):
                if j:
                    chunk=descend_path[j-2:j+1]
                    segment(writer,f'ADAPT_MOVE_{j:02d}',.30,lambda t:ramp(t,path=chunk),lambda t:0,True)
                segment(writer,f'ADAPT_SETTLE_{j:02d}',.20,lambda t:descend_path[j],lambda t:0,True)
                sample=release_measure()
                print('RELEASE_SEARCH:',j,'CENTER_M:',sample[0],'BOTTOM_M:',sample[1],'SUPPORT_CONTACT:',sample[2],'SPEED_M_S:',sample[5],flush=True)
                if release_window(*sample):
                    release_samples.clear()
                    segment(writer,f'ADAPT_VERIFY_{j:02d}',.30,lambda t:descend_path[j],lambda t:0,True)
                    if len(release_samples)>=round(.30/dt)-1 and all(release_window(*x) for x in release_samples):
                        selected=j; break
                # Abort before further descent if the lower safety margin is approached.
                sample=release_measure()
                require(sample[0]>.003 and sample[1]>.003,'Adaptive descent reached lower margin without stable release; blocked')
            require(selected is not None,'No stable release window within bounded search')
            descend_path=descend_path[:selected+1]
            if len(descend_path)==1: descend_path=np.vstack((descend_path,descend_path))
            cv=np.array(carry); carry_fraction=float(np.mean(np.min(cv[:,1:3],axis=1)>.02))
            report['transport_bilateral_fraction']=carry_fraction
            require(carry_fraction>=.9 and min(forces())>.02,'Transport contact gate failed')
            require(np.linalg.norm(v.xpos[cubeid,:2]-destination[:2])<.018,'Release position error; release blocked')
            sample=release_measure()
            require(release_window(*sample),'Final measured release window failed')
            require(.003<=sample[0]<=.020 and .001<=sample[1]<=.020 and not sample[2],'Original release gates failed')
            report.update(release_selected_waypoint=selected,release_center_clearance_m=sample[0],release_bottom_clearance_m=sample[1],release_stable_duration_s=len(release_samples)*dt)
            print('ADAPTIVE_RELEASE_WINDOW: PASS','WAYPOINT:',selected,'CENTER_M:',sample[0],'BOTTOM_M:',sample[1],flush=True)
            print('CARRY_RETENTION_GATE: PASS',flush=True)
            segment(writer,'RELEASE',2.0,lambda s:descend_path[-1],lambda s:255*s,True)
            segment(writer,'SETTLE_PLACE',.8,lambda s:descend_path[-1],lambda s:255,True)
            require(max(forces())<.02,'Release did not remove finger contact')
            require(np.linalg.norm(v.xpos[cubeid,:2]-destination[:2])<=.025 and abs(float(v.xpos[cubeid,2])-z0)<=.006,'Placement failed; retreat blocked')
            segment(writer,'RETREAT',2.5,lambda s:ramp(s,True,path=descend_path),lambda s:255,False)
            segment(writer,'RETURN_HOME',3.5,lambda s:ramp(s,True,path=carry_path),lambda s:255,False)
            segment(writer,'VERIFY_PLACE',1.2,lambda s:q,lambda s:255,False)
        pv=np.array(placed); xyerr=float(np.max(np.linalg.norm(pv[:,:2]-destination[:2],axis=1)))
        zerr=float(np.max(np.abs(pv[:,2]-z0))); speed=float(np.max(pv[:,6])); supported=float(np.mean(pv[:,5])); hands_clear=float(np.max(pv[:,3:5]))<.02
        report.update(place_xy_max_error_m=xyerr,place_z_max_error_m=zerr,place_max_speed_m_s=speed,place_support_fraction=supported,place_hands_clear=hands_clear,place_final_xyz_m=v.xpos[cubeid].tolist(),destination_xyz_m=destination.tolist(),shape=shape)
        print('PLACEMENT_METRICS:',json.dumps(report),flush=True)
        require(xyerr<=.025 and zerr<=.006 and speed<=.01 and supported>=.95 and hands_clear,'Final placement stability failed')
        print('PLACEMENT_STABILITY: PASS','SHAPE:',shape,flush=True)
        require(video.stat().st_size>2000,'Video output missing')
        require(digest(old)==baseline and digest(old3)==sha3 and all(digest(p)==sha for p,sha in files.items()),'Protected source changed')
        report['result']='PASS'
        print('NO_ATTACHMENT_CONSTRAINT: PASS\nPROTECTED_SOURCE_INTEGRITY: PASS',flush=True)
    except Exception as exc:
        report.update(result='FAIL',failure=str(exc),last_phase=phase)
        raise
    finally:
        renderer.close()
        with (out/'stage4_pick_place.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f); w.writerow(['phase','time_s','object_x','object_y','object_z','grip_x','grip_y','grip_z','left_m','right_m','ctrl','left_force_n','right_force_n','center_error_m']); w.writerows(rows)
        report.update(simulation_only=True,ai_inference='NOT_INTEGRATED',object_start_z_m=z0,scene=str(local/'scene.xml'),last_sim_time_s=float(v.time))
        (out/'stage4_pick_place_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('VIDEO_SAVED:',video,flush=True)
    print('TRIAL_RESULT:',shape,'PASS',flush=True)
    return report


def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path); p.add_argument('--out',type=Path); p.add_argument('--selftest',action='store_true'); a=p.parse_args()
    if a.selftest: selftest(); return 0
    try:
        require(a.root is not None and a.out is not None,'Missing path')
        original=a.root/'stage4'/'code'/'stage4_pick_place.py'
        original_sha='324a5b0fe13585f80a64b0a74ee31efccdc8731262ea36f8ce1d41a3114af8a3'
        actual_sha=digest(original)
        print('ORIGINAL_STAGE4_SHA256_EXPECTED:',original_sha,flush=True)
        print('ORIGINAL_STAGE4_SHA256_ACTUAL:',actual_sha,flush=True)
        require(len(original_sha)==64 and actual_sha==original_sha,'Original Stage4 source mismatch')
        print('ORIGINAL_STAGE4_SOURCE_INTEGRITY: PASS',flush=True)
        prior=a.root/'stage4'/'outputs'/'OP007_20261121_174808_08d1adaf'
        cube_dir=prior/'cube'; cyl_dir=prior/'cylinder'
        cube_file=cube_dir/'stage4_pick_place_report.json'; fail_file=cyl_dir/'stage4_pick_place_report.json'
        cube=json.loads(cube_file.read_text(encoding='utf-8'))
        failed=json.loads(fail_file.read_text(encoding='utf-8'))
        require(cube['result']=='PASS' and cube['shape']=='cube' and cube['simulation_only'] is True,'Prior cube result missing')
        require(cube['lift_min_m']>=.05 and cube['hold_height_drift_m']<=.008 and cube['bilateral_contact_fraction']>=.9 and cube['hold_duration_s']>=1.0 and cube['transport_bilateral_fraction']>=.9 and cube['place_xy_max_error_m']<=.025 and cube['place_z_max_error_m']<=.006 and cube['place_max_speed_m_s']<=.01 and cube['place_support_fraction']>=.95 and cube['place_hands_clear'] is True,'Prior cube metrics do not meet gates')
        require(failed['result']=='FAIL' and failed['failure']=='Release clearance insufficient' and failed['last_phase']=='ALIGN_PLACE','Prior cylinder failure differs')
        cube_video=cube_dir/'stage4_cube_pick_place.mp4'; cube_csv=cube_dir/'stage4_pick_place.csv'
        require(cube_video.stat().st_size>2000 and cube_csv.stat().st_size>100,'Prior cube artifacts missing')
        protected={f:digest(f) for f in (original,cube_file,fail_file,cube_video,cube_csv)}
        print('PRIOR_CUBE_EVIDENCE: PASS; CUBE_RETEST: NO',flush=True)
        previous_b=a.root/'stage4'/'outputs'/'OP007B_20261121_175345_4bb28736'/'cylinder'/'stage4_pick_place_report.json'
        prior_b=json.loads(previous_b.read_text(encoding='utf-8'))
        require(prior_b['result']=='FAIL' and prior_b['failure']=='Release clearance insufficient','OP007B failure evidence mismatch')
        protected[previous_b]=digest(previous_b)
        previous_source=a.root/'stage4'/'code'/'stage4_pick_place_recovery_b.py'
        require(digest(previous_source)=='c19322170760deec6521d1bed60e330a2e0d374373d7b840d5cfe1421a21caf2','OP007B source mismatch')
        protected[previous_source]=digest(previous_source)
        previous_c=a.root/'stage4'/'outputs'/'OP007C_20261121_175653_30db8452'/'cylinder'/'stage4_pick_place_report.json'
        previous_c_source=a.root/'stage4'/'code'/'stage4_pick_place_recovery_c.py'
        prior_c=json.loads(previous_c.read_text(encoding='utf-8'))
        require(prior_c['result']=='FAIL' and prior_c['failure']=='Object slipped during transport','OP007C failure evidence mismatch')
        require(digest(previous_c_source)=='cfa0e7f6ec2d590a3e65c5abf23b5bb1b08af49b268836eec4376b41fae00879','OP007C source mismatch')
        for f in (previous_c,previous_c_source): protected[f]=digest(f)
        print('PRIOR_CYLINDER_FAILURE: VERIFIED',flush=True)
        cylinder=run_trial(a.root,a.out/'cylinder','cylinder')
        require(all(digest(f)==h for f,h in protected.items()),'Prior evidence changed')
        print('OP007_EVIDENCE_INTEGRITY: PASS',flush=True)
        evidence={'cube':{'report':str(cube_file),'video':str(cube_video),'sha256':protected[cube_file],'source':str(original),'source_sha256':original_sha},'cylinder':{'report':str(a.out/'cylinder'/'stage4_pick_place_report.json'),'video':str(a.out/'cylinder'/'stage4_cylinder_pick_place.mp4'),'source':str(Path(__file__).resolve()),'source_sha256':digest(Path(__file__))}}
        (a.out/'stage4_summary.json').write_text(json.dumps({'result':'PASS','ai_inference':'NOT_INTEGRATED','destination_selection':'MANUAL','trials':{'cube':cube,'cylinder':cylinder},'evidence':evidence},indent=2),encoding='utf-8')
        print('BOTH_SHAPES_PICK_PLACE: PASS\nAI_INFERENCE: NOT_INTEGRATED\nDESTINATION_SELECTION: MANUAL\nOP007D_RESULT: PASS\nSTAGE4_RESULT: PASS',flush=True)
        return 0
    except Exception:
        traceback.print_exc(); print('SIMULATION_STEPPING_STOPPED: YES\nOP007D_RESULT: FAIL\nSTAGE4_RESULT: BLOCKED',flush=True); return 1
if __name__=='__main__': sys.exit(main())
