#!/usr/bin/env python3
"""Stage 2: Franka Panda gripper physics-only opening/closing test.

No hardware interfaces; loads a locally installed MuJoCo scene.
The gripper control input is dimensionless (0..255), not metres.
"""
import argparse
import csv
import json
import math
import sys
import traceback
from pathlib import Path


def guard_command(target, issued_at, now, measured_finger_m, latched=False,
                  ctrl_bounds=(0.0, 255.0), joint_bounds=(0.0, 0.04), max_age_s=0.40):
    """Return (status, safe_ctrl, latched). STOP always overrides GO."""
    cmin, cmax = ctrl_bounds
    jmin, jmax = joint_bounds
    if not math.isfinite(float(measured_finger_m)):
        return 'INVALID_SENSOR_STOP', cmin, True
    held = cmin + (cmax-cmin) * min(max((measured_finger_m-jmin)/(jmax-jmin), 0.0), 1.0)
    if latched:
        return 'LATCHED_STOP', held, True
    try:
        value = float(target)
        age = float(now) - float(issued_at)
        valid = math.isfinite(value) and math.isfinite(age)
    except (TypeError, ValueError, OverflowError):
        valid = False
        value = float('nan')
        age = float('inf')
    if not valid or value < cmin or value > cmax or age < -0.001:
        return 'INVALID_COMMAND_STOP', held, True
    if age > max_age_s:
        return 'TIMEOUT_STOP', held, True
    return 'RUN', value, False


def guard_selftests():
    kw = dict(ctrl_bounds=(0.0, 255.0), joint_bounds=(0.0, 0.04))
    valid = guard_command(255, 1.0, 1.0, 0.04, **kw)
    assert valid == ('RUN', 255.0, False), valid
    for invalid in (-1, 256, float('nan'), None):
        status, ctrl, latched = guard_command(invalid, 1.0, 1.0, 0.025, **kw)
        assert status == 'INVALID_COMMAND_STOP' and latched and abs(ctrl-159.375) < 1e-8
    status, ctrl, latched = guard_command(255, 1.0, 1.6, 0.025, **kw)
    assert status == 'TIMEOUT_STOP' and latched and abs(ctrl-159.375) < 1e-8
    status, ctrl, latched = guard_command(255, 1.6, 1.6, 0.025, latched=True, **kw)
    assert status == 'LATCHED_STOP' and latched and abs(ctrl-159.375) < 1e-8
    status, ctrl, latched = guard_command(0, 1.0, 1.0, float('nan'), **kw)
    assert status == 'INVALID_SENSOR_STOP' and latched
    print('GUARD_OFFLINE_TESTS: 8/8 PASS', flush=True)
    print('OUT_OF_RANGE_REJECT: PASS', flush=True)
    print('TIMEOUT_STOP: PASS', flush=True)
    print('STOP_LATCH_PRIORITY: PASS', flush=True)


def simulate(scene, output):
    import numpy as np
    import mujoco
    import imageio.v2 as imageio
    from PIL import Image

    print('OP005_STAGE2_PHYSICS: START', flush=True)
    print('SCENE_FILE:', scene, flush=True)
    print('SIMULATION_ONLY: YES', flush=True)
    guard_selftests()

    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    assert model.nq == 9 and model.nu == 8, 'Unexpected Panda model structure'
    left = model.joint('finger_joint1')
    right = model.joint('finger_joint2')
    a = model.actuator(7)
    assert a.name == 'actuator8', 'Gripper actuator name changed'
    aid = a.id
    jleft = left.qposadr[0]
    jright = right.qposadr[0]
    expected_joint_range = np.array([0.0, 0.04])
    if not (np.allclose(model.jnt_range[left.id], expected_joint_range, atol=0.001)
            and np.allclose(model.jnt_range[right.id], expected_joint_range, atol=0.001)):
        raise RuntimeError('Finger joint ranges differ from expected 0..0.04 m')
    ctrl_range = np.array(model.actuator_ctrlrange[aid], dtype=float)
    if not np.allclose(ctrl_range, np.array([0.0, 255.0]), atol=1e-6):
        raise RuntimeError('Unexpected gripper ctrlrange (expected 0..255)')
    if not model.actuator_ctrllimited[aid]:
        raise RuntimeError('Gripper actuator is not control-limited')
    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, 'home')
    if key_id < 0:
        raise RuntimeError('Home keyframe missing')
    mujoco.mj_resetDataKeyframe(model, data, key_id)
    mujoco.mj_forward(model, data)
    timestep = float(model.opt.timestep)
    if not (0.0001 <= timestep <= 0.01):
        raise RuntimeError('Unexpected simulation timestep')
    if abs(data.qpos[jleft] - 0.04) > .002 or abs(data.qpos[jright] - 0.04) > .002:
        raise RuntimeError('Home keyframe is not open')
    print('MODEL_LOAD: PASS', flush=True)
    print('MUJOCO_VERSION:', mujoco.__version__, flush=True)
    print('CONTROL_RANGE: 0..255', flush=True)
    print('FINGER_RANGE_M: 0..0.04', flush=True)
    print('FINGER_QPOS_INDICES:', jleft, jright, flush=True)
    print('SIMULATION_TIMESTEP_S:', timestep, flush=True)

    output.mkdir(parents=True, exist_ok=True)
    renderer = mujoco.Renderer(model, height=480, width=640)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, cam)
    cam.azimuth = 135
    cam.elevation = -20
    cam.distance = .48
    hand_id = model.body('hand').id
    rows = []
    key_images = {}
    frames = 0
    min_position, max_position = 1.0, -1.0
    max_difference = 0.0
    next_frame_at = 0.0
    max_abs_velocity_mps = 0.0
    last_finger_pos = None
    last_time = None

    def observed():
        return float(data.qpos[jleft]), float(data.qpos[jright])

    def capture(phase):
        nonlocal frames
        cam.lookat[:] = data.xpos[hand_id]
        renderer.update_scene(data, camera=cam)
        img = np.asarray(renderer.render()).copy()
        frames += 1
        if phase not in key_images:
            key_images[phase] = img
        return img

    def update_measured(phase):
        nonlocal min_position, max_position, max_difference, last_finger_pos, last_time, max_abs_velocity_mps
        l, r = observed()
        if not (math.isfinite(l) and math.isfinite(r)):
            raise RuntimeError('Non-finite finger joint position')
        min_position = min(min_position, l, r)
        max_position = max(max_position, l, r)
        max_difference = max(max_difference, abs(l-r))
        if l < -.002 or r < -.002 or l > .042 or r > .042:
            raise RuntimeError('Finger joint out of safety tolerance')
        if abs(l-r) > .008:
            raise RuntimeError('Finger symmetry tolerance exceeded')
        avg = (l+r)/2
        if last_time is not None and data.time > last_time:
            max_abs_velocity_mps = max(max_abs_velocity_mps, abs(avg-last_finger_pos)/(data.time-last_time))
        last_time, last_finger_pos = float(data.time), avg
        return l, r

    segments = [
        ('OPEN_START', 0.55, 255.0, 255.0),
        ('CLOSE', 2.20, 255.0, 0.0),
        ('HOLD_CLOSED', 0.60, 0.0, 0.0),
        ('OPEN', 2.20, 0.0, 255.0),
        ('HOLD_OPEN', 0.60, 255.0, 255.0),
    ]
    results = {}
    video = output/'stage2_gripper_physics.mp4'
    try:
        with imageio.get_writer(str(video), fps=15, codec='libx264', macro_block_size=16) as writer:
            writer.append_data(capture('START'))
            for phase, duration, begin, end in segments:
                count = max(1, round(duration/timestep))
                for step in range(count):
                    frac = (step+1)/count
                    target = begin + (end-begin)*frac
                    l, r = observed()
                    status, safe_ctrl, latched = guard_command(target, data.time, data.time, (l+r)/2)
                    if status != 'RUN' or latched:
                        raise RuntimeError('Unexpected safety guard stop during valid sequence')
                    # No joint qpos manipulation: ONLY actuator control + physics stepping.
                    data.ctrl[aid] = safe_ctrl
                    mujoco.mj_step(model, data)
                    l, r = update_measured(phase)
                    if data.time+1e-8 >= next_frame_at:
                        writer.append_data(capture(phase))
                        rows.append([phase, round(float(data.time), 5), round(float(data.ctrl[aid]), 5), round(l, 7), round(r, 7)])
                        next_frame_at = float(data.time) + 1.0/15.0
                results[phase] = round(sum(observed())/2, 7)
                img = capture(phase)
                image_path = output/('stage2_'+phase.lower()+'.png')
                Image.fromarray(img).save(image_path)
                print('PHASE_END:', phase, 'FINGER_AVG_M:', results[phase], flush=True)
    finally:
        renderer.close()

    # Verify that an expired command causes a holding setpoint during physics,
    # using a separate simulation data instance (the recorded run is unchanged).
    stop_data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, stop_data, key_id)
    mujoco.mj_forward(model, stop_data)
    for _ in range(max(1, round(0.10/timestep))):
        stop_data.ctrl[aid] = 0.0
        mujoco.mj_step(model, stop_data)
    before_stop = (float(stop_data.qpos[jleft]) + float(stop_data.qpos[jright])) / 2
    status, hold_ctrl, latched = guard_command(
        0.0, issued_at=-1.0, now=float(stop_data.time),
        measured_finger_m=before_stop)
    if status != 'TIMEOUT_STOP' or not latched:
        raise RuntimeError('Simulated timeout was not latched')
    for _ in range(max(1, round(0.30/timestep))):
        stop_data.ctrl[aid] = hold_ctrl
        mujoco.mj_step(model, stop_data)
    after_stop = (float(stop_data.qpos[jleft]) + float(stop_data.qpos[jright])) / 2
    if not (math.isfinite(after_stop) and abs(after_stop-before_stop) <= .012):
        raise RuntimeError('Gripper did not hold safely after simulated timeout')
    print('PHYSICS_TIMEOUT_HOLD: PASS', flush=True)

    if not (results['OPEN_START'] > 0.028 and results['HOLD_CLOSED'] < 0.012
            and results['HOLD_OPEN'] > 0.028):
        raise RuntimeError('Actual finger movement did not reach open/closed targets')
    if results['OPEN_START']-results['HOLD_CLOSED'] < .022:
        raise RuntimeError('Insufficient measured closing displacement')
    if results['HOLD_OPEN']-results['HOLD_CLOSED'] < .022:
        raise RuntimeError('Insufficient measured reopening displacement')
    if not video.exists() or video.stat().st_size < 2000:
        raise RuntimeError('Video output missing or too small')

    csv_path = output/'stage2_gripper_physics.csv'
    with csv_path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['phase', 'sim_time_s', 'gripper_ctrl_0_to_255', 'left_finger_m', 'right_finger_m'])
        writer.writerows(rows)

    report = {
        'simulation_only': True,
        'model_scene': str(scene),
        'mujoco_version': mujoco.__version__,
        'steps': segments,
        'phase_final_finger_avg_m': results,
        'joint_min_m': min_position,
        'joint_max_m': max_position,
        'max_finger_asymmetry_m': max_difference,
        'max_observed_finger_velocity_mps': max_abs_velocity_mps,
        'guard_offline_tests': 'PASS',
        'physics_actuation': 'PASS',
        'physics_timeout_hold': 'PASS',
        'physics_timeout_hold_displacement_m': abs(after_stop-before_stop),
        'object_grasp': 'NOT_RUN',
        'ai_inference': 'NOT_INTEGRATED',
        'video_frame_count': frames,
        'video_bytes': video.stat().st_size,
        'csv_samples': len(rows),
    }
    report_file = output/'stage2_gripper_physics_report.json'
    report_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print('GRIPPER_PHYSICS_ACTUATION: PASS', flush=True)
    print('OPEN_CLOSE_OPEN: PASS', flush=True)
    print('FINGER_LIMIT_CHECK: PASS', flush=True)
    print('SYMMETRY_CHECK: PASS', flush=True)
    print('VIDEO_SAVED:', video, video.stat().st_size, 'bytes', flush=True)
    print('CSV_SAVED:', csv_path, flush=True)
    print('REPORT_SAVED:', report_file, flush=True)
    print('OBJECT_GRASP_TEST: NOT_RUN', flush=True)
    print('AI_INFERENCE: NOT_INTEGRATED', flush=True)
    print('OP005_RESULT: PASS', flush=True)
    print('STAGE2_RESULT: PASS', flush=True)


def main():
    parser = argparse.ArgumentParser(description='Panda gripper physics test; no hardware')
    parser.add_argument('--selftest', action='store_true')
    parser.add_argument('--scene', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.selftest:
        guard_selftests()
        return 0
    if not args.scene or not args.out or not args.scene.is_file():
        print('OP005_RESULT: FAIL - Invalid local scene path', flush=True)
        return 2
    try:
        simulate(args.scene, args.out)
    except Exception:
        traceback.print_exc()
        print('OP005_RESULT: FAIL', flush=True)
        print('STAGE2_RESULT: BLOCKED', flush=True)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
