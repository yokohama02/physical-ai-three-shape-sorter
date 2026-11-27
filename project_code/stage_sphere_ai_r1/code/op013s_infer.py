#!/usr/bin/env python3
"""Image-only three-class SVM inference. Never accepts a true shape label."""
import math
from pathlib import Path

LABELS = ('cube', 'cylinder', 'sphere')
ROUTE_XY = {'cube': (0.0, -0.15), 'cylinder': (0.0, 0.15), 'sphere': (0.06, 0.075)}

def route(label):
    if label not in LABELS:
        raise RuntimeError('Invalid AI class; motion is prohibited')
    return ROUTE_XY[label]

def accept(decision, predicted, confidence):
    return (decision == 'GO' and predicted in LABELS
            and type(confidence) in (float, int) and math.isfinite(confidence)
            and 0.80 <= confidence <= 1.0)

def selftest():
    assert len(set(ROUTE_XY.values())) == 3
    assert route('cube') == (0., -.15)
    assert route('cylinder') == (0., .15)
    assert route('sphere') == (.06, .075)
    for label in LABELS:
        assert accept('GO',label,.95)
    assert not accept('GO','unknown',.99)
    assert not accept('GO','sphere',.59)
    assert not accept('GO','sphere',.79)
    assert not accept('GO','sphere',float('nan'))
    assert not accept('GO','sphere',float('inf'))
    assert not accept('STOP','sphere',.99)
    try:
        route('unexpected')
    except RuntimeError:
        pass
    else:
        raise AssertionError('Unknown AI label should fail closed')
    print('THREE_CLASS_AI_STOP_PRIORITY_SELFTEST: PASS', flush=True)
    print('MINIMUM_CONFIDENCE_0P80_SELFTEST: PASS', flush=True)
    print('AI_ROUTING_TABLE_SELFTEST: PASS', flush=True)

def infer(model_path, image_path):
    import numpy as np
    import joblib
    from PIL import Image
    from stage5_ai_camera_v2 import features
    model_path = Path(model_path)
    image_path = Path(image_path)
    if not model_path.is_file() or not image_path.is_file():
        raise RuntimeError('AI model/image missing; motion blocked')
    bundle = joblib.load(model_path)  # Only a project-created, integrity-checked model is allowed.
    if tuple(bundle.get('labels',())) != LABELS or bundle.get('input_kind') != 'RGB image pixels':
        raise RuntimeError('Unexpected 3-class model metadata')
    threshold = float(bundle.get('confidence_threshold',0))
    if not math.isfinite(threshold) or threshold < .80 or threshold > 1.0:
        raise RuntimeError('AI model confidence threshold weakened or invalid')
    with Image.open(image_path) as pic:
        x = features(pic.convert('RGB'))
    if x.shape != (1672,) or not bool(np.isfinite(x).all()):
        raise RuntimeError('Invalid camera feature vector')
    classifier = bundle['pipeline']
    classes = list(map(int,classifier.classes_))
    if sorted(classes) != [0,1,2]:
        raise RuntimeError('Unexpected SVM class indices')
    prediction = int(classifier.predict(x.reshape(1,-1))[0])
    if prediction not in classes:
        raise RuntimeError('Predicted unknown class')
    probs = classifier.predict_proba(x.reshape(1,-1))[0]
    if len(probs) != 3 or not bool(np.isfinite(probs).all()):
        raise RuntimeError('Invalid AI confidence array')
    confidence = float(probs[classes.index(prediction)])
    name = LABELS[prediction]
    decision = 'GO' if confidence >= threshold else 'STOP_UNCERTAIN'
    result = {'image':str(image_path),'predicted_class':name,'confidence':confidence,
              'decision':decision,'shape_input_provided':False}
    print('AI_IMAGE_ONLY_INFERENCE:', result, flush=True)
    return result
