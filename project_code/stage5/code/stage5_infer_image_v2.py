#!/usr/bin/env python3
"""OP008A classify a single camera RGB image. No label, shape, or geometry argument."""
import argparse
import json
from pathlib import Path
import sys

from stage5_ai_camera_v2 import features


def infer(model_path,image_path):
    import numpy as np
    import joblib
    from PIL import Image
    if not model_path.is_file() or not image_path.is_file():
        raise FileNotFoundError('AI model or camera image missing')
    artifact=joblib.load(model_path) # Only load locally generated and trusted model files.
    feat=features(Image.open(image_path)).reshape(1,-1)
    pipeline=artifact['pipeline']
    classes=tuple(artifact['labels'])
    prediction=int(pipeline.predict(feat)[0])
    probs=pipeline.predict_proba(feat)[0]
    confidence=float(probs[prediction])
    decision='GO' if confidence>=float(artifact['confidence_threshold']) else 'STOP_UNCERTAIN'
    result={'image':str(image_path),'predicted_class':classes[prediction],'confidence':confidence,'decision':decision,'shape_input_provided':False}
    print('AI_IMAGE_ONLY_INFERENCE:',json.dumps(result,ensure_ascii=False),flush=True)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',type=Path,required=True);p.add_argument('--image',type=Path,required=True)
    a=p.parse_args()
    try:
        infer(a.model,a.image)
    except Exception as exc:
        print('AI_INFERENCE_ERROR:',type(exc).__name__,str(exc),flush=True)
        sys.exit(1)
