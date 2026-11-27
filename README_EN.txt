Physical AI Applied 1 — Three-Shape AI Pick-and-Place
======================================================

Contents
--------
project_code/               Verified 20 Python source files arranged by original project stage
original_successful_operations/ 11 verified original operation ZIP archives with PowerShell runners
models/                     Final three-class model and preserved two-class / first three-class models
docs/                       Sanitized result summary and verified file inventory

System and method
-----------------
- Windows simulation ONLY, Python 3.13, MuJoCo 3.14.0, Franka Emika Panda official model.
- The official model is in google-deepmind/mujoco_menagerie, pinned at git revision 370c439.
- AI: RGB camera image -> red-mask geometric features -> scikit-learn SVM -> three classes.
- The true class is NOT provided to AI for routing. Fail-closed controls prioritize STOP.
- Cube -> left, cylinder -> right, sphere -> dedicated location.
- Motion uses MuJoCo contact physics, not object attachment/weld constraints.
- Sphere uses condim=6 and rolling friction 0.008 to avoid post-release rolling.

Reproduction
------------
These files are an ARCHIVE, not a standalone installer. The validated operation
scripts rely on the expected stage directory structure, prior successful run
reports/datasets, and official Panda model assets. To reproduce end to end,
prepare the prerequisites and follow the original successful operation ZIPs in
chronological order; do not run scripts against a physical robot. Retesting
could be computationally expensive and may differ by platform/version.

Python packages include mujoco==3.14.0, numpy, scikit-learn, joblib, Pillow,
imageio, and the video writer backend. Exact environment versions are in
'python_environment.json' collected on the validation machine.

Models are joblib/pickle artifacts: load only if you trust the repository.
Do not load unknown third-party joblib files.

Validation (simulation only)
----------------------------
- Two-class original shape sorter: cube and cylinder 5/5 each under fixed conditions.
- Three-class AI: balanced validation and heldout accuracy and each-class recall >=95%.
- Final integrated physical sorting: cube PASS, cylinder PASS, sphere PASS (one each).
- Each run checks that model predictions, rather than oracle labels, determine routes.
- Real robot tests, lighting variation, and sphere repeated-trial robustness are not claimed.

Privacy and submission
----------------------
This public package intentionally omits raw Windows run logs and camera videos.
Before making any repository public, manually check all files for identifying
information or private data. Submit final MP4 and required PDF separately.

Provenance
----------
Original successful source files are cross-checked against installed source
SHA256 and copied from the validated Windows project without modifications.
Additional file SHA256 values are recorded in FILE_MANIFEST_SHA256.json.
