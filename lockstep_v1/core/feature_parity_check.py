# lockstep/feature_parity_check.py
"""
Answers the question that decides whether the LSTM sees in-distribution data:
"which feature definitions produced all_features_fixed.csv?"

  python feature_parity_check.py csv  --csv data/all_features_fixed.csv
  python feature_parity_check.py video --csv data/all_features_fixed.csv --video my_drive.mp4   (needs mediapipe, untested)

csv   : integrity of the CSV (frame_id restarts, thresholds behind eye_closed / mouth_open,
        perclos_cont window, feature quantiles, and how much of the label a single PERCLOS
        threshold already explains).
video : computes MAR / pose with the DEPLOY definitions and the ORIGINAL TRAINING-CODE definitions
        on your own footage and prints their quantiles next to the CSV's.
"""
import argparse
import numpy as np
import pandas as pd

Q = [5, 25, 50, 75, 95]


def q(x):
    return np.round(np.percentile(np.asarray(x, dtype=float), Q), 3).tolist()


def best_threshold(x, flag, grid, greater):
    best = (0, None)
    for t in grid:
        pred = (x > t) if greater else (x < t)
        acc = float((pred == (flag > 0.5)).mean())
        if acc > best[0]:
            best = (acc, t)
    return best


def check_csv(path):
    df = pd.read_csv(path)
    print(f'rows={len(df)} persons={df["person_id"].nunique() if "person_id" in df else "?"}')
    print('columns:', list(df.columns))

    if {'person_id', 'frame_id'} <= set(df.columns):
        restarts, dup = 0, 0
        for pid, g in df.groupby('person_id', sort=False):
            d = np.diff(g['frame_id'].to_numpy())
            restarts += int((d < 0).sum())
            dup += int(g['frame_id'].duplicated().sum())
        print(f'\n[1] frame_id in file order: {restarts} restarts (decreases), {dup} duplicate ids within a person')
        if restarts or dup:
            print('    => sessions are concatenated. Sorting by frame_id (as validate_lopo.py / alert_labeling.py do)')
            print('       INTERLEAVES frames of different sessions, and rolling features/windows straddle session borders.')
            print('       Fix: add a session_id column and sort by (person_id, session_id, frame_id), build windows per session.')

    if {'ear', 'eye_closed'} <= set(df.columns):
        a22 = float(((df.ear < 0.22) == (df.eye_closed > .5)).mean())
        a25 = float(((df.ear < 0.25) == (df.eye_closed > .5)).mean())
        acc, th = best_threshold(df.ear.to_numpy(), df.eye_closed.to_numpy(), np.arange(0.14, 0.32, 0.005), False)
        print(f'\n[2] eye_closed agrees with ear<0.22: {a22:.3f}   ear<0.25: {a25:.3f}   best threshold {th:.3f} ({acc:.3f})')
        print('    deployed features.py uses 0.22 for eye_closed -> it must match the best threshold above.')
    if {'mar', 'mouth_open'} <= set(df.columns):
        a30 = float(((df.mar > 0.30) == (df.mouth_open > .5)).mean())
        a60 = float(((df.mar > 0.60) == (df.mouth_open > .5)).mean())
        acc, th = best_threshold(df.mar.to_numpy(), df.mouth_open.to_numpy(), np.arange(0.1, 1.0, 0.01), True)
        print(f'\n[3] mouth_open agrees with mar>0.30: {a30:.3f}   mar>0.60: {a60:.3f}   best threshold {th:.2f} ({acc:.3f})')
        print('    deployed MAR (inner lips 13/14) must have the same scale as the CSV MAR; compare quantiles in [5].')

    if {'ear', 'perclos_cont', 'person_id'} <= set(df.columns):
        print('\n[4] perclos_cont recomputation (file order, per person):')
        for th in (0.22, 0.25):
            for win in (60, 90):
                r = df.groupby('person_id', sort=False)['ear'].transform(
                    lambda s: (s < th).astype(float).rolling(win, min_periods=1).mean())
                print(f'    ear<{th} window {win}: mean abs diff {float(np.abs(r - df.perclos_cont).mean()):.4f}')
        print('    smallest diff = the definition used when the CSV was built (deploy uses 0.25 / 90).')

    print('\n[5] feature quantiles (5/25/50/75/95) -- compare with live values from your own camera:')
    for c in ('ear', 'mar', 'perclos_cont', 'ear_mean_roll', 'ear_std_roll', 'pitch', 'yaw', 'roll'):
        if c in df:
            print(f'    {c:14s}', q(df[c]))
    if {'pitch', 'roll'} <= set(df.columns) and abs(df.pitch.median()) > 60:
        print('    !! median |pitch| > 60 deg: pose convention looks like +-180 wrap; deployed pose must match it')

    if 'label' in df and 'perclos_cont' in df:
        bins = pd.qcut(df.perclos_cont, 20, duplicates='drop')
        maj = df.groupby(bins, observed=True)['label'].agg(lambda s: s.value_counts().index[0])
        acc = float((df['label'] == bins.map(maj)).mean())
        base = float(df['label'].value_counts(normalize=True).iloc[0])
        print(f'\n[6] one-feature rule: label predicted from perclos_cont alone = {acc:.3f} (majority class {base:.3f})')
        print('    close to 1.0 => labels are (nearly) a PERCLOS rule; the LSTM mostly re-learns that rule,')
        print('    so "LOPO accuracy" says little about detecting real microsleep. Ask the authors how labels were produced.')


def check_video(csv, video):
    import cv2, mediapipe as mp
    FM = mp.solutions.face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True)
    from features import _mar as mar_deploy, _head_pose
    deploy_mar, train_mar, deploy_pose = [], [], []
    cap = cv2.VideoCapture(video)
    while True:
        ok, f = cap.read()
        if not ok:
            break
        r = FM.process(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        if not r.multi_face_landmarks:
            continue
        lm, (h, w) = r.multi_face_landmarks[0].landmark, f.shape[:2]
        P = lambda ids: [(lm[i].x * w, lm[i].y * h) for i in ids]
        deploy_mar.append(mar_deploy(P([61, 291, 13, 14])))
        p = P([61, 291, 0, 17, 267, 37])
        d = lambda a, b: float(np.hypot(a[0] - b[0], a[1] - b[1]))
        train_mar.append((d(p[2], p[3]) + d(p[4], p[5])) / (2 * d(p[0], p[1]) + 1e-6))   # utils/feature_extractor.py
        deploy_pose.append(_head_pose(lm, w, h))
    df = pd.read_csv(csv)
    print('MAR quantiles   CSV          ', q(df.mar))
    print('                deploy (13/14)', q(deploy_mar))
    print('                training code ', q(train_mar))
    pose = np.array(deploy_pose)
    for i, n in enumerate(('pitch', 'yaw', 'roll')):
        print(f'{n:6s} CSV {q(df[n])}   deploy {q(pose[:, i])}')
    print('The MAR row that matches the CSV is the definition the model was trained on.')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['csv', 'video'])
    ap.add_argument('--csv', required=True)
    ap.add_argument('--video')
    a = ap.parse_args()
    check_csv(a.csv) if a.mode == 'csv' else check_video(a.csv, a.video)
