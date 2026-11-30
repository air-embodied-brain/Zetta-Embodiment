"""Create normalized-time left/right real-versus-sim front-view comparisons."""
import argparse
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parents[1]
CASES = {
    'close-computer-room-v2': (
        ROOT/'runs/close-computer-episode009-foundationpose/tasks/CloseComputerEpisode009FoundationPose/workspace/artifacts/real_rgb/front.mp4',
        ROOT/'runs/close-computer-room-v2/artifacts/sim_rgb/front.mp4'),
    'pickuppens-original-room-v2': (
        ROOT/'runs/pen-episode000-cropped-foundationpose/tasks/PenEpisode000CroppedFoundationPose/workspace/relocated_additional_final/real_rgb/front.mp4',
        ROOT/'runs/pickuppens-original-room-v2/artifacts/sim_rgb/front.mp4'),
    'pourwater-room-v2': (
        ROOT/'runs/water-episode001-kettle-physical-v1-20261027-worker2/tasks/WaterEpisode001KettlePhysicalV1/workspace/relocated_final/real_rgb/front.mp4',
        ROOT/'runs/pourwater-room-v2/artifacts/sim_rgb/front.mp4'),
}

def stitch(name):
    real_path, sim_path = CASES[name]
    real = cv2.VideoCapture(str(real_path)); sim = cv2.VideoCapture(str(sim_path))
    if not real.isOpened() or not sim.isOpened():
        raise RuntimeError(f'Cannot open {real_path} or {sim_path}')
    rn, sn = int(real.get(cv2.CAP_PROP_FRAME_COUNT)), int(sim.get(cv2.CAP_PROP_FRAME_COUNT))
    rw, rh = int(real.get(cv2.CAP_PROP_FRAME_WIDTH)), int(real.get(cv2.CAP_PROP_FRAME_HEIGHT))
    sw, sh = int(sim.get(cv2.CAP_PROP_FRAME_WIDTH)), int(sim.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = 30.0
    out_dir = ROOT/'runs'/name/'validation'; out_dir.mkdir(parents=True, exist_ok=True)
    output = out_dir/'front_real_sim_stitched.mp4'
    width, height = 640, 360
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width*2, height))
    real_frames, sim_frames = [], []
    while True:
        ok, frame = real.read()
        if not ok: break
        real_frames.append(frame)
    while True:
        ok, frame = sim.read()
        if not ok: break
        sim_frames.append(frame)
    rn, sn = len(real_frames), len(sim_frames)
    count = max(rn, sn)
    for i in range(count):
        ri = min(rn-1, round(i*(rn-1)/max(1,count-1)))
        si = min(sn-1, round(i*(sn-1)/max(1,count-1)))
        rf, sf = real_frames[ri], sim_frames[si]
        rf = cv2.resize(rf, (width, height)); sf = cv2.resize(sf, (width, height))
        cv2.putText(rf, f'REAL  t={i/max(fps,1):.2f}s', (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .75, (0,0,255), 2, cv2.LINE_AA)
        cv2.putText(sf, f'SIM  t={i/max(fps,1):.2f}s', (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .75, (0,0,255), 2, cv2.LINE_AA)
        writer.write(cv2.hconcat([rf, sf]))
    writer.release(); real.release(); sim.release()
    print(f'{name}: {output} frames={count} real={rn} sim={sn}')

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('runs', nargs='*', choices=CASES.keys())
    args = p.parse_args()
    for name in (args.runs or list(CASES)): stitch(name)
