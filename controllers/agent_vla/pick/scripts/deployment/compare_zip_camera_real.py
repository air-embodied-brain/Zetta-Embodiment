"""Compare first decoded real frames with isolated ZIP-calibration renders."""
from pathlib import Path
import json
import cv2
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'runs/zip_camera_calibration_test'
VIDEOS = ROOT/'real_rollouts/close_computer/CloseLaptop-episode009-foundationpose-20261023/videos'


def main():
    report = {}
    for name in ('head', 'left_wrist', 'right_wrist'):
        video = VIDEOS/f'{name}.mp4'
        cap = cv2.VideoCapture(str(video))
        ok, bgr = cap.read()
        assert ok, video
        report[name] = {'video':str(video), 'decoded_frame_index':0,
                        'size':[bgr.shape[1],bgr.shape[0]],
                        'fps':cap.get(cv2.CAP_PROP_FPS)}
        cap.release()
        cv2.imwrite(str(OUT/f'{name}_real_first.png'),bgr)
        panels = [(f'{name}_real_first.png','Real: first decoded frame'),
                  (f'{name}_device_recorded.png','Simulation: ZIP mount + device video mapping')]
        if name == 'right_wrist':
            panels.append(('right_wrist_housing_hidden_device_recorded.png',
                           'Simulation diagnostic: wrist housing hidden'))
        grid = Image.new('RGB',(640*len(panels),510),'white')
        draw = ImageDraw.Draw(grid)
        for col,(file,label) in enumerate(panels):
            im = Image.open(OUT/file)
            assert im.size == (640,480)
            draw.text((col*640+8,8),label,fill='black')
            grid.paste(im,(col*640,30))
        grid.save(OUT/f'{name}_real_comparison.png')
    (OUT/'real_comparison_report.json').write_text(json.dumps({
        'frames':report,'alignment':'First decoded video frames; not exposure-synchronized to simulation reset.',
        'simulation':'Authored compensated initial pose, no physics advanced; ZIP device-specific recorded-video mapping.',
        'right_diagnostic':'Only right_link16 visual hidden; camera pose and fingers retained.'},indent=2)+'\n')


if __name__ == '__main__':
    main()
