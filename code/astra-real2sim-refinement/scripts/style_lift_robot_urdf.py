"""Apply the physical LIFT arm appearance to a native or normalized URDF."""
import argparse
from pathlib import Path
import xml.etree.ElementTree as ET


COLORS = {
    'arm_black': '0.018 0.022 0.026 1.0',
    'gripper_red': '0.30 0.025 0.020 1.0',
    'groove_blue_rim': '0.0 0.06 0.16 1.0',
    'groove_cyan': '0.0 0.60 0.90 1.0',
    'groove_blue_white': '0.72 0.94 1.0 1.0',
}


def material(root, name, color):
    node = root.find(f"material[@name='{name}']")
    if node is None:
        node = ET.SubElement(root, 'material', name=name)
    rgba = node.find('color')
    if rgba is None:
        rgba = ET.SubElement(node, 'color')
    rgba.set('rgba', color)


def detail_mesh(path, bounds, side_offset):
    x0, z0, x1, z1 = bounds
    vertices = [(x, side_offset-0.087*x, z) for x, z in (
        (x0,z0),(x1,z0),(x1,z1),(x0,z1))]
    faces = [(1,2,3),(1,3,4),(3,2,1),(4,3,1)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('# visual-only LIFT detail mesh\n' + ''.join(
        f'v {x:.7f} {y:.7f} {z:.7f}\n' for x,y,z in vertices) + ''.join(
        'f ' + ' '.join(map(str, face)) + '\n' for face in faces), encoding='ascii')


def style(urdf_path):
    urdf_path = Path(urdf_path).resolve()
    root = ET.parse(urdf_path).getroot()
    native_mesh_layout = any(
        (m.get('filename') or '').startswith('../meshes/lift/')
        for m in root.findall('.//visual/geometry/mesh'))
    for name, rgba in COLORS.items():
        material(root, name, rgba)

    def get_link(names):
        for name in names:
            link = root.find(f"link[@name='{name}']")
            if link is not None:
                return link
        raise ValueError(f'Missing expected robot link: {names}')

    for side, fourth, third, catch_names in (
        ('left', ('left_arm_link4','left_link4'), ('left_arm_link3','left_link3'),
         ('left_arm_left_catch','left_arm_right_catch','left_link7','left_link8')),
        ('right', ('right_arm_link4','right_link14'), ('right_arm_link3','right_link13'),
         ('right_arm_left_catch','right_arm_right_catch','right_link17','right_link18'))):
        for index in range(1, 7):
            candidates = ((f'{side}_arm_link{index}', f'{side}_link{index}') if side == 'left'
                          else (f'{side}_arm_link{index}', f'{side}_link{index+10}'))
            link = get_link(candidates)
            visual = link.find('visual')
            if visual is not None:
                visual.find('material').set('name', 'arm_black')
        base = get_link((f'{side}_arm_base_link', f'{side}_base_link'))
        base.find('visual/material').set('name', 'arm_black')
        for catch_name in catch_names:
            catch = root.find(f"link[@name='{catch_name}']")
            if catch is not None:
                catch.find('visual/material').set('name', 'arm_black')

        for old_name, old_link in ((f'{side}_joint5_pad',
                                    (f'{side}_arm_link5', f'{side}_link5' if side == 'left' else f'{side}_link15')),
                                   (f'{side}_wrist_groove',
                                    (f'{side}_arm_link6', f'{side}_link6' if side == 'left' else f'{side}_link16'))):
            old = get_link(old_link)
            for visual in old.findall(f"visual[@name='{old_name}']"):
                old.remove(visual)

        # Surface coordinates are grounded from the real/sim front frame at 175.
        # These are visual-only quads and add no mass or collision geometry.
        details = ((f'{side}_joint5_pad', fourth, 'gripper_red',
                    (0.005, 0.004, 0.036, 0.019), -0.068),
                   (f'{side}_arm_blue_white_groove', third, 'groove_blue_rim',
                    (0.145, -0.078, 0.175, -0.057), -0.0565),
                   (f'{side}_arm_groove_cyan', third, 'groove_cyan',
                    (0.145, -0.078, 0.169, -0.057), -0.0575),
                   (f'{side}_arm_groove_white', third, 'groove_blue_white',
                    (0.145, -0.078, 0.161, -0.057), -0.0585))
        for filename, link_names, mat, bounds, side_offset in details:
            link = get_link(link_names)
            if link.find(f"visual[@name='{filename}']") is not None:
                continue
            mesh_dir = urdf_path.parent/'meshes'/'lift' if native_mesh_layout else urdf_path.parent/'meshes'
            mesh_file = mesh_dir/(filename+'.obj')
            detail_mesh(mesh_file, bounds, side_offset)
            visual = ET.SubElement(link, 'visual', name=filename)
            ET.SubElement(visual, 'origin', xyz='0 0 0', rpy='0 0 0')
            geometry = ET.SubElement(visual, 'geometry')
            mesh_ref = '../meshes/lift/' if native_mesh_layout else '../meshes/'
            ET.SubElement(geometry, 'mesh', filename=mesh_ref+filename+'.obj', scale='1 1 1')
            ET.SubElement(visual, 'material', name=mat)
    ET.indent(root, space='  ')
    ET.ElementTree(root).write(urdf_path, encoding='utf-8', xml_declaration=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('urdf', type=Path)
    args = parser.parse_args()
    style(args.urdf)


if __name__ == '__main__':
    main()
