"""Explicitly add mesh colliders to named MJCF finger bodies before conversion."""
import argparse
import copy
from pathlib import Path
import xml.etree.ElementTree as ET


def add_colliders(tree, bodies):
    added = []
    for name in bodies:
        body = tree.find(f'.//body[@name="{name}"]')
        if body is None:
            raise ValueError(f'Missing finger body: {name}')
        visual = body.find(f'geom[@name="{name}_visual"]')
        if visual is None or visual.get('type') != 'mesh':
            raise ValueError(f'Missing finger mesh: {name}')
        collider_name = f'{name}_collision'
        if body.find(f'geom[@name="{collider_name}"]') is not None:
            raise ValueError(f'Finger collider already exists: {name}')
        collider = copy.deepcopy(visual)
        collider.attrib.update(name=collider_name, contype='1', conaffinity='2',
                               group='3', rgba='0 0 0 0', friction='.8 .005 .0001')
        body.append(collider)
        added.append(collider_name)
    return added


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--body', action='append', required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    tree = ET.parse(args.source)
    added = add_colliders(tree, args.body)
    ET.indent(tree, space='  ')
    tree.write(args.output, encoding='utf-8', xml_declaration=True)
    print({'added_colliders': added})


if __name__ == '__main__':
    main()
