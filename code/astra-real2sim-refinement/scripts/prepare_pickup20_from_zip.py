"""Extract and verify episodes 0..19 from a concatenated LeRobot video archive."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import zipfile
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

VIEWS = ("front", "left", "right")


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=20)
    args = parser.parse_args()
    archive, output = args.archive.resolve(), args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to mix with existing output: {output}")
    staging = output.with_name(output.name + ".staging")
    if staging.exists():
        raise FileExistsError(staging)
    staging.mkdir(parents=True)
    with zipfile.ZipFile(archive) as source:
        bad = source.testzip()
        if bad:
            raise ValueError(f"ZIP CRC failure: {bad}")
        members = [item for item in source.infolist() if not item.is_dir()]
        if any(Path(item.filename).is_absolute() or ".." in Path(item.filename).parts for item in members):
            raise ValueError("Unsafe archive path")
        source.extractall(staging)
    root = staging / "PickUpTestTube"
    info = json.loads((root / "meta/info.json").read_text())
    episode_table = pq.read_table(root / "meta/episodes/chunk-000/file-000.parquet").to_pylist()
    frame_table = pq.read_table(root / "data/chunk-000/file-000.parquet").to_pandas()
    wanted = list(range(args.episodes))
    rows = {int(row["episode_index"]): row for row in episode_table}
    target = staging / "prepared"
    (target / "episodes").mkdir(parents=True)
    report = {"schema_version": 1, "source_archive": str(archive),
              "source_archive_sha256": digest(archive), "episodes": [], "files": {}}
    for eid in wanted:
        row = rows[eid]
        count = int(row["length"])
        data = frame_table[frame_table.episode_index == eid].sort_values("frame_index")
        if len(data) != count or not np.array_equal(data.frame_index, np.arange(count)):
            raise ValueError(f"Invalid episode rows: {eid}")
        episode_dir = target / "episodes" / f"episode_{eid:06d}"
        episode_dir.mkdir()
        telemetry = episode_dir / "telemetry.parquet"
        pq.write_table(pa.Table.from_pandas(data, preserve_index=False), telemetry)
        state = np.stack(data["observation.state"])
        action = np.stack(data.action)
        np.savez_compressed(episode_dir / "telemetry.npz", state=state, action=action,
                            timestamp=data.timestamp.to_numpy(), frame_index=data.frame_index.to_numpy())
        record = {"episode": eid, "frames": count, "fps": int(info["fps"]), "views": {},
                  "action_is_next_state_proxy": bool(np.allclose(action[:-1], state[1:], atol=1e-6, rtol=0))}
        for view in VIEWS:
            key = f"observation.images.{view}_rgb"
            prefix = f"videos/{key}/"
            video = root / info["video_path"].format(
                video_key=key, chunk_index=row[prefix + "chunk_index"], file_index=row[prefix + "file_index"])
            start, end = float(row[prefix + "from_timestamp"]), float(row[prefix + "to_timestamp"])
            destination = episode_dir / f"{view}.mp4"
            output_container = av.open(str(destination), "w")
            output_stream = output_container.add_stream("libx264", rate=info["fps"])
            output_stream.width, output_stream.height = 320, 240
            output_stream.pix_fmt = "yuv420p"
            decoded = 0
            with av.open(str(video)) as container:
                stream = container.streams.video[0]
                container.seek(max(0, int(start / stream.time_base)), stream=stream, backward=True)
                for frame in container.decode(stream):
                    if frame.pts is None:
                        raise ValueError("Missing PTS")
                    relative = float(frame.pts * stream.time_base) - start
                    index = int(round(relative * info["fps"]))
                    if index < 0:
                        continue
                    if index >= count:
                        break
                    if index != decoded or abs(relative - index / info["fps"]) > 2e-4:
                        raise ValueError(f"Timestamp gap episode {eid} {view}: {index}/{decoded}")
                    frame.pts = decoded
                    frame.time_base = Fraction(1, info["fps"])
                    for packet in output_stream.encode(frame):
                        output_container.mux(packet)
                    decoded += 1
            for packet in output_stream.encode():
                output_container.mux(packet)
            output_container.close()
            if decoded != count or not np.isclose(end - start, count / info["fps"], atol=2e-5):
                raise ValueError(f"Incomplete route episode {eid} {view}: {decoded}/{count}")
            with av.open(str(destination)) as check:
                actual = sum(1 for _ in check.decode(video=0))
            if actual != count:
                raise ValueError(f"Encoded count mismatch: {actual}/{count}")
            record["views"][view] = {"source_start_s": start, "source_end_s": end,
                                     "frames": actual, "sha256": digest(destination)}
        (episode_dir / "routing.json").write_text(json.dumps(record, indent=2) + "\n")
        report["episodes"].append(record)
        print(json.dumps({"episode": eid, "frames": count}), flush=True)
    for path in sorted(target.rglob("*")):
        if path.is_file():
            report["files"][str(path.relative_to(target))] = digest(path)
    (target / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    shutil.move(str(target), str(output))
    shutil.rmtree(staging)
    print(f"PREPARED {len(wanted)} episodes at {output}", flush=True)


if __name__ == "__main__":
    main()
