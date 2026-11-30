"""Read LeRobot v3 episode routing and decode exact source timestamps."""
from pathlib import Path
import hashlib, json
import numpy as np

VIEWS=("front","left","right")

def sha_file(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        while part:=f.read(1024**2):h.update(part)
    return h.hexdigest()

def read_episodes(dataset, indices):
    import pyarrow.parquet as pq
    root=Path(dataset).resolve()
    info=json.loads((root/"meta/info.json").read_text())
    rows={}
    for file in sorted((root/"meta/episodes").rglob("*.parquet")):
        for r in pq.read_table(file).to_pylist():
            if r["episode_index"] in indices:rows[int(r["episode_index"])]=r
    cache={};result=[]
    for index in indices:
        if index not in rows:raise ValueError(f"Missing episode {index}")
        row=rows[index]
        file=root/info["data_path"].format(chunk_index=row["data/chunk_index"],file_index=row["data/file_index"])
        if file not in cache:cache[file]=pq.read_table(file).to_pandas()
        df=cache[file];df=df[df.episode_index==index].sort_values("frame_index")
        n=int(row["length"])
        if len(df)!=n or not np.array_equal(df.frame_index,np.arange(n)):
            raise ValueError(f"Incomplete/non-contiguous episode {index}")
        t=df.timestamp.to_numpy(dtype=float)
        if not np.allclose(t-t[0],np.arange(n)/info["fps"],atol=2e-5):raise ValueError("Timestamp mismatch")
        state=np.stack(df["observation.state"]).astype(float)
        action=np.stack(df.action).astype(float)
        if state.shape!=(n,14) or action.shape!=state.shape or not np.isfinite([state,action]).all():
            raise ValueError("Invalid state/action")
        proxy=bool(np.allclose(action[:-1],state[1:],atol=1e-6,rtol=0))
        videos={}
        for view in VIEWS:
            key="observation.images."+view+"_rgb";prefix="videos/"+key+"/"
            path=root/info["video_path"].format(video_key=key,chunk_index=row[prefix+"chunk_index"],file_index=row[prefix+"file_index"])
            if not path.is_file():raise FileNotFoundError(path)
            start=float(row[prefix+"from_timestamp"]);end=float(row[prefix+"to_timestamp"])
            if not np.isclose(end-start,n/info["fps"],atol=2e-5):raise ValueError("Video duration mismatch")
            videos[view]={"path":str(path),"start":start,"end":end}
        result.append({"index":index,"length":n,"fps":int(info["fps"]),"time":t-t[0],
                       "state":state,"action":action,"action_semantics":"next_state_proxy" if proxy else "unverified",
                       "data_path":str(file),"videos":videos})
    return result

def frames(episode,view):
    import av
    route=episode["videos"][view];fps=episode["fps"];expected=0
    with av.open(route["path"]) as container:
        stream=container.streams.video[0]
        container.seek(max(0,int(route["start"]/stream.time_base)),stream=stream,backward=True)
        for frame in container.decode(stream):
            if frame.pts is None:raise ValueError("Missing video timestamp")
            relative=float(frame.pts*stream.time_base)-route["start"]
            i=int(round(relative*fps))
            if i<0:continue
            if i>=episode["length"]:break
            if abs(relative-i/fps)>2e-4:raise ValueError("Video/action timestamp mismatch")
            if i!=expected:raise ValueError(f"Frame gap: episode {episode['index']} {view}: {i} != {expected}")
            yield i,frame.to_ndarray(format="rgb24")
            expected+=1
    if expected!=episode["length"]:raise ValueError(f"Truncated video: {expected}/{episode['length']}")

def frame_at(episode,view,index):
    for i,frame in frames(episode,view):
        if i==index:return frame
    raise IndexError(index)
