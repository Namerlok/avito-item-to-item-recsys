"""Одна стадия воспроизведения. Каждая команда работает в отдельном процессе."""
import sys
import time
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from recsys import release as r, release_output as output
from recsys.storage import write_json


def main(step):
    cfg = r.config()
    start = time.monotonic()
    work = r.WORK
    work.mkdir(parents=True,exist_ok=True)
    if step=="verify":
        r.verify_raw(cfg)
    elif step in r.FOLDS:
        r.prepare(cfg,step)
        r.matrix(cfg,step)
    elif step in r.TYPES:
        paths = [work/"training"/(name+".parquet") for name in r.FOLDS]
        r.fit(cfg,step,paths,output.MODEL_DIR)
    elif step=="test":
        r.prepare(cfg,step)
    elif step=="predict":
        output.predict(cfg)
    elif step=="audit":
        output.audit(cfg)
    else:
        raise ValueError(step)
    result = dict(step=step,seconds=time.monotonic()-start,peak_rss_gib=r.peak())
    write_json(work/(step+"_time.json"),result)
    print(result,flush=True)


if __name__=="__main__":
    main(sys.argv[1])
