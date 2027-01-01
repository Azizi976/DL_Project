"""Load a saved campus split. Labels come from its CSV files (with the manual corrections), never from EXIF."""
import json

import pandas as pd

from utils import PROJECT_DIR, gps_to_metres


def load_split(name="campus_clean_v1"):
    """(train, val, split). x_m, y_m are recomputed from latitude/longitude with the centre of the split, so the
    unchanged validation file uses the same frame as training."""
    split = json.loads((PROJECT_DIR / "splits" / f"{name}.json").read_text(encoding="utf-8"))
    frames = []
    for part in ("train", "val"):
        d = pd.read_csv(PROJECT_DIR / split[f"{part}_csv"], dtype={"subsec": str})
        d["image_id"] = d["image_name"].str.removesuffix(".jpg")
        d = d.set_index("image_id", drop=False).loc[split[f"{part}_ids"]]
        d["x_m"], d["y_m"] = gps_to_metres(d["latitude"], d["longitude"],
                                           split["centre"]["lat0"], split["centre"]["lon0"])
        frames.append(d.reset_index(drop=True))
    return frames[0], frames[1], split
