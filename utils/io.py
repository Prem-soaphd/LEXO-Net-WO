from pathlib import Path
import json
import numpy as np

def ensure_dir(path):
    p=Path(path);p.mkdir(parents=True,exist_ok=True);return p

def save_json(data,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2,default=lambda x: x.tolist() if isinstance(x,np.ndarray) else str(x)),encoding="utf-8")

def load_heatmap(path):
    from PIL import Image
    return np.asarray(Image.open(path).convert("L"),dtype=np.float32)
