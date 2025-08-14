# scripts/utils_geo.py
import numpy as np, rasterio
from PIL import Image

def read1(path):
    with rasterio.open(path) as src:
        arr = src.read(1)
        meta = src.meta.copy()
    return arr, meta

def write_like(out_path, arr, like_meta, dtype=None, nodata=None):
    meta = like_meta.copy()
    meta.update(count=1)
    if dtype: meta.update(dtype=dtype)
    if nodata is not None: meta.update(nodata=nodata)
    with rasterio.open(out_path, "w", **meta) as dst:
        dst.write(arr.astype(meta["dtype"]), 1)

def raster_bounds(meta):
    h, w = meta["height"], meta["width"]
    x0, y0 = meta["transform"] * (0, 0)
    x1, y1 = meta["transform"] * (w, h)
    south, west = min(y0,y1), min(x0,x1)
    north, east = max(y0,y1), max(x0,x1)
    return (south, west, north, east)

def colorize_prob(prob):
    p = np.clip(prob, 0, 1)
    r = (np.clip(p*3,0,1)*255).astype(np.uint8)
    g = (np.clip(p*3-1,0,1)*255).astype(np.uint8)
    b = (np.clip(p*3-2,0,1)*255).astype(np.uint8)
    a = (p*255).astype(np.uint8)
    return Image.merge("RGBA", [Image.fromarray(x) for x in (r,g,b,a)])
