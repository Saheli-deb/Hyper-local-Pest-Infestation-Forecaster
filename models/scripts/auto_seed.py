# scripts/auto_seed.py
import sys, numpy as np, rasterio

def auto_seed(ndvi_path, rh_path, out_path):
    with rasterio.open(ndvi_path) as src: nd = src.read(1).astype("float32"); meta = src.meta.copy()
    with rasterio.open(rh_path) as wx: rh = wx.read(2).astype("float32")  # band2 = RH
    nd_clip = np.clip(nd, -1, 1)
    weak = nd_clip <= np.nanpercentile(nd_clip, 30)
    humid = rh >= 70
    seeds = (weak & humid).astype("uint8")
    # sparsify to ~5k seeds max
    idx = np.argwhere(seeds==1); out = np.zeros_like(seeds, np.uint8)
    if len(idx)>0:
        step = max(1, len(idx)//5000); keep = idx[::step]; out[keep[:,0],keep[:,1]] = 1
    with rasterio.open(out_path, "w", **meta) as dst: dst.write(out,1)
    print("Auto-seeds →", out_path)

def from_drone(mask_path, out_path):
    with rasterio.open(mask_path) as src:
        m = src.read(1).astype("uint8"); meta = src.meta.copy()
    with rasterio.open(out_path, "w", **meta) as dst: dst.write(m,1)
    print("Drone seeds →", out_path)

if __name__ == "__main__":
    # auto mode: python scripts/auto_seed.py auto data/aligned/ndvi.tif data/aligned/wx_00.tif data/aligned/initial_pests.tif
    # drone:     python scripts/auto_seed.py drone data/raw/drone_mask.tif data/aligned/initial_pests.tif
    mode = sys.argv[1]
    if mode == "auto":
        _, nd, wx0, out = sys.argv
        auto_seed(nd, wx0, out)
    else:
        _, mask, out = sys.argv
        from_drone(mask, out)
