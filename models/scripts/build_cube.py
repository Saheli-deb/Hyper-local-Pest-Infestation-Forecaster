# scripts/build_cube.py
import sys, numpy as np, rasterio

def read1(p): 
    with rasterio.open(p) as s: return s.read(1).astype("float32"), s.meta.copy()

def aggregate_weather(paths):  # average over a block of hours
    with rasterio.open(paths[0]) as src:
        H,W = src.height, src.width
    agg = np.zeros((5, H, W), "float32")
    for p in paths:
        with rasterio.open(p) as s: agg += s.read().astype("float32")
    return agg/len(paths)

def main(ndvi_p, pests_p, wx_dir, start_hour, out_npy):
    ndvi, meta = read1(ndvi_p); pests,_ = read1(pests_p)
    # build 3 frames for this day window, each is 8-hour aggregate
    blocks = [
      [f"{wx_dir}/wx_{h:02}.tif" for h in range(start_hour, start_hour+8)],
      [f"{wx_dir}/wx_{h:02}.tif" for h in range(start_hour+8, start_hour+16)],
      [f"{wx_dir}/wx_{h:02}.tif" for h in range(start_hour+16, start_hour+24)],
    ]
    frames = []
    for b in blocks:
        wx = aggregate_weather(b)  # shape (5,H,W)
        temp,rh,u,v,prec = wx
        frame = np.stack([pests, ndvi, temp, rh, u, v, prec], axis=-1)
        frames.append(frame)
    cube = np.stack(frames, axis=0)  # (3,H,W,7)
    np.save(out_npy, cube)
    print("Cube →", out_npy, cube.shape)

if __name__ == "__main__":
    # python scripts/build_cube.py data/aligned/ndvi.tif data/aligned/initial_pests.tif data/aligned 0 data/aligned/cube_d1.npy
    _, nd, pe, wx, start, out = sys.argv
    main(nd, pe, wx, int(start), out)
