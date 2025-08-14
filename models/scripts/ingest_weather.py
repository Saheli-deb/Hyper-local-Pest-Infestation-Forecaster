# scripts/ingest_weather.py
import sys, math, numpy as np, requests, rasterio

def write_hour(meta_like, arrs, out_path):
    meta = meta_like.copy(); meta.update(count=5, dtype="float32")
    with rasterio.open(out_path, "w", **meta) as dst:
        for i,a in enumerate(arrs,1): dst.write(a.astype("float32"), i)

def main(lat, lon, like_path, out_dir):
    url = (f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
           "&hourly=temperature_2m,relativehumidity_2m,windspeed_10m,winddirection_10m,precipitation"
           "&forecast_days=3")
    wx = requests.get(url, timeout=30).json()["hourly"]
    with rasterio.open(like_path) as src:
        H,W = src.height, src.width; meta = src.meta.copy()
    for i in range(72):
        spd,deg = float(wx["windspeed_10m"][i]), float(wx["winddirection_10m"][i])
        u, v = spd*math.sin(math.radians(deg)), spd*math.cos(math.radians(deg))
        arrs = [
          np.full((H,W), wx["temperature_2m"][i], np.float32),
          np.full((H,W), wx["relativehumidity_2m"][i], np.float32),
          np.full((H,W), u, np.float32),
          np.full((H,W), v, np.float32),
          np.full((H,W), wx["precipitation"][i], np.float32)
        ]
        write_hour(meta, arrs, f"{out_dir}/wx_{i:02}.tif")
    print("Wrote 72 weather rasters to", out_dir)

if __name__ == "__main__":
    # python scripts/ingest_weather.py 23.5 88.4 data/aligned/ndvi.tif data/aligned
    _, lat, lon, like, out = sys.argv
    main(float(lat), float(lon), like, out)
