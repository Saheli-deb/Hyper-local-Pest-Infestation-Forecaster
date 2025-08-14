# scripts/make_ndvi.py
import sys, numpy as np, rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling

def reproj(src_path, epsg, pixel, out_path, resampling=Resampling.bilinear):
    with rasterio.open(src_path) as src:
        transform, width, height = calculate_default_transform(
            src.crs, f"EPSG:{epsg}", src.width, src.height, *src.bounds, resolution=(pixel,pixel))
        meta = src.meta.copy()
        meta.update(crs=f"EPSG:{epsg}", transform=transform, width=width, height=height)
        with rasterio.open(out_path, "w", **meta) as dst:
            for i in range(1, src.count+1):
                reproject(source=rasterio.band(src,i), destination=rasterio.band(dst,i),
                          src_transform=src.transform, src_crs=src.crs,
                          dst_transform=transform, dst_crs=f"EPSG:{epsg}", resampling=resampling)

def main(b08_jp2, b04_jp2, epsg, pixel, out_ndvi, qa60_jp2=None):
    reproj(b08_jp2, epsg, pixel, "data/aligned/B08.tif")
    reproj(b04_jp2, epsg, pixel, "data/aligned/B04.tif")
    with rasterio.open("data/aligned/B08.tif") as nir, rasterio.open("data/aligned/B04.tif") as red:
        n = nir.read(1).astype("float32"); r = red.read(1).astype("float32")
        ndvi = (n - r) / (n + r + 1e-6)
        meta = nir.meta.copy(); meta.update(count=1, dtype="float32")
        if qa60_jp2:
            reproj(qa60_jp2, epsg, pixel, "data/aligned/QA60.tif", resampling=Resampling.nearest)
            with rasterio.open("data/aligned/QA60.tif") as q:
                qa = q.read(1).astype("uint16")
            # QA60 bits: 10 = opaque clouds, 11 = cirrus. Mask if either bit is set.
            clouds = ((qa & (1<<10)) > 0) | ((qa & (1<<11)) > 0)
            ndvi = np.where(clouds, np.nan, ndvi)
        with rasterio.open(out_ndvi, "w", **meta) as dst: dst.write(ndvi, 1)
    print("Wrote", out_ndvi)

if __name__ == "__main__":
    # usage:
    # python scripts/make_ndvi.py data/raw/B08.jp2 data/raw/B04.jp2 32644 10 data/aligned/ndvi.tif [data/raw/QA60.jp2]
    b08, b04, epsg, px, out = sys.argv[1:6]
    qa = sys.argv[6] if len(sys.argv) > 6 else None
    main(b08, b04, int(epsg), float(px), out, qa)
