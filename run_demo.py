# run_demo.py
import os, subprocess, yaml

cfg = yaml.safe_load(open("config.yaml"))
ALN = cfg["paths"]["aligned"]; RAW = cfg["paths"]["raw"]
os.makedirs(ALN, exist_ok=True); os.makedirs(RAW, exist_ok=True)

def need(p): return not os.path.exists(p)

def main():
    ndvi = f"{ALN}/ndvi.tif"
    if need(ndvi):
        print("Put Sentinel-2 B08.jp2 and B04.jp2 (and optional QA60.jp2) into data/raw/")
        print("Then run:")
        print(f"python scripts/make_ndvi.py {RAW}/B08.jp2 {RAW}/B04.jp2 {cfg['farm']['epsg']} {cfg['farm']['pixel_size_m']} {ALN}/ndvi.tif {RAW}/QA60.jp2")
        return

    # Weather
    if need(f"{ALN}/wx_00.tif"):
        subprocess.check_call([
            "python","scripts/ingest_weather.py",
            str(cfg["farm"]["lat"]), str(cfg["farm"]["lon"]), ndvi, ALN
        ])

    # Seeds (auto if no drone mask)
    seeds = f"{ALN}/initial_pests.tif"
    if need(seeds):
        subprocess.check_call(["python","scripts/auto_seed.py","auto", ndvi, f"{ALN}/wx_00.tif", seeds])

    # Train ConvLSTM once (tiny synthetic)
    if need("models/convlstm.h5"):
        subprocess.check_call(["python","scripts/train_convlstm.py"])

    # Build cubes for D+1 / D+2 / D+3 and infer
    jobs = [
        (0,  f"{ALN}/cube_d1.npy", f"{ALN}/risk_d+1.tif"),
        (24, f"{ALN}/cube_d2.npy", f"{ALN}/risk_d+2.tif"),
        (48, f"{ALN}/cube_d3.npy", f"{ALN}/risk_d+3.tif"),
    ]
    for start, cube, out in jobs:
        subprocess.check_call(["python","scripts/build_cube.py", ndvi, seeds, ALN, str(start), cube])
        subprocess.check_call(["python","scripts/infer_convlstm.py", cube, ndvi, "models/convlstm.h5", out])

    print("Done. Start the UI:  streamlit run app.py")

if __name__ == "__main__":
    main()
