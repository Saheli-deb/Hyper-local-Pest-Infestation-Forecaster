# scripts/infer_convlstm.py
import sys, numpy as np, rasterio, tensorflow as tf
from tensorflow.keras import layers, models

def build_model(ch=7):
    x = layers.Input(shape=(3, None, None, ch))
    y = layers.ConvLSTM2D(32, 3, padding="same", return_sequences=True)(x)
    y = layers.ConvLSTM2D(64, 3, padding="same")(y)
    y = layers.Conv2D(1, 1, activation="sigmoid")(y)
    return models.Model(x, y)

def save_like(path, arr, like_tif):
    with rasterio.open(like_tif) as src:
        meta = src.meta.copy(); meta.update(count=1, dtype="float32")
    with rasterio.open(path, "w", **meta) as dst: dst.write(arr.astype("float32"), 1)

def run(cube_npy, like_tif, weights_h5, out_tif):
    cube = np.load(cube_npy)        # (3,H,W,7)
    cube = cube[None, ...]          # (1,3,H,W,7)
    model = build_model(ch=cube.shape[-1])
    model.load_weights(weights_h5)
    pred = model.predict(cube, verbose=0)[0, :, :]  # (H,W)
    save_like(out_tif, pred, like_tif)

if __name__ == "__main__":
    # python scripts/infer_convlstm.py data/aligned/cube_d1.npy data/aligned/ndvi.tif models/convlstm.h5 data/aligned/risk_d+1.tif
    _, cube, like, w, out = sys.argv
    run(cube, like, w, out)
