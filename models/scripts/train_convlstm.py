# scripts/train_convlstm.py
import os, numpy as np, tensorflow as tf
from tensorflow.keras import layers, models, callbacks

# Build a small ConvLSTM
def build_model(ch=7):
    x = layers.Input(shape=(3, 64, 64, ch))
    y = layers.ConvLSTM2D(32, 3, padding="same", return_sequences=True)(x)
    y = layers.ConvLSTM2D(64, 3, padding="same")(y)
    y = layers.Conv2D(1, 1, activation="sigmoid")(y)
    return models.Model(x, y)

# Create synthetic sequences: seeds diffuse down-wind & prefer low NDVI
def make_batch(batch=32, H=64, W=64):
    X = np.zeros((batch, 3, H, W, 7), "float32")
    Y = np.zeros((batch, H, W, 1), "float32")
    for i in range(batch):
        ndvi = np.random.uniform(0.2, 0.9, (H,W)).astype("float32")
        pests = np.zeros((H,W), "float32")
        # random seeds
        pts = np.random.randint(0, H, (50,2))
        pests[pts[:,0], pts[:,1]] = 1.0
        # random wind (constant over 24h but different blocks)
        ang = np.random.uniform(0, 2*np.pi)
        u = np.cos(ang)*np.ones((H,W), "float32")
        v = np.sin(ang)*np.ones((H,W), "float32")
        rh = np.random.uniform(50, 90, (H,W)).astype("float32")
        temp = np.random.uniform(18, 34, (H,W)).astype("float32")
        prec = np.random.uniform(0, 3, (H,W)).astype("float32")
        frame = lambda: np.stack([pests, ndvi, temp, rh, u, v, prec], axis=-1)
        X[i,0] = frame()
        # simple rule to create "tomorrow" label
        kernel = np.array([[0,0.1,0],
                           [0.2,0.4,0.2],
                           [0,0.1,0]], "float32")
        landed = tf.nn.conv2d(pests[None,...,None], kernel[...,None,None], strides=1, padding="SAME")[0,:,:,0].numpy()
        landed *= (1-ndvi)*np.clip((rh-60)/30,0,1)
        pests_tomorrow = np.clip(pests + landed, 0, 1)
        X[i,1] = frame()
        X[i,2] = frame()
        Y[i,:,:,0] = pests_tomorrow
    return X, Y

def main():
    model = build_model(7)
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["AUC"])
    Xtr, Ytr = make_batch(256)
    Xva, Yva = make_batch(64)
    model.fit(Xtr, Ytr, validation_data=(Xva,Yva), epochs=6,
              batch_size=8, callbacks=[callbacks.EarlyStopping(patience=2, restore_best_weights=True)])
    os.makedirs("models", exist_ok=True)
    model.save_weights("models/convlstm.h5")
    print("Saved weights → models/convlstm.h5")

if __name__ == "__main__":
    main()
