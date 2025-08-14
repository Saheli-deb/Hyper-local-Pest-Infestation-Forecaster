# app.py
import os, streamlit as st, folium, rasterio, numpy as np
from streamlit.components.v1 import html
from scripts.utils_geo import colorize_prob, raster_bounds

st.set_page_config(page_title="Pest Risk", layout="wide")
st.title("Hyper-Local Pest Risk — ConvLSTM MVP")

ALN = "data/aligned"
r1, r2, r3 = f"{ALN}/risk_d+1.tif", f"{ALN}/risk_d+2.tif", f"{ALN}/risk_d+3.tif"
ndvi_path = f"{ALN}/ndvi.tif"
for p in [ndvi_path, r1]:
    if not os.path.exists(p):
        st.warning("Run:  `python run_demo.py`  first.")
        st.stop()

with rasterio.open(ndvi_path) as src:
    bounds = raster_bounds(src.meta)
    center = [(bounds[0]+bounds[2])/2, (bounds[1]+bounds[3])/2]

m = folium.Map(location=center, zoom_start=14, tiles="CartoDB positron")

def add_prob_layer(tif_path, name, opacity=0.75):
    with rasterio.open(tif_path) as src:
        arr = src.read(1).astype("float32")
        arr = (arr - np.nanmin(arr)) / (np.nanmax(arr)-np.nanmin(arr)+1e-6)
        png = colorize_prob(arr); tmp = tif_path + ".png"; png.save(tmp)
        folium.raster_layers.ImageOverlay(
            image=tmp, bounds=raster_bounds(src.meta),
            opacity=opacity, name=name
        ).add_to(m)

layer = st.selectbox("Layer", ["Day +1","Day +2","Day +3"])
add_prob_layer(r1 if layer=="Day +1" else r2 if layer=="Day +2" else r3, layer, 0.8)
folium.LayerControl().add_to(m)
html(m._repr_html_(), height=700)
st.caption("This MVP uses ConvLSTM trained on synthetic data. Swap in real weights after field fine-tuning.")
