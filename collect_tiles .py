"""Quet giao thong TomTom theo luoi grid_hcmc_1km.csv (520 o 1km x 1km)."""
import os, io, csv, math, datetime
import numpy as np
import pandas as pd
import requests
from PIL import Image
from scipy.spatial import cKDTree

KEY = os.environ.get("TOMTOM_KEY", "")
URL = "https://api.tomtom.com/traffic/map/4/tile/flow/relative/{z}/{x}/{y}.png"
ZOOM = 14            # 14: ~120 tile/lan; 15 chi tiet hon nhung ~4 lan so tile
GRID_FILE = "grid_hcmc_1km.csv"
MAX_DIST_DEG = 0.0075   # pixel xa tam o hon ~0.8km thi bo

COLORS = [(43, 200, 43), (255, 255, 55), (255, 35, 35)]   # xanh, vang, do
WEIGHT = np.array([0.0, 0.5, 1.0])

grid = pd.read_csv(GRID_FILE, encoding="utf-8-sig")
COSLAT = math.cos(math.radians(grid.center_lat.mean()))
tree = cKDTree(np.c_[grid.center_lat.values, grid.center_lon.values * COSLAT])

def lonlat_to_tile(lon, lat, z):
    n = 2 ** z
    return (int((lon + 180) / 360 * n),
            int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n))

def pixel_lonlat(z, tx, ty, size):
    n = 2 ** z * size
    lon = (tx * size + np.arange(size) + .5) / n * 360 - 180
    lat = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * (ty * size + np.arange(size) + .5) / n))))
    return np.meshgrid(lon, lat)

def classify(img):
    a = np.asarray(img.convert("RGBA")).astype(int)
    rgb, alpha = a[..., :3], a[..., 3]
    d = np.stack([np.sqrt(((rgb - np.array(c)) ** 2).sum(axis=2)) for c in COLORS])
    best, bd = d.argmin(axis=0), d.min(axis=0)
    return np.where((alpha > 200) & (bd < 60), best, -1)

def fetch(z, x, y):
    r = requests.get(URL.format(z=z, x=x, y=y), params={"key": KEY}, timeout=30)
    r.raise_for_status()
    return Image.open(io.BytesIO(r.content))

def run(fetch_fn=fetch, now=None):
    now = now or datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=7)))
    x0, y1 = lonlat_to_tile(grid.lon_min.min() - .005, grid.lat_min.min() - .005, ZOOM)
    x1, y0 = lonlat_to_tile(grid.lon_max.max() + .005, grid.lat_max.max() + .005, ZOOM)
    counts = np.zeros((len(grid), 3))
    n_ok = 0
    for x in range(x0, x1 + 1):
        for y in range(y0, y1 + 1):
            try:
                img = fetch_fn(ZOOM, x, y)
            except Exception as e:
                print("LOI tile", x, y, e); continue
            n_ok += 1
            cls = classify(img)
            lon, lat = pixel_lonlat(ZOOM, x, y, img.size[0])
            m = cls >= 0
            if not m.any():
                continue
            dist, idx = tree.query(np.c_[lat[m], lon[m] * COSLAT])
            keep = dist < MAX_DIST_DEG
            np.add.at(counts, (idx[keep], cls[m][keep]), 1)
    tot = counts.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cong = (counts * WEIGHT).sum(axis=1) / tot
        red = counts[:, 2] / tot
        yel = counts[:, 1] / tot
    ts = now.isoformat(timespec="minutes")
    out = pd.DataFrame({"time": ts, "grid_id": grid.grid_id, "road_pixels": tot.astype(int),
                        "congestion": np.round(cong, 3), "red_share": np.round(red, 3),
                        "yellow_share": np.round(yel, 3)})
    os.makedirs("data", exist_ok=True)
    path = f"data/grid_{now.date()}.csv"
    out.to_csv(path, mode="a", header=not os.path.exists(path), index=False)
    print(f"OK {n_ok} tile, {(tot > 0).sum()}/{len(grid)} o co du lieu -> {path}")

if __name__ == "__main__":
    run()
