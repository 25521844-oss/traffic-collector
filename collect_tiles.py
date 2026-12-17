"""Lay giao thong toan TP.HCM tu TomTom Traffic Flow tiles, gom thanh o luoi 1km x 1km."""
import os, io, csv, math, datetime
import numpy as np
import requests
from PIL import Image

KEY = os.environ["TOMTOM_KEY"]
URL = "https://api.tomtom.com/traffic/map/4/tile/flow/relative/{z}/{x}/{y}.png"

# (ten vung, zoom, lat_min, lat_max, lon_min, lon_max)
AREAS = [
    ("city", 12, 10.37, 11.16, 106.36, 107.03),   # toan TP.HCM, chi duong lon
    ("core", 13, 10.68, 10.90, 106.58, 106.80),   # noi thanh, chi tiet hon
]
LAT0, LON0 = 10.30, 106.30           # goc luoi
DLAT = 1 / 111.32                    # 1 km theo vi do
DLON = 1 / (111.32 * math.cos(math.radians(10.8)))  # 1 km theo kinh do

COLORS = {"green": (43, 200, 43), "yellow": (255, 255, 55), "red": (255, 35, 35)}
WEIGHT = {"green": 0.0, "yellow": 0.5, "red": 1.0}

def lonlat_to_tile(lon, lat, z):
    n = 2 ** z
    x = int((lon + 180) / 360 * n)
    y = int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n)
    return x, y

def pixel_lonlat(z, tx, ty, size=256):
    n = 2 ** z * size
    px = tx * size + np.arange(size) + 0.5
    py = ty * size + np.arange(size) + 0.5
    lon = px / n * 360 - 180
    lat = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * py / n))))
    return np.meshgrid(lon, lat)  # [rows=y, cols=x]

def classify(img):
    a = np.asarray(img.convert("RGBA")).astype(int)
    rgb, alpha = a[..., :3], a[..., 3]
    best = np.full(alpha.shape, -1)
    best_d = np.full(alpha.shape, 1e9)
    for i, c in enumerate(COLORS.values()):
        d = np.sqrt(((rgb - np.array(c)) ** 2).sum(axis=2))
        better = d < best_d
        best = np.where(better, i, best)
        best_d = np.where(better, d, best_d)
    valid = (alpha > 200) & (best_d < 60)
    return np.where(valid, best, -1)

def fetch(z, x, y):
    r = requests.get(URL.format(z=z, x=x, y=y), params={"key": KEY}, timeout=30)
    r.raise_for_status()
    return Image.open(io.BytesIO(r.content))

def process_tile(img, z, tx, ty, acc):
    cls = classify(img)
    lon, lat = pixel_lonlat(z, tx, ty, img.size[0])
    ci = np.floor((lat - LAT0) / DLAT).astype(int)
    cj = np.floor((lon - LON0) / DLON).astype(int)
    mask = cls >= 0
    for i, j, k in zip(ci[mask], cj[mask], cls[mask]):
        acc.setdefault((i, j), np.zeros(3))[k] += 1

def run(fetch_fn=fetch, now=None):
    now = now or datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=7)))
    ts = now.isoformat(timespec="minutes")
    rows, n_req = [], 0
    for name, z, la0, la1, lo0, lo1 in AREAS:
        x0, y1 = lonlat_to_tile(lo0, la0, z)
        x1, y0 = lonlat_to_tile(lo1, la1, z)
        acc = {}
        for x in range(x0, x1 + 1):
            for y in range(y0, y1 + 1):
                try:
                    process_tile(fetch_fn(z, x, y), z, x, y, acc)
                    n_req += 1
                except Exception as e:
                    print("LOI tile", z, x, y, e)
        for (i, j), c in sorted(acc.items()):
            tot = c.sum()
            cong = sum(c[k] * WEIGHT[n] for k, n in enumerate(COLORS)) / tot
            rows.append([ts, name, z, round(LAT0 + (i + .5) * DLAT, 5), round(LON0 + (j + .5) * DLON, 5),
                         int(tot), round(cong, 3), round(c[2] / tot, 3)])
    os.makedirs("data", exist_ok=True)
    path = f"data/tiles_{now.date()}.csv"
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "area", "zoom", "cell_lat", "cell_lon", "road_pixels", "congestion", "red_share"])
        w.writerows(rows)
    print(f"OK {n_req} tile, {len(rows)} o luoi -> {path}")

if __name__ == "__main__":
    run()
