import os, csv, requests, datetime
KEY = os.environ["TOMTOM_KEY"]
URL = "https://api.tomtom.com/traffic/services/4/flowSegmentData/absolute/10/json"
ts = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=7))).isoformat(timespec="minutes")
new = not os.path.exists("traffic_hourly.csv")
with open("points.csv") as p, open("traffic_hourly.csv", "a", newline="") as out:
    w = csv.writer(out)
    if new:
        w.writerow(["time","name","lat","lon","currentSpeed","freeFlowSpeed","congestion","confidence"])
    for r in csv.DictReader(p):
        try:
            d = requests.get(URL, params={"key": KEY, "point": f"{r['lat']},{r['lon']}"}, timeout=20).json()["flowSegmentData"]
            cong = round(1 - d["currentSpeed"]/d["freeFlowSpeed"], 3)
            w.writerow([ts, r["name"], r["lat"], r["lon"], d["currentSpeed"], d["freeFlowSpeed"], cong, d["confidence"]])
            print("OK", r["name"], d["currentSpeed"], "km/h")
        except Exception as e:
            print("LOI", r["name"], e)
