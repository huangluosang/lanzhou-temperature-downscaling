import os, cdsapi
out_dir = r"D:\weather_lanzhou\data\era5\0.1"
os.makedirs(out_dir, exist_ok=True)
c = cdsapi.Client()
days = [f"{d:02d}" for d in range(1,32)]
times = [f"{h:02d}:00" for h in range(24)]
for m in ["01","02","03","04"]:
    c.retrieve("reanalysis-era5-land", {
        "variable":"2m_temperature","year":"2025","month":m,
        "day":days,"time":times,
        "area":[37.0,102.5,35.5,104.5],"format":"netcdf"
    }, os.path.join(out_dir, f"era5_land_2025_{m}.nc"))