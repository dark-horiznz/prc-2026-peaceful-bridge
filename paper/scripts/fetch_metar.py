"""Download the public METAR reports used by the weather features (Iowa Environmental Mesonet ASOS archive).
usage: python fetch_metar.py <output dir>"""
import os, sys, time, urllib.request
AIRPORTS = ["EDDF", "EDDM", "EGLL", "EHAM", "LEBL", "LEMD", "LFPG", "LIRF", "LSZH", "LTFM"]
FIELDS = ["tmpf", "dwpf", "drct", "sknt", "gust", "vsby", "skyl1", "skyl2", "skyl3", "skyc1", "skyc2", "skyc3", "wxcodes", "alti", "p01i", "metar"]
URL = ("https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?station={st}&" + "&".join(f"data={f}" for f in FIELDS) +
       "&year1=2025&month1=1&day1=1&year2=2026&month2=8&day2=2&tz=Etc/UTC&format=onlycomma&latlon=no&missing=M&trace=T&direct=no&report_type=3&report_type=4")
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
for st in AIRPORTS:
    p = os.path.join(out, f"{st}.csv")
    for attempt in range(4):
        if os.path.exists(p) and os.path.getsize(p) > 100000: break
        try: urllib.request.urlretrieve(URL.format(st=st), p)
        except Exception as ex: print(st, "retry:", ex); time.sleep(15)
    print(st, os.path.getsize(p) if os.path.exists(p) else "missing", flush=True); time.sleep(3)
