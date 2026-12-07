
import os, re, sys, time, json, html
import urllib.request, urllib.error, ssl
import pandas as pd
try:
    import certifi
    CTX = ssl.create_default_context(cafile=certifi.where())
except Exception:
    CTX = ssl.create_default_context()
from common import load, CUTOFF, DATA_DIR

UA = os.environ.get("SEC_UA")
if not UA or "@" not in UA:
    sys.exit('Set your identity first:  export SEC_UA="Your Name your.email@domain.com"')
CACHE = "edgar_cache"; os.makedirs(CACHE, exist_ok=True)
PROSPECTUS = ["S-1/A", "S-1", "F-1/A", "F-1"]
ANNUAL = ["10-K", "10-K405", "20-F", "40-F"]
MAXCHARS = 12000

ERRORS = {}
def get(url, binary=False):
    key = os.path.join(CACHE, re.sub(r"[^A-Za-z0-9]", "_", url)[-180:])
    if os.path.exists(key):
        return open(key, "rb").read()
    for attempt in range(4):
        try:
            time.sleep(0.2)                                   # ~5 req/s
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Encoding": "identity"})
            data = urllib.request.urlopen(req, timeout=60, context=CTX).read()
            open(key, "wb").write(data); return data
        except urllib.error.HTTPError as e:
            if e.code in (429, 503): time.sleep(5 * (attempt + 1)); continue
            ERRORS[url] = f"HTTP {e.code}"; print(f"   ! HTTP {e.code} for {url}")
            return None
        except Exception as e:
            ERRORS[url] = repr(e)
            if attempt == 3: print(f"   ! {type(e).__name__}: {e} for {url}")
            time.sleep(3 * (attempt + 1))
    return None

def recent_filings(cik):
    raw = get(f"https://data.sec.gov/submissions/CIK{int(cik):010d}.json")
    if raw is None: return None, []
    j = json.loads(raw)
    rows = []
    def add(block):
        for i in range(len(block["form"])):
            rows.append(dict(form=block["form"][i], date=block["filingDate"][i],
                             acc=block["accessionNumber"][i], doc=block["primaryDocument"][i]))
    add(j["filings"]["recent"])
    for extra in j["filings"].get("files", []):                # older filings live in extra files
        r = get(f"https://data.sec.gov/submissions/{extra['name']}")
        if r: add(json.loads(r))
    return j, rows

def pick(rows, status, listing_date):
    if status == "established":
        c = [r for r in rows if r["form"] in ANNUAL and r["date"] <= CUTOFF]
    else:
        c = [r for r in rows if r["form"] in PROSPECTUS and r["date"] < listing_date]
        if not c:
            c = [r for r in rows if r["form"].startswith("424B") and r["date"] < listing_date]
    return max(c, key=lambda r: r["date"]) if c else None

def html_to_text(raw):
    t = raw.decode("utf-8", "ignore")
    t = re.sub(r"(?is)<(script|style|head)[^>]*>.*?</\1>", " ", t)
    t = re.sub(r"(?is)<[^>]+>", " ", t)
    t = html.unescape(t).replace("\xa0", " ")
    return re.sub(r"\s+", " ", t).strip()

HEAD = re.compile(r"(item\s*1\.?\s*business|prospectus summary|our company|company overview|overview)", re.I)
def business_text(t):
    """Heuristic: skip the table of contents (first occurrences near the top), take MAXCHARS after the real heading."""
    hits = [m.start() for m in HEAD.finditer(t) if m.start() > 0.02 * len(t)]
    start = hits[0] if hits else int(0.05 * len(t))
    return t[start:start + MAXCHARS]

def main():
    h, c, m, f = load()
    out = []
    for n, r in enumerate(c.itertuples(index=False), 1):
        j, rows = recent_filings(r.sec_cik)
        rec = dict(stock_id=r.stock_id, cik=r.sec_cik, sic=None, sic_desc=None, form=None, filing_date=None, url=None, text="")
        if j:
            rec["sic"] = j.get("sic"); rec["sic_desc"] = j.get("sicDescription")
            d = pick(rows, r.status, r.listing_date if isinstance(r.listing_date, str) else "")
            if d:
                url = f"https://www.sec.gov/Archives/edgar/data/{int(r.sec_cik)}/{d['acc'].replace('-','')}/{d['doc']}"
                raw = get(url)
                if raw:
                    rec.update(form=d["form"], filing_date=d["date"], url=url, text=business_text(html_to_text(raw)))
        out.append(rec)
        if n == 5 and all(o["sic"] is None for o in out):
            sys.exit("First 5 companies all failed (see '!' lines above). Fix that first - usually SSL certificates or the SEC_UA value.")
        print(f"{n:3d}/{len(c)} {str(r.ticker):6s} sic={rec['sic']} form={rec['form']} date={rec['filing_date']} chars={len(rec['text'])}")
    pd.DataFrame(out).to_csv("edgar_text.csv", index=False)
    print("wrote edgar_text.csv; companies with no text:", sum(1 for o in out if not o['text']))

if __name__ == "__main__":
    main()