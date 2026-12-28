"""Divergence Scanner: end-of-day study shortlist. Not financial advice."""
import json, sys, time, datetime as dt, pathlib
import numpy as np, pandas as pd

TOP = 10
SP500_URL = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"
# size bands: (name, minimum market cap) from largest down; the last value is the floor
BANDS = {"S&P 500": [("Large", 50e9), ("Medium", 20e9), ("Small", 0)],
         "Nasdaq": [("Large", 10e9), ("Medium", 2e9), ("Small", 5e8)],
         "SGX": [("Large", 10e9), ("Medium", 2e9), ("Small", 3e8)]}
MIN_PRICE = {"US": 5, "SG": 0.20}
MIN_DAILY_VALUE = {"US": 5e6, "SG": 5e5}

# ---------- universe ----------
def screen(query):
    import yfinance as yf
    out, offset = [], 0
    while True:
        r = yf.screen(query, offset=offset, size=250, sortField="intradaymarketcap", sortAsc=False)
        q = r.get("quotes", [])
        out += q; offset += len(q)
        if not q or offset >= r.get("total", 0): return out
        time.sleep(1)

def universe():
    from yfinance.screener.query import EquityQuery as Q
    sp = set(pd.read_csv(SP500_URL)["Symbol"].str.replace(".", "-", regex=False))
    us = screen(Q("and", [Q("is-in", ["exchange", "NMS", "NGM", "NCM", "NYQ"]), Q("gt", ["intradaymarketcap", 5e8])]))
    sg = screen(Q("and", [Q("eq", ["region", "sg"]), Q("gt", ["intradaymarketcap", 3e8])]))
    stocks = {}
    for mkt, rows in (("US", us), ("SG", sg)):
        for x in rows:
            s, cap = x.get("symbol"), x.get("marketCap") or 0
            if mkt == "SG":
                if not s.endswith(".SI") or x.get("currency") != "SGD": continue
                index = "SGX"
            elif s in sp: index = "S&P 500"
            elif x.get("exchange") in ("NMS", "NGM", "NCM"): index = "Nasdaq"
            else: continue
            if x.get("quoteType") != "EQUITY": continue
            eps = x.get("epsTrailingTwelveMonths")
            if eps is None or eps <= 0: continue
            size = next((n for n, lo in BANDS[index] if cap >= lo), None)
            if size:
                stocks[s] = dict(symbol=s, name=x.get("shortName") or s, market=mkt, index=index, size=size, cap=cap)
    return stocks

# ---------- indicators ----------
def indicators(d):
    c, v = d["Close"], d["Volume"]
    x = pd.DataFrame(index=d.index)
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    x["MACD"] = macd
    x["hist"] = macd - macd.ewm(span=9, adjust=False).mean()
    diff = c.diff()
    up = diff.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    dn = (-diff.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    x["RSI"] = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    x["OBV"] = (np.sign(diff).fillna(0) * v).cumsum()
    nvi = [1000.0]
    for i in range(1, len(d)):
        nvi.append(nvi[-1] * (c.iat[i] / c.iat[i-1]) if v.iat[i] < v.iat[i-1] else nvi[-1])
    x["NVI"] = nvi
    return x

def pivots(c, k=5, right=3, lows=True):
    a = c.values if lows else -c.values
    p = []
    for i in range(k, len(a) - right):
        if a[i] <= a[i-k:i+right+1].min() and (not p or i - p[-1] > k):
            p.append(i)
    return p

def rel(a, b, tol):
    return "equal" if abs(b - a) <= tol else ("higher" if b > a else "lower")

def classify(price, ind, lows):
    """price, ind: list of relations. Returns (class, triple) or None."""
    ext, opp = ("lower", "higher") if lows else ("higher", "lower")
    def one(p, q):
        if p == ext and q == opp: return "A"
        if p == "equal" and q == opp: return "B"
        if p == ext and q == "equal": return "C"
    k = [one(p, q) for p, q in zip(price, ind)]
    if not k or not k[-1]: return None
    return k[-1], len(k) > 1 and k[-2] == k[-1]

def rank(cls, triple):  # Ken's order: C < B2 < A2 < B3 < A3
    return 1 if cls == "C" else {("B", False): 2, ("A", False): 3, ("B", True): 4, ("A", True): 5}[(cls, triple)]

def find(close, x, lows=True, window=130, recent=15):
    """Divergences whose latest swing point is recent."""
    n = len(close)
    p = [i for i in pivots(close, lows=lows) if i >= n - window][-3:]
    if len(p) < 2 or n - 1 - p[-1] > recent: return []
    # a later close beyond the last swing point cancels the signal
    after = close.iloc[p[-1]+1:]
    if len(after) and (after.min() < close.iat[p[-1]] if lows else after.max() > close.iat[p[-1]]): return []
    price = [rel(close.iat[a], close.iat[b], close.iat[a] * 0.015) for a, b in zip(p, p[1:])]
    found = []
    for name in ("MACD", "RSI", "OBV", "NVI"):
        s = x[name]
        # indicator value = its own extreme within 3 bars of the price swing
        vals = [(s.iloc[max(i-3, 0):i+4].min() if lows else s.iloc[max(i-3, 0):i+4].max()) for i in p]
        seg = s.iloc[-window:]
        tol = (seg.max() - seg.min()) * 0.04
        r = classify(price, [rel(a, b, tol) for a, b in zip(vals, vals[1:])], lows)
        if r:
            cls, triple = r
            used = 3 if triple else 2
            found.append(dict(ind=name, cls=cls, triple=triple, rank=rank(cls, triple), pts=p[-used:],
                              vals=[float(v) for v in vals[-used:]]))
    return found

def analyse(d):
    d = d.dropna(subset=["Close", "Volume"])
    if len(d) < 210: return None
    c, x = d["Close"], indicators(d)
    found = find(c, x)
    core = [f for f in found if f["ind"] in ("MACD", "RSI")]
    if not core: return None
    best = max(core, key=lambda f: (f["rank"], f["ind"] == "MACD"))
    last = c.iat[-1]
    sma200 = c.rolling(200).mean().iat[-1]
    e50, e100 = c.ewm(span=50, adjust=False).mean().iat[-1], c.ewm(span=100, adjust=False).mean().iat[-1]
    mid, sd = c.rolling(20).mean(), c.rolling(20).std()
    why = []
    def add(pts, text): why.append([pts, text])
    label = lambda f: f"{'Triple' if f['triple'] else '2-point'} Class {f['cls']}"
    add(best["rank"] * 12, f"{label(best)} bullish divergence on {best['ind']}")
    for f in found:
        if f is not best: add(8, f"{f['ind']} also diverges ({label(f)})")
    low_rsi = x["RSI"].iloc[best["pts"][0]-3:].min()
    if low_rsi < 35: add(6, f"RSI was oversold (low {low_rsi:.0f})")
    if x["RSI"].iat[-1] > x["RSI"].iat[-4]: add(4, f"RSI turning up, now {x['RSI'].iat[-1]:.0f}")
    if x["hist"].iat[-1] > x["hist"].iat[-2]: add(5, "MACD histogram ticking up")
    if last > mid.iat[-1]:
        add(6, "Just broke above the middle Bollinger Band" if (c.iloc[-6:-1] <= mid.iloc[-6:-1]).any()
               else "Holding above the middle Bollinger Band")
    i = best["pts"][-1]
    drop = 1 - c.iat[i] / c.iloc[max(i-100, 0):i+1].max()
    if drop >= 0.30: add(8, f"Deep pullback: {drop:.0%} below the recent high (closing prices)")
    if len(best["pts"]) == 3:
        a, b = best["pts"][:2]
        line = c.iat[a] + (c.iat[b] - c.iat[a]) * (i - a) / (b - a)
        if abs(c.iat[i] / line - 1) <= 0.04: add(4, "Latest low sits on the support line through earlier lows")
    turn = next((j for j in range(i+1, len(c)) if c.iat[j] > mid.iat[j]), None)
    if turn: add(0, f"First close above the middle band after the low: {d.index[turn]:%d %b %Y}")
    if last > sma200: add(6, "Above the 200-day average")
    if x["OBV"].iat[-1] > x["OBV"].iat[-11]: add(4, "OBV rising over 10 days (money flowing in)")
    w = d.resample("W-FRI").agg({"Close": "last", "Volume": "sum"}).dropna()
    weekly = [f for f in find(w["Close"], indicators(w), window=80, recent=8) if f["ind"] in ("MACD", "RSI")]
    if weekly: add(10, f"Weekly chart also shows divergence ({weekly[0]['ind']})")
    bear = [f["ind"] for f in find(c, x, lows=False)]
    if bear: add(-10, "Caution: bearish divergence on " + ", ".join(bear))
    start = max(min(best["pts"]) - 15, 0)
    return dict(score=sum(p for p, _ in why), why=why, headline=why[0][1], price=round(float(last), 3),
                date=str(d.index[-1].date()),
                chart=dict(price=[round(float(v), 3) for v in c.iloc[start:]],
                           ind=[round(float(v), 4) for v in x[best["ind"]].iloc[start:]],
                           name=best["ind"], pts=[i - start for i in best["pts"]], vals=best["vals"]),
                trend=[["200-day MA", sma200], ["50 EMA", e50], ["100 EMA", e100], ["Bollinger middle", mid.iat[-1]],
                       ["Bollinger upper", mid.iat[-1] + 2*sd.iat[-1]], ["Bollinger lower", mid.iat[-1] - 2*sd.iat[-1]]])

def meme_like(d, market):
    d = d.dropna(subset=["Close", "Volume"])
    if len(d) < 70: return True
    c = d["Close"]
    return bool(c.iat[-1] < MIN_PRICE[market]
                or (c * d["Volume"]).iloc[-60:].mean() < MIN_DAILY_VALUE[market]
                or c.pct_change().iloc[-63:].abs().max() > 0.30)

# ---------- run ----------
def main():
    import yfinance as yf
    stocks = universe()
    syms = list(stocks)
    hits, ok = [], {"US": 0, "SG": 0}
    for i in range(0, len(syms), 80):
        batch = syms[i:i+80]
        data = yf.download(batch, period="2y", interval="1d", auto_adjust=True, group_by="ticker",
                           progress=False, threads=True)
        for s in batch:
            try:
                d = data[s].dropna(how="all")
                if d.empty: continue
                m = stocks[s]["market"]; ok[m] += 1
                if meme_like(d, m): continue
                r = analyse(d)
                if r: hits.append({**stocks[s], **r})
            except Exception as e:
                print("skip", s, e, file=sys.stderr)
        time.sleep(2)
    total = {m: sum(v["market"] == m for v in stocks.values()) for m in ok}
    print("scanned", ok, "of", total, "matches", len(hits))
    # fail loudly rather than replace good results with a half-empty scan
    if any(total[m] == 0 or ok[m] < total[m] * 0.6 for m in ok):
        sys.exit("Price data came back incomplete. Please run the scan again later.")
    write(hits, ok)

def write(hits, ok):
    hits.sort(key=lambda h: -h["score"])
    top = []
    for m in ("US", "SG"):
        for size in ("All", "Large", "Medium", "Small"):
            top += [h for h in hits if h["market"] == m and size in ("All", h["size"])][:TOP]
    top = list({h["symbol"]: h for h in top}.values())
    top.sort(key=lambda h: -h["score"])
    now = dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).strftime("%d %b %Y %H:%M SGT")
    data = json.dumps(dict(time=now, scanned=ok, hits=top), default=float).replace("<", "\\u003c")
    pathlib.Path("site").mkdir(exist_ok=True)
    pathlib.Path("site/index.html").write_text(PAGE.replace("__DATA__", data), encoding="utf-8")

PAGE = r"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Divergence Scanner</title><script src="https://cdnjs.cloudflare.com/ajax/libs/jspdf/2.5.1/jspdf.umd.min.js"></script><style>
:root{--bg:#f4f5f2;--card:#fff;--ink:#17211d;--mute:#5e6b65;--line:#dde2de;--acc:#0e6b58;--dot:#b3372f}
@media(prefers-color-scheme:dark){:root{--bg:#101513;--card:#19201d;--ink:#e8eeea;--mute:#9aa8a1;--line:#2c3732;--acc:#4cc2a6;--dot:#f0857b}}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,sans-serif}main{max-width:640px;margin:0 auto;padding:16px}
.c,details{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:12px;margin:10px 0}
.m{color:var(--mute);font-size:14px}a.go,button{display:inline-block;font:inherit;padding:8px 14px;margin:4px 4px 0 0;border-radius:10px;border:1px solid var(--line);background:var(--card);color:var(--ink);text-decoration:none}
a.go,button.on{background:var(--acc);color:var(--bg);border-color:var(--acc)}svg{width:100%;height:auto}summary{cursor:pointer}ul{padding-left:20px}
</style></head><body><main><h1>Divergence Scanner</h1><p class="m" id="info"></p><a class="go" id="run" target="_blank">🔍 Run a new scan</a>
<p class="m">Tap, sign in to GitHub, press "Run workflow", then reload this page in about 15 minutes. It also scans automatically each day.</p>
<div id="mk"></div><div id="sz"></div><div><button id="all"></button><button id="dl">⬇️ Download PDF</button><button id="pdf">📤 Share PDF</button></div><p class="m" id="pst" role="status"></p><div id="list"></div>
<p class="m">Score: divergence class (C 12, B 24, A 36, triple B 48, triple A 60) plus confirmations shown on each card. A study shortlist only, not financial advice. Check each chart yourself. Data: Yahoo Finance, may have errors or gaps.</p></main>
<script>
const D=__DATA__,$=i=>document.getElementById(i);let M="US",S="All",A=false;
const top10=m=>D.hits.filter(x=>x.market===m&&(S==="All"||x.size===S)).slice(0,10);
const esc=t=>String(t).replace(/[&<>"']/g,c=>"&#"+c.charCodeAt(0)+";");
const h=location.hostname.split(".")[0],repo=location.pathname.split("/")[1];
$("run").href="https://github.com/"+h+"/"+repo+"/actions/workflows/scan.yml";
$("info").textContent="Last scan: "+D.time+" · "+D.scanned.US+" US and "+D.scanned.SG+" SGX stocks";
function panel(v,pts,y0,label){const lo=Math.min(...v),hi=Math.max(...v),X=i=>8+i*584/(v.length-1),Y=n=>y0+100-(n-lo)/((hi-lo)||1)*90;
return `<text x="8" y="${y0+6}" fill="var(--mute)" font-size="18">${label}</text><polyline fill="none" stroke="var(--ink)" stroke-width="2" points="${v.map((n,i)=>X(i)+","+Y(n)).join(" ")}"/>`
+`<polyline fill="none" stroke="var(--acc)" stroke-width="4" points="${pts.map(p=>X(p[0])+","+Y(p[1])).join(" ")}"/>`+pts.map(p=>`<circle cx="${X(p[0])}" cy="${Y(p[1])}" r="7" fill="var(--dot)"/>`).join("")}
function bar(el,opts,cur,set){$(el).replaceChildren(...opts.map(([k,t])=>{const b=document.createElement("button");b.textContent=t;if(k===cur)b.className="on";b.onclick=()=>{set(k);draw()};return b}))}
function draw(){bar("mk",[["US","US market"],["SG","SGX"]],M,k=>M=k);bar("sz",["All","Large","Medium","Small"].map(x=>[x,x]),S,k=>S=k);
const r=top10(M);$("all").textContent=A?"▲ Hide all":"▼ Show all";
$("list").innerHTML=r.length?r.map((x,i)=>{const c=x.chart;return `<details${A?" open":""}><summary><b>${i+1}. ${esc(x.symbol)}</b> · score ${x.score}<br>${esc(x.name)}<br><span class="m">${esc(x.headline)} · ${x.index} ${x.size} · ${x.price} on ${x.date}</span></summary>
<svg viewBox="0 0 600 230">${panel(c.price,c.pts.map(p=>[p,c.price[p]]),8,"Price")}${panel(c.ind,c.pts.map((p,j)=>[p,c.vals[j]]),122,esc(c.name))}</svg>
<ul>${x.why.map(w=>`<li>${esc(w[1])} <span class="m">(${w[0]>0?"+":""}${w[0]})</span></li>`).join("")}</ul>
<p class="m">${x.trend.map(t=>t[0]+": "+(x.price>t[1]?"above":"below")+" "+(+t[1]).toFixed(2)).join("<br>")}</p></details>`}).join(""):'<div class="c">No matches in this group today.</div>'}
$("all").onclick=()=>{A=!A;draw()};
// PDF: top 10 US and top 10 SGX for the chosen size, everything expanded
const clean=t=>String(t).replace(/[\u2018\u2019]/g,"'").replace(/[\u201c\u201d]/g,'"').replace(/[\u2013\u2014]/g,"-").replace(/[^\x20-\x7e\xa0-\xff]/g,"");
function pdfName(){const [d,mon,y]=D.time.split(" "),m="JanFebMarAprMayJunJulAugSepOctNovDec".indexOf(mon)/3+1;return `Divergence patterns on ${d.padStart(2,"0")}${String(m).padStart(2,"0")}${y}.pdf`}
function makePdf(){
 const doc=new window.jspdf.jsPDF({unit:"mm",format:"a4"});let y=16;
 const room=h=>{if(y+h>284){doc.addPage();y=16}};
 const text=(t,size=10,bold=false,grey=false)=>{doc.setFont("helvetica",bold?"bold":"normal");doc.setFontSize(size);doc.setTextColor(grey?95:20);
  doc.splitTextToSize(clean(t),180).forEach(l=>{room(size*.5);doc.text(l,15,y);y+=size*.46})};
 const panel=(v,pts,label)=>{const lo=Math.min(...v),hi=Math.max(...v),X=i=>15+i*180/(v.length-1),Y=n=>y+21-(n-lo)/((hi-lo)||1)*17;
  doc.setFontSize(8);doc.setTextColor(95);doc.text(clean(label),15,y+3);
  doc.setDrawColor(40);doc.setLineWidth(.3);v.slice(1).forEach((n,i)=>doc.line(X(i),Y(v[i]),X(i+1),Y(n)));
  doc.setDrawColor(14,107,88);doc.setLineWidth(.8);pts.slice(1).forEach((q,i)=>doc.line(X(pts[i][0]),Y(pts[i][1]),X(q[0]),Y(q[1])));
  doc.setFillColor(179,55,47);pts.forEach(q=>doc.circle(X(q[0]),Y(q[1]),1.1,"F"));y+=27};
 text("Divergence patterns",18,true);text("Scanned "+D.time+" · size: "+S,10,false,true);
 text("A study shortlist only, not financial advice. Check each chart yourself. Data: Yahoo Finance, may have errors or gaps.",9,false,true);
 [["US","US market"],["SG","SGX"]].forEach(([m,title])=>{y+=4;room(90);text(title,14,true);const r=top10(m);
  if(!r.length)text("No matches in this group.");
  r.forEach((x,i)=>{y+=3;room(82);const c=x.chart;text(`${i+1}. ${x.symbol}  ${x.name}  (score ${x.score})`,12,true);
   text(`${x.headline} · ${x.index} ${x.size} · ${x.price} on ${x.date}`,9,false,true);y+=1;
   panel(c.price,c.pts.map(p=>[p,c.price[p]]),"Price");panel(c.ind,c.pts.map((p,j)=>[p,c.vals[j]]),c.name);
   x.why.forEach(w=>text("- "+w[1]+" ("+(w[0]>0?"+":"")+w[0]+")",9));
   text(x.trend.map(t=>t[0]+": "+(x.price>t[1]?"above":"below")+" "+(+t[1]).toFixed(2)).join(" | "),9,false,true)})});
 return doc;
}
function ready(){if(window.jspdf)return true;$("pst").textContent="The PDF tool did not load. Check your internet and reload.";return false}
function save(doc){const name=pdfName();doc.save(name);$("pst").textContent="Saved to your downloads: "+name}
$("dl").onclick=()=>{if(ready())save(makePdf())};
$("pdf").onclick=async()=>{if(!ready())return;
 const doc=makePdf(),name=pdfName(),file=new File([doc.output("blob")],name,{type:"application/pdf"});
 if(navigator.canShare&&navigator.canShare({files:[file]})){try{await navigator.share({files:[file],title:name.slice(0,-4)});$("pst").textContent="";return}catch(e){if(e.name==="AbortError")return}}
 save(doc)};
draw();
</script></body></html>"""

if __name__ == "__main__":
    main()
