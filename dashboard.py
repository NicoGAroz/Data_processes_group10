"""Dashboard prototype for the memo (Chapter 4, Consumption Mode). Loads the saved model, it does not train anything.

Run it from the repository folder, after the ETL has filled the mart:
    python dashboard.py                  -> writes dashboard.html with the 44 surgeries, open it in a browser
    python dashboard.py --free-beds 25   -> another number of free ICU beds
    python dashboard.py --memo           -> short version, as in the memo figure
The model is in icu_model.json (created by train_model.py). The 44 example patients were not used to train it.
NOT in MOVER: the number of free ICU beds (example value) and whether a surgery is elective (see could_wait)."""
import argparse, datetime, html, json, numpy as np
from common import MODEL_FILE, example_day, load_mart, model_input

a = argparse.ArgumentParser()
a.add_argument("--url"); a.add_argument("--out", default="dashboard.html")
a.add_argument("--free-beds", type=int, default=21); a.add_argument("--memo", action="store_true")
a = a.parse_args()

URGENT_WORDS = ("EMERGEN", "TRAUMA", "FRACTURE", "RUPTURE", "DEBRIDEMENT", "CRANI", "EMBOLIZATION")

def could_wait(name, asa, preop_days):
    """Our assumption, to be confirmed by clinicians: ASA 1 to 3, admitted on the day of surgery, no urgent word in the name."""
    return asa <= 3 and preop_days == 0 and not any(w in name.upper() for w in URGENT_WORDS)

PLAIN = {  # MOVER procedure name (start) -> short name for the screen
    "REPAIR, ARTERY, FEMORAL": "Femoral artery repair", "CREATION, BYPASS, ARTERIAL": "Leg artery bypass",
    "CABG": "Heart bypass", "REMOVAL, INFERIOR VENA": "Vena cava filter removal", "FIXATION, RIB": "Rib fixation",
    "CRANIECTOMY": "Craniectomy", "ORIF, FRACTURE, FEMUR": "Femur fracture repair", "LAPAROSCOPY, DIAGNOSTIC": "Diagnostic laparoscopy",
    "IRRIGATION AND DEBRIDEMENT, UPPER": "Arm wound cleaning", "IRRIGATION AND DEBRIDEMENT, LOWER": "Leg wound cleaning",
    "ANGIOGRAM, VESSEL, CEREBRAL": "Brain embolization", "CHOLECYSTOSTOMY": "Gallbladder drainage",
    "DEBRIDEMENT, WITH SPLIT": "Wound cleaning, skin graft", "IR ANGIO PELVIS": "Pelvic angiogram",
    "LAPAROTOMY, EXPLORATORY, EMERGENT": "Emergency laparotomy", "CYSTOSCOPY, WITH URETERAL STENT": "Ureteral stent",
    "IR BIOPSY BONE": "Bone biopsy", "EXAM UNDER ANESTHESIA": "Exam under anesthesia", "REPAIR, HERNIA, HIATAL": "Hiatal hernia repair",
    "CONVERSION, PREVIOUS HIP": "Hip replacement", "CATHETERIZATION, HEART": "Heart catheterization", "CLOSURE, FLAP": "Flap closure",
    "CYSTOURETHROSCOPY": "Urethra repair", "CHOLECYSTECTOMY": "Gallbladder removal", "BRONCHOSCOPY": "Bronchoscopy",
    "REPLACEMENT, DEEP BRAIN": "Brain stimulator change", "TURBT": "Bladder tumor removal",
    "HYSTERECTOMY, VAGINAL": "Vaginal hysterectomy", "EXCISION, MASS, NECK": "Neck mass removal", "EGD": "Upper endoscopy", "WIDE LOCAL EXCISION": "Skin lesion removal", "DECOMPRESSION, SPINE": "Spine decompression",
    "HYSTERECTOMY, TOTAL, ABDOMINAL, ROBOT": "Robotic hysterectomy", "HYSTERECTOMY, TOTAL, ABDOMINAL": "Abdominal hysterectomy",
    "IR NEPHROSTOMY TUBE": "Kidney drainage tube", "SACROCOLPOPEXY": "Pelvic prolapse repair",
    "REPAIR, STENOSIS, NOSE": "Nasal repair", "CYSTOSCOPY, WITH RETROGRADE PYELOGRAM": "Kidney stone removal"}

m = json.loads(MODEL_FILE.read_text(encoding="utf8"))
age = (datetime.date.today() - datetime.date.fromisoformat(m["trained_on"])).days
print(f"Model trained on {m['trained_on']}" + (". Older than three months: run train_model.py again" if age > 92 else ""))
df = load_mart(a.url)
df = df[example_day(df)]
X = model_input(df, m["procedure_rate"], m["overall_rate"])[m["features"]].fillna(dict(zip(m["features"], m["median"])))
prob = 1 / (1 + np.exp(-(((X - m["mean"]) / m["scale"]) @ np.array(m["coef"]) + m["intercept"])))

rows = [(q, n, could_wait(n, asa, d)) for q, n, asa, d in zip(prob, df.procedure_nm, df.asa_class, df.preop_days)]
rows.sort(key=lambda r: -r[0])
need = [r for r in rows if r[0] >= m["cutoff"]]
wait, keep, none = [r for r in need if r[2]], [r for r in need if not r[2]], [r for r in rows if r[0] < m["cutoff"]]
short = len(need) - a.free_beds
print(f"{len(rows)} surgeries | {len(need)} need a bed | {a.free_beds} free | {max(short, 0)} short | {len(wait)} could be postponed")

BLUE, ORANGE, GRAY = "#1f77a4", "#d9662b", "#9fb1bc"
plain = lambda name: html.escape(next((v for k, v in PLAIN.items() if name.startswith(k)), name.capitalize()))
color = lambda r: GRAY if r[0] < m["cutoff"] else ORANGE if r[2] else BLUE

def arc(start, end, col, r, width, cx, cy):
    """Part of a ring. Angles in degrees, 0 = left, clockwise."""
    if end - start < 0.01: return ""
    if end - start >= 360: end = start + 359.99
    x1, y1, x2, y2 = (cx - r * np.cos(np.radians(start)), cy - r * np.sin(np.radians(start)),
                      cx - r * np.cos(np.radians(end)), cy - r * np.sin(np.radians(end)))
    return (f"<path d='M{x1:.1f},{y1:.1f}A{r},{r} 0 {int(end - start > 180)} 1 {x2:.1f},{y2:.1f}' "
            f"fill=none stroke='{col}' stroke-width={width} />")

def gauge():
    """Beds needed against beds free. The part above the free beds is orange."""
    top = int(np.ceil(max(len(need), a.free_beds) * 1.3 / 10) * 10)
    deg = lambda beds: 180 * beds / top
    t = np.radians(deg(a.free_beds)); mark = [f"{122 - k * np.cos(t):.1f},{118 - k * np.sin(t):.1f}" for k in (63, 102)]
    lx, ly = 122 - 106 * np.cos(t), 118 - 106 * np.sin(t)
    return (f"<svg style='margin-top:22px' width=244 height=148 role=img aria-label='{len(need)} ICU beds needed, {a.free_beds} free'>"
            + arc(0, 180, "#dfe8ed", 80, 28, 122, 118) + arc(0, deg(min(len(need), a.free_beds)), BLUE, 80, 28, 122, 118)
            + arc(deg(a.free_beds), deg(max(len(need), a.free_beds)), "#b8501b" if short > 0 else "#dfe8ed", 80, 28, 122, 118)
            + f"<path d='M{mark[0]}L{mark[1]}' stroke='#12293a' stroke-width=3 />"
            f"<text x={lx:.0f} y={ly:.0f} text-anchor={'start' if lx > 122 else 'end'} font-weight=bold>{a.free_beds} free</text>"
            f"<text x=122 y=108 text-anchor=middle font-size=42 font-weight=bold>{len(need)}</text>"
            f"<text x=122 y=130 text-anchor=middle>needed</text><text x=42 y=139 text-anchor=middle class=g>0</text>"
            f"<text x=202 y=139 text-anchor=middle class=g>{top}</text></svg>")

def donut():
    out, start = "", 90
    for group, col in ((wait, ORANGE), (keep, BLUE), (none, GRAY)):
        end = start + 360 * len(group) / len(rows)
        out += arc(start + 1, end - 1, col, 47, 25, 62, 62) if group else ""
        start = end
    legend = "".join(f"<div><i style='background:{c}'></i><b>{len(g)}</b> {t}</div>" for g, c, t in
                     ((wait, ORANGE, "could be postponed"), (keep, BLUE, "keep as planned"), (none, GRAY, "no ICU bed")))
    return (f"<div class=d><svg width=124 height=124 role=img aria-label='Surgeries by group'>{out}<text x=62 y=73 text-anchor=middle font-size=32 "
            f"font-weight=bold>{len(rows)}</text></svg><div class=l>{legend}</div></div>")

def bars(group, extra=""):
    return "".join(f"<div class=b><span>{plain(r[1])}</span><div><i style='width:{r[0]:.0%};background:{color(r)}'></i></div>"
                   f"<b>{r[0]:.0%}</b></div>" for r in group) + extra

pick = [rows[k] for k in np.linspace(0, len(rows) - 1, 10).astype(int)] if a.memo else rows
half = (len(pick) + 1) // 2
kpi = lambda n, t, cls="": f"<div class='c k {cls}'>{t}<b>{n}</b></div>"
open(a.out, "w", encoding="utf8").write(f"""<!doctype html><html lang=en><meta charset=utf8><title>ICU beds for tomorrow</title><style>
*{{box-sizing:border-box}}body{{margin:{"0" if a.memo else "20px auto"};width:800px;color:#12293a;font:17px/1.2 Carlito,Calibri,sans-serif;background:#fff}}
main{{background:#dcebf4;border-radius:10px;padding:12px;display:grid;gap:10px;grid-template-columns:repeat(12,1fr)}}
h1{{grid-column:span 4;margin:0;font-size:29px;line-height:1.05;align-self:center;color:#0f3d5c;text-transform:uppercase}}
.c{{background:#fff;border-radius:8px;padding:9px 12px;box-shadow:0 1px 3px #0f3d5c33}}h2{{margin:0 0 6px;font-size:18px;text-align:center}}
.k{{grid-column:span 2;text-align:center;font-size:16px;padding:9px 4px}}.k b{{display:block;font-size:44px;line-height:1.05}}.short{{background:#b8501b;color:#fff}}
.t{{grid-column:span 4}}.w{{grid-column:span 12}}svg{{display:block;margin:auto;font:17px Carlito,Calibri,sans-serif;fill:#12293a;overflow:visible}}.g{{fill:#52616a}}
.l div{{white-space:nowrap;margin-top:3px}}.l i{{display:inline-block;width:13px;height:13px;border-radius:3px;margin-right:6px}}.l{{width:max-content;margin:6px auto 0}}
.b{{display:flex;align-items:center;gap:8px;padding:4px 0}}.b span{{width:178px}}.b div{{flex:1;height:14px;background:#e8eef2;border-radius:4px}}.b i{{display:block;height:14px;border-radius:4px}}.b>b{{width:38px;text-align:right}}
.p .b{{flex-wrap:wrap;gap:3px 8px;padding:5px 0}}.p .b span{{flex:1 0 100%}}.two{{display:grid;grid-template-columns:1fr 1fr;gap:0 26px}}
small{{display:block;font-size:15px;color:#52616a;text-align:center}}</style><main>
<h1>ICU beds for tomorrow</h1>{kpi(len(rows), "Surgeries")}{kpi(len(need), "ICU beds needed")}{kpi(a.free_beds, "ICU beds free")}
{kpi(short, "Beds short", "short") if short > 0 else kpi(-short, "Beds to spare")}
<div class="c t"><h2>ICU beds: needed and free</h2>{gauge()}</div>
<div class="c t"><h2>Planned surgeries</h2>{donut()}</div>
<div class="c t p"><h2>Could be postponed</h2>{bars(wait[:4])}<small>{f"and {len(wait) - 4} more. " if len(wait) > 4 else ""}Doctors decide</small></div>
<div class="c w"><h2>Probability of needing the ICU{f" ({len(pick)} of the {len(rows)} surgeries)" if a.memo else ""}</h2>
<div class=two><div>{bars(pick[:half])}</div><div>{bars(pick[half:])}</div></div></div></main></html>""")
