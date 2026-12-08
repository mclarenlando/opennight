"""OpenNight: one-command local app. Run:  python3 app.py   (opens your browser automatically)
Uses only the standard library plus the packages you already installed."""
import json, os, subprocess, sys, threading, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
import joblib
from opennight.payout import simulate
from opennight.pairs import PairScorer

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
if not os.path.exists("model.joblib"):
    print("First run: training the model (about 30 seconds)...")
    subprocess.run([sys.executable, "train.py"], check=True, stdout=subprocess.DEVNULL)
M = joblib.load("model.joblib")
matcher, artists, venues = M["matcher"], M["artists"], M["venues"]
scorer = PairScorer(matcher, artists, venues)

# Friendly demo names (the data is simulated, so the names are too).
GENRES = ["Indie rock", "Hip-hop", "Electronic", "R&B / soul", "Latin", "Folk / acoustic"]
A1 = ["Velvet", "Paper", "Neon", "Quiet", "Golden", "Midnight", "Static", "Hollow", "Silver", "Wild"]
A2 = ["Harbor", "Echoes", "Parade", "Tide", "Gardens", "Signals", "Collective", "Avenue", "Choir", "Club"]
VENUE_NAMES = ["The Velvet Room", "Harbor Hall", "Copper Door", "The Understudy", "Blue Lantern", "Foxglove",
               "Night Owl Social", "The Loft on 5th", "Rosewood", "The Basement", "Marigold Stage", "Cinder & Co."]
aname = lambda i: f"{A1[i % 10]} {A2[(i // 10 + i) % 10]}"
DEAL_LABELS = {"flat_150": "Flat fee of $150",
               "door_70": "70% of ticket sales",
               "guarantee_75_plus_50": "$75 guaranteed + 50% of tickets"}
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
ARTIST_GENRE = artists.set_index("artist_id").genre.to_dict()


def num(x, lo, hi, default):
    try:
        return min(hi, max(lo, float(x)))
    except (TypeError, ValueError):
        return default


def night_of(x):
    return int(num(x, 0, 6, 5))


def api_genres():
    return GENRES


def api_venues():
    return [dict(id=int(r.venue_id), name=VENUE_NAMES[int(r.venue_id)], capacity=int(r.capacity))
            for r in venues.itertuples()]


def artist_rows(s, ids, night):
    out = []
    for i in range(min(30, len(ids))):
        k = ids[i]
        out.append(dict(id=int(k), name=aname(int(k)), genre=GENRES[int(ARTIST_GENRE[int(k)])],
                        fit=round(float((s.sim.iloc[i] + 1) / 2) * 100),
                        low=round(float(s.lo.iloc[i])), mid=round(float(s.mid.iloc[i])),
                        high=round(float(s.hi.iloc[i]))))
    return out


def api_match(q):
    """Original explore view: demo venue id -> ranked demo artists."""
    v, dow = int(q["venue"][0]), night_of(q.get("night", ["5"])[0])
    return api_artists_for(dict(venue=dict(id=v), night=dow))


def api_artists_for(b):
    """Venue view: any venue (demo id or typed-in profile) -> ranked artists."""
    ven, dow = scorer.venue(b.get("venue") or {}), night_of(b.get("night", 5))
    s = scorer.artists_for_venue(ven, dow)
    ids = scorer.artists.index.to_numpy()
    order = s.sort_values("score", ascending=False).index.to_numpy()
    s = s.loc[order].reset_index(drop=True)
    rows = artist_rows(s, ids[order], dow)
    for r in rows:
        r["capacity"] = int(ven["cap"])
    return rows


def api_venues_for(b):
    """Artist view: any artist (demo id or typed-in profile) -> ranked demo venues."""
    art, dow = scorer.artist(b.get("artist") or {}), night_of(b.get("night", 5))
    s = scorer.venues_for_artist(art, dow)
    vids = scorer.venues.index.to_numpy()
    out = []
    for i in s.sort_values("score", ascending=False).index:
        vid = int(vids[i])
        # best night of the week for this artist at this venue
        wk = scorer.week(art, scorer.all_venues[i])
        out.append(dict(id=vid, name=VENUE_NAMES[vid], genre=f"Holds {int(scorer.all_venues[i]['cap'])}",
                        capacity=int(scorer.all_venues[i]["cap"]),
                        fit=round(float((s.sim[i] + 1) / 2) * 100),
                        low=round(float(s.lo[i])), mid=round(float(s.mid[i])), high=round(float(s.hi[i])),
                        best=DAYS[int(wk.mid.to_numpy().argmax())]))
    return out


def api_deals(b):
    """Any artist + any venue + a night -> crowd range, deal table, and the crowd for each night of the week."""
    art, ven = scorer.artist(b.get("artist") or {}), scorer.venue(b.get("venue") or {})
    dow = night_of(b.get("night", 5))
    price = num(b.get("price"), 0, 500, 12)
    cost = num(b.get("cost"), 0, 20000, 200)
    spend = num(b.get("spend"), 0, 200, 9)
    wk = scorer.week(art, ven)
    s = wk.iloc[dow]
    sim = simulate(s.lo, s.mid, s.hi, ticket_price=price, venue_cost=cost, bar_per_head=spend)
    deals = [dict(key=k, label=DEAL_LABELS[k], recommended=(k == sim["recommended"]),
                  slow=d["lo"], expected=d["mid"], packed=d["hi"]) for k, d in sim["deals"].items()]
    return dict(deals=deals, night=DAYS[dow], capacity=int(ven["cap"]),
                crowd=dict(low=round(float(s.lo)), mid=round(float(s.mid)), high=round(float(s.hi))),
                week=[round(float(x)) for x in wk.mid])


def api_deals_get(q):
    return api_deals(dict(artist=dict(id=int(q["artist"][0])), venue=dict(id=int(q["venue"][0])),
                          night=q.get("night", ["5"])[0], price=q.get("price", ["12"])[0]))


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def send(self, body, ctype, code=200):
        self.send_response(code); self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def reply(self, fn, *args):
        try:
            self.send(json.dumps(fn(*args)).encode(), "application/json")
        except Exception as e:
            self.send(json.dumps(dict(error="Something went wrong.")).encode(), "application/json", 500)
            print("error:", repr(e))

    def do_GET(self):
        u = urlparse(self.path); q = parse_qs(u.query)
        if u.path == "/":
            return self.send(open("ui/index.html", "rb").read(), "text/html; charset=utf-8")
        routes = {"/api/genres": lambda: api_genres(), "/api/venues": lambda: api_venues(),
                  "/api/match": lambda: api_match(q), "/api/deals": lambda: api_deals_get(q)}
        if u.path in routes:
            return self.reply(routes[u.path])
        self.send(b"Not found", "text/plain", 404)

    def do_POST(self):
        u = urlparse(self.path)
        routes = {"/api/artists-for": api_artists_for, "/api/venues-for": api_venues_for, "/api/deals": api_deals}
        if u.path not in routes:
            return self.send(b"Not found", "text/plain", 404)
        try:
            n = min(int(self.headers.get("Content-Length", 0)), 20000)
            body = json.loads(self.rfile.read(n) or b"{}")
            if not isinstance(body, dict):
                raise ValueError
        except Exception:
            return self.send(json.dumps(dict(error="Bad request.")).encode(), "application/json", 400)
        self.reply(routes[u.path], body)


if __name__ == "__main__":
    # On a hosting service the platform sets PORT: listen on all addresses and do not open a browser.
    if os.environ.get("PORT"):
        port = int(os.environ["PORT"])
        print(f"OpenNight is live on port {port}")
        try: ThreadingHTTPServer(("0.0.0.0", port), H).serve_forever()
        except KeyboardInterrupt: sys.exit()
    port = 8000
    try:
        srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    except OSError:
        print("OpenNight is already running. Opening it in your browser.")
        webbrowser.open(f"http://127.0.0.1:{port}"); sys.exit()
    print(f"OpenNight is running at http://127.0.0.1:{port}  (press Ctrl+C to stop)")
    threading.Timer(1, lambda: webbrowser.open(f"http://127.0.0.1:{port}")).start()
    try: srv.serve_forever()
    except KeyboardInterrupt: print("\nStopped.")
