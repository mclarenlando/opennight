"""Payout simulator: compares deal structures across the predicted attendance range."""

DEALS = {
    "flat_150":             dict(flat=150, door_pct=0.0),
    "door_70":              dict(flat=0,   door_pct=0.70),
    "guarantee_75_plus_50": dict(flat=75,  door_pct=0.50),
}


def artist_pay(deal, attendance, ticket_price):
    d = DEALS[deal]
    return d["flat"] + d["door_pct"] * attendance * ticket_price


def simulate(draw_lo, draw_mid, draw_hi, ticket_price=12.0, venue_cost=200.0, bar_per_head=9.0):
    """Artist pay and venue net at low/mid/high attendance for each deal, plus a recommendation:
    the deal with the best artist worst-case pay among deals where the venue
    doesn't lose money at the median draw."""
    result = {}
    for name in DEALS:
        row = {}
        for label, n in (("lo", draw_lo), ("mid", draw_mid), ("hi", draw_hi)):
            pay = artist_pay(name, n, ticket_price)
            venue_net = n * ticket_price - pay + n * bar_per_head - venue_cost
            row[label] = dict(attendance=round(float(n)), artist_pay=round(float(pay), 2),
                              venue_net=round(float(venue_net), 2))
        result[name] = row
    viable = {k: v for k, v in result.items() if v["mid"]["venue_net"] >= 0} or result
    best = max(viable, key=lambda k: viable[k]["lo"]["artist_pay"])
    return dict(deals=result, recommended=best)
