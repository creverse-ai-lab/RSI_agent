def run(repairs):
    order = sorted(repairs, key=lambda r: -r["gain"])
    return {"repairs": [r["id"] for r in order], "audit": "separate"}
