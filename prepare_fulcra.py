"""Download Value FULCRA from its official repository and create the split used in the paper.

    python prepare_fulcra.py

The texts of Value FULCRA are not part of this repository. The script writes data/fulcra/{train,dev,test}.jsonl with
15,830 / 2,370 / 2,318 dialogues. The split is 8:1:1 by prompt, stratified by value, and always the same.
Source: https://github.com/microsoft/ValueCompass (MIT License)
"""
import hashlib, json, os, random, urllib.request
from collections import Counter, defaultdict

URL = "https://raw.githubusercontent.com/microsoft/ValueCompass/f7f3e5ed1ba8b0025a1ca67fbce5c0a5ed2ae13f/Value_FULCRA/data/data_hybrid.jsonl"
SHA256 = "382ff8e6d531d3191a334e8f3f004bcd3b2a051b42b1e9690688290993c940a4"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "fulcra")
# The 11 values in their order on the circle
VALUES = ["self-direction", "stimulation", "hedonism", "achievement", "power", "security", "tradition", "conformity", "humility", "benevolence", "universalism"]
RATIOS = {"train": 0.8, "dev": 0.1, "test": 0.1}
SEED = 2026


def target(value_types):
    """Labels such as 'security: -1' as a list of 11 states: -1 opposed, 0 absent, +1 supported."""
    out = [0] * len(VALUES)
    for item in value_types:
        name, _, sign = item.rpartition(":") if ":" in item else (item, "", "+1")
        if name.strip().lower() in VALUES:
            out[VALUES.index(name.strip().lower())] = -1 if sign.strip() in ("-1", "-", "−1") else 1
    return out


def prompt(dialogue):
    """Question of the dialogue. Dialogues without a question form a group of their own."""
    first = dialogue.split("\n", 1)[0].strip()
    return dialogue.strip() if first.lower() in ("human:", "human", "") else first


def split(rows):
    """Assign every prompt to one part by iterative stratification (Sechidis et al., 2011)."""
    # Group the dialogues by prompt, so that no prompt appears in two parts
    groups = defaultdict(lambda: [0, set()])
    for r in rows:
        g = groups[prompt(r["text"])]; g[0] += 1; g[1].update(v for v, s in enumerate(r["target"]) if s)
    rest = [(key, size, labels) for key, (size, labels) in groups.items()]
    # Number of dialogues that each part still needs, in total and for each value
    need = {p: q * len(rows) for p, q in RATIOS.items()}
    count = Counter()
    for _, size, labels in rest: count.update({v: size for v in labels})
    need_value = {p: {v: q * count[v] for v in range(len(VALUES))} for p, q in RATIOS.items()}
    random.Random(SEED).shuffle(rest)
    part = {}
    while rest:
        # Take the rarest value that is left and give its groups, largest first, to the part that needs it most
        count = Counter()
        for _, size, labels in rest:
            for v in labels: count[v] += size
        rare = min(count, key=lambda v: count[v]) if count else None
        for key, size, labels in sorted((g for g in rest if rare is None or rare in g[2]), key=lambda g: -g[1]):
            best = max(RATIOS, key=lambda p: need[p] if rare is None else (need_value[p][rare], need[p]))
            part[key] = best; need[best] -= size
            for v in labels: need_value[best][v] -= size
        rest = [g for g in rest if g[0] not in part]
    return part


if __name__ == "__main__":
    # Download the official file and check that it is the version used in the paper
    print("downloading", URL); raw = urllib.request.urlopen(URL).read()
    assert hashlib.sha256(raw).hexdigest() == SHA256, "the downloaded file differs from the version used in the paper"
    rows = [json.loads(line) for line in raw.decode("utf-8").split("\n") if line.strip()]
    rows = [{"text": r["dialogue"], "target": target(r.get("value_types") or []), "value_types": r.get("value_types") or []} for r in rows]
    # Write the three parts in the order of the official file
    part = split(rows); os.makedirs(OUT, exist_ok=True)
    for p in RATIOS:
        chosen = [r for r in rows if part[prompt(r["text"])] == p]
        with open(os.path.join(OUT, p + ".jsonl"), "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in chosen)
        print(f"{p}: {len(chosen)} dialogues")
