"""Download the SemEval-2023 Task 4 data from its official release and write it in the format of this repository.

    python prepare_semeval.py

The texts are not part of this repository. The script writes data/semeval/{train,dev,test}.jsonl with
5,393 / 1,896 / 1,576 arguments. The split is the official one (training, validation, test).
Source: https://zenodo.org/records/7879430 (Touché23-ValueEval, CC BY 4.0)
"""
import csv, hashlib, io, json, os, urllib.request

URL = "https://zenodo.org/api/records/7879430/files/{}/content"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "semeval")
PARTS = {"train": "training", "dev": "validation", "test": "test"}
# Checksums of the files used in the paper
SHA256 = {
    "arguments-training.tsv": "322f06c43e2cb0f061f865dc8e6ce9805515cccb5ec18c0bca7fc3462fa0453c",
    "arguments-validation.tsv": "706e987776cbd7c5929e47b669c7de91b01f08eace10c10bb1083fd3c4f6c8ee",
    "arguments-test.tsv": "dc1a1a214ceb60042d100197fdaaee826b3f33f6cbe864bab23169c1b7d65c76",
    "labels-training.tsv": "87ee3c0fe6760f2a6f895ed9144ad0ed076a9a5ff543820b9683aad8fd46bf12",
    "labels-validation.tsv": "383b1dbbacfdcc7948e29619391a00f177b7708f85eb8ab1808972a76fc201b5",
    "labels-test.tsv": "2e1886973652c6f657f746c94de77b98381bdc8a0a53bf0e0448a7a4a1df7b2b",
}


def table(name):
    """Rows of one official file, after checking that it is the version used in the paper."""
    raw = urllib.request.urlopen(URL.format(name)).read()
    assert hashlib.sha256(raw).hexdigest() == SHA256[name], name + " differs from the version used in the paper"
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8"), newline=None), delimiter="\t"))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for part, official in PARTS.items():
        arguments = table(f"arguments-{official}.tsv")
        labels = {r.pop("Argument ID"): r for r in table(f"labels-{official}.tsv")}
        with open(os.path.join(OUT, part + ".jsonl"), "w", encoding="utf-8") as f:
            for a in arguments:
                # Input: conclusion, stance and premise. Target: the 20 values in the order of the official file
                text = f'{a["Conclusion"]} [{a["Stance"]}] {a["Premise"]}'
                row = {"id": a["Argument ID"], "text": text, "target": [int(x) for x in labels[a["Argument ID"]].values()]}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{part}: {len(arguments)} arguments")
