"""Build the one zip you upload: <emplids>_adr_final.zip with systems/, app/ and submission/ only.

    python package_submission.py
"""
import json
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SKIP = {"__pycache__", ".DS_Store", ".ipynb_checkpoints"}
MAX_MB = 60


def main():
    team = json.load(open(HERE / "submission/team.json"))
    ids = "_".join(str(m["emplid"]) for m in team["members"])
    out = HERE / f"{ids}_adr_final.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for top in ("systems", "app", "submission"):
            for p in sorted((HERE / top).rglob("*")):
                if p.is_file() and not (set(p.parts) & SKIP):
                    z.write(p, p.relative_to(HERE))
    mb = out.stat().st_size / 1e6
    print(f"{out.name}: {mb:.1f} MB")
    if mb > MAX_MB:
        raise SystemExit(f"over the {MAX_MB} MB limit: do not include model weights")


if __name__ == "__main__":
    main()
