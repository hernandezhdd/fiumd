"""Download the v0.2 inputs for cln, trp, bbl and lambda and the multi-protein NNP.

    cd paper/datos && python download_data.py                # all four proteins
    python download_data.py --molecules cln trp               # some of them
    python download_data.py --outdir /some/other/folder       # elsewhere

Source: Majewski et al., Nat. Commun. 14, 5739 (2023).
  - github.com/torchmd/torchmd-protein-thermodynamics (prior, starting clusters)
  - pub.htmd.org/protein_thermodynamics_data (embeddings, Models.zip)

The .psf files are not downloaded: use the ones in git, whose bead masses are
set to 12.0 (upstream has 0.0, which gives infinite initial velocities).

Per protein this writes:
  <m>_prior_force_field.yaml           same file for all four proteins
  <m>_kcenters_32clusters_coords.xtc   32 starting structures
  <long>_ca_embeddings.npy             bead types
and once multiprotein/model.ckpt, the multi-protein model from Models.zip,
checked against its MD5.

Afterwards, from paper/:
    python benchmark/check_benchmark_data.py --fix --deep
writes multiprotein/model_modified.ckpt and checks that every file opens.
"""
import argparse
import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


GH = ("https://raw.githubusercontent.com/torchmd/torchmd-protein-thermodynamics/"
      "39beeab6c8399763c8304922f8ff2d11ee0962ec/Tutorials")
HTMD = "http://pub.htmd.org/protein_thermodynamics_data"
HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64)"}

MOLECULES = {
    "cln":    ("chignolin", 10),
    "trp":    ("trpcage",   20),
    "bbl":    ("bbl",       47),
    "lambda": ("lambda",    80),
}

MULTIPROTEIN_MD5 = "264f0912bc3e896ef887e55683fdc840"   # multiprotein/model.ckpt

def get(url):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=120) as r:
        data = r.read()
    if data.lstrip()[:20].lower().startswith(b"<!doctype html"):
        raise RuntimeError(f"{url} returned an HTML page, not the file")
    return data


def write(path, data):
    path.write_bytes(data)
    print(f"  -> {path.name} ({len(data) / 1024:.1f} KB)")

def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--molecules", nargs="+", choices=list(MOLECULES), default=list(MOLECULES))
    p.add_argument("--outdir", default=str(HERE), help="folder with one subfolder per protein")
    args = p.parse_args()
    root = Path(args.outdir)

    print("=== prior force field and Models.zip ===")
    prior = get(f"{GH}/prior_force_field.yaml")
    models = zipfile.ZipFile(io.BytesIO(get(f"{HTMD}/Models.zip")))

    failed = []
    for key in args.molecules:
        long_name, nbeads = MOLECULES[key]
        out = root / key
        out.mkdir(parents=True, exist_ok=True)
        print(f"\n=== {key} ({long_name}, {nbeads} beads) ===")
        try:
            write(out / f"{key}_prior_force_field.yaml", prior)
            write(out / f"{key}_kcenters_32clusters_coords.xtc",
                  get(f"{GH}/starting_xtc/{key}_kcenters_32clusters_coords.xtc"))
            write(out / f"{long_name}_ca_embeddings.npy",
                  get(f"{HTMD}/training_data/{long_name}_ca_embeddings.npy"))
        except Exception as e:  # report and go on with the next protein
            print(f"  !! {type(e).__name__}: {e}")
            failed.append(key)

    print("\n=== multiprotein checkpoint ===")

    found = [n for n in models.namelist() if "multi" in n.lower() and n.endswith("model.ckpt")]

    if len(found) != 1:
        print(f"  !! expected one multi-protein model.ckpt in Models.zip, found {found}")
        failed.append("multiprotein")
    else:
        ckpt = models.read(found[0])
        md5 = hashlib.md5(ckpt).hexdigest()
        if md5 != MULTIPROTEIN_MD5:
            print(f"  !! {found[0]} has MD5 {md5}, expected {MULTIPROTEIN_MD5}")
            failed.append("multiprotein")
        else:
            (root / "multiprotein").mkdir(parents=True, exist_ok=True)
            write(root / "multiprotein" / "model.ckpt", ckpt)

    print("\nMD5:")
    for f in sorted(root.glob("*/*")):
        if f.suffix in {".yaml", ".xtc", ".npy", ".ckpt"}:
            print(f"{hashlib.md5(f.read_bytes()).hexdigest()}  {f.relative_to(root)}")
    if failed:
        print("\nFailed:", ", ".join(failed))
    print("\nNext, from paper/:  python benchmark/check_benchmark_data.py --fix --deep")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())