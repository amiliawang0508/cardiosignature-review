from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import shutil
from urllib.request import urlopen

AWS = "https://physionet-open.s3.amazonaws.com/"
PHYSIONET = "https://physionet.org/files/"
SOURCES = {"mitdb": [f"{i:03}" for i in (100,101,103,105,106,108,109,111,112,113,114,115,116,117,118,119,121,122,123,124,200,201,202,203,205,207,208,209,210,212,213,214,215,219,220,221,222,223,228,230,231,232,233,234)],
           "nstdb": ["bw", "ma", "em"], "incartdb": [f"I{i:02}" for i in range(1,76)]}

def get(dataset, record, root):
    for ext in (("hea", "dat") if dataset == "nstdb" else ("hea","atr","dat")):
        name = f"{record}.{ext}"
        dest = root / name
        if dest.exists():
            continue
        temporary = dest.with_suffix(f".{ext}.part")
        mirrors = (PHYSIONET, AWS, PHYSIONET) if dataset == "nstdb" else (AWS, PHYSIONET, AWS)
        for attempt, base in enumerate(mirrors):
            url = f"{base}{dataset}/1.0.0/{name}"
            try:
                with urlopen(url, timeout=90) as response, temporary.open("wb") as output:
                    shutil.copyfileobj(response, output)
                    size = int(response.headers.get("Content-Length", 0))
                    if size and output.tell() != size:
                        raise OSError("Incomplete download")
                temporary.replace(dest)
                break
            except OSError:
                if attempt == 2:
                    raise
    return record

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download public PhysioNet data and verify complete transfers.")
    parser.add_argument("dataset", choices=SOURCES)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=12) as executor:
        completed = executor.map(lambda r: get(args.dataset, r, args.directory), SOURCES[args.dataset])
        for total, _ in enumerate(completed, 1):
            if total % 5 == 0 or total == len(SOURCES[args.dataset]):
                print(f"{total}/{len(SOURCES[args.dataset])}", flush=True)
