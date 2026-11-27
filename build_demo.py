import argparse
from pathlib import Path

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Build the offline demo from evaluated scores.")
    p.add_argument("--data", type=Path, default=Path("results/demo_data.json"))
    p.add_argument("--output", type=Path, default=Path("index.html"))
    a = p.parse_args()
    source = Path(__file__).with_name("demo_template.html").read_text(encoding="utf-8-sig")
    data = a.data.read_text(encoding="utf-8")
    a.output.write_text(source.replace("__PAYLOAD__", data.replace("<", "\\u003c")), encoding="utf-8")
