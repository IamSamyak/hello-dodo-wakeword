"""Resumably download user-approved background files with recorded licensing metadata."""
import argparse
import csv
import hashlib
import logging
import urllib.request
from pathlib import Path
from _common import ROOT, get_config, configure_logging

def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/dodo.yml")
    p.add_argument("--sources", required=True, help="CSV with url,filename,license,attribution,sha256")
    args = p.parse_args(); configure_logging(); cfg = get_config(args.config)
    source_file = Path(args.sources); source_file = source_file if source_file.is_absolute() else ROOT / source_file
    dest_root = Path(cfg["data"]["background_train"]); dest_root.mkdir(parents=True, exist_ok=True)
    manifest_path = dest_root / "download_manifest.csv"
    prior = []
    if manifest_path.exists():
        with manifest_path.open(newline="", encoding="utf-8") as existing:
            prior = list(csv.DictReader(existing))
    with source_file.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(line for line in stream if not line.lstrip().startswith("#")):
            required = (row.get("url"), row.get("filename"), row.get("license"))
            if not all(required): raise ValueError("Each source requires URL, filename, and license fields")
            dest = dest_root / Path(row["filename"]).name
            if dest.exists():
                logging.info("Keeping existing download: %s", dest)
                continue
            partial = dest.with_suffix(dest.suffix + ".part")
            offset = partial.stat().st_size if partial.exists() else 0
            request = urllib.request.Request(row["url"], headers={"Range": f"bytes={offset}-"} if offset else {})
            with urllib.request.urlopen(request, timeout=120) as response:
                resumed = offset > 0 and getattr(response, "status", 200) == 206
                if offset and not resumed:
                    partial.unlink(missing_ok=True); offset = 0
                with partial.open("ab" if resumed else "wb") as output:
                    while chunk := response.read(1024 * 1024): output.write(chunk)
            expected = row.get("sha256", "").strip().lower()
            if expected:
                actual = hashlib.sha256(partial.read_bytes()).hexdigest()
                if actual != expected: raise ValueError(f"SHA256 mismatch for {dest.name}: {actual}")
            partial.replace(dest)
            prior.append({"path": str(dest), "url": row["url"], "license": row["license"],
                          "attribution": row.get("attribution", ""), "sha256": expected})
            with manifest_path.open("w", newline="", encoding="utf-8") as manifest:
                writer = csv.DictWriter(manifest, fieldnames=["path", "url", "license", "attribution", "sha256"])
                writer.writeheader(); writer.writerows(prior)
            logging.info("Downloaded %s (license: %s; attribution: %s)", dest, row["license"], row.get("attribution", ""))
    return 0

if __name__ == "__main__": raise SystemExit(main())
