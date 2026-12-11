"""Read-only byte-for-byte inventory comparison for the legacy project."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import json
import os
from pathlib import Path


def snapshot(root):
    root=Path(root)
    files=sorted(p for p in root.rglob("*") if p.is_file() or p.is_symlink())

    def entry(path):
        name=path.relative_to(root).as_posix()
        try:
            if path.is_symlink():
                return name,{"link":os.readlink(path)}
            with path.open("rb") as stream:
                return name,[path.stat().st_size,file_digest(stream,"sha256").hexdigest()]
        except OSError:
            return name,{"unreadable":True}

    with ThreadPoolExecutor(max_workers=8) as pool:
        return dict(pool.map(entry,files))


def compare(before,after):
    return {"before_count":len(before),"after_count":len(after),
            "created":sorted(after.keys()-before.keys()),"deleted":sorted(before.keys()-after.keys()),
            "modified":sorted(k for k in before.keys()&after.keys() if before[k]!=after[k]),
            "unreadable_before":sorted(k for k,v in before.items() if isinstance(v,dict) and v.get("unreadable")),
            "unreadable_after":sorted(k for k,v in after.items() if isinstance(v,dict) and v.get("unreadable"))}


def main():
    a=argparse.ArgumentParser()
    a.add_argument("legacy",type=Path)
    a.add_argument("baseline",type=Path)
    a.add_argument("receipt",type=Path)
    options=a.parse_args()
    old=options.baseline.read_bytes()
    start=json.loads(old)
    after=snapshot(options.legacy)
    result=compare(start,after)
    from hashlib import sha256
    result["before_manifest_sha256"]=sha256(old).hexdigest()
    result["after_manifest_sha256"]=sha256(json.dumps(after,sort_keys=True).encode()).hexdigest()
    keys=("created","deleted","modified","unreadable_before","unreadable_after")
    result["passed"]=not any(result[k] for k in keys)
    with options.receipt.open("x",encoding="utf-8") as fp:
        json.dump(result,fp,indent=2)
        fp.write("\n")
    print(json.dumps(result,indent=2))
    return 0 if result["passed"] else 1


if __name__=="__main__":
    raise SystemExit(main())
