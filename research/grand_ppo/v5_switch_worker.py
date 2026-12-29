"""Self-contained CPU simulation worker for a private Kaggle script."""

import base64
import gzip
import hashlib
import io
import json
import subprocess
import tarfile
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

NODE_URL = "https://registry.npmjs.org/node-linux-x64/-/node-linux-x64-22.24.0.tgz"
NODE_SHA512 = "vZYPlB3Ivt4JXaj4/JyQy3FOgL8BrEwEoNMhjDA5NgzfkuuoYq3alI41jqdAMjOXbTp1Uc4mLtkU4YJFeVkKIw=="


def linux_node(root):
    with urllib.request.urlopen(NODE_URL, timeout=60) as response:
        blob = response.read()
    if hashlib.sha512(blob).digest() != base64.b64decode(NODE_SHA512):
        raise ValueError("Unexpected Node distribution")
    node = root / "node"
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as archive:
        node.write_bytes(archive.extractfile("package/bin/node").read())
    node.chmod(0o700)
    return node


def simulate(data, root, node):
    for name, source in data["files"].items():
        path = root / name
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError("Source outside worker directory")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)

    def batch(jobs):
        js = """const {play}=require('./research/grand_ppo/v5_adapt_game.cjs');
        const {jobs,clock}=JSON.parse(require('node:fs').readFileSync(0,'utf8'));
        for(const job of jobs) console.log(JSON.stringify(play(...job,clock)));"""
        output = subprocess.check_output(
            [node, "-e", js],
            cwd=root,
            input=json.dumps({"jobs": jobs, "clock": data["clock"]}).encode(),
        )
        return [json.loads(line) for line in output.splitlines()]

    jobs = data["jobs"]
    with ThreadPoolExecutor(max_workers=4) as pool:
        parts = list(pool.map(batch, [jobs[i::4] for i in range(4)]))
    rows = [parts[i % 4][i // 4] for i in range(len(jobs))]
    return {"rows": rows, "design_sha256": data["design_sha256"]}


def worker(payload):
    data = json.loads(gzip.decompress(base64.b64decode(payload)))
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        node = linux_node(root)
        print(
            subprocess.check_output([node, "-v"]).decode(),
            data["design_sha256"],
            flush=True,
        )
        start = time.monotonic()
        result = simulate(data, root, node)
        Path("timing.gz").write_bytes(
            gzip.compress(json.dumps(result).encode(), mtime=0)
        )
        print(
            "Completed",
            len(result["rows"]),
            "openings in",
            time.monotonic() - start,
            "seconds",
        )
