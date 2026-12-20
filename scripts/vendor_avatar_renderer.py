"""Reproduce the pinned, offline Three.js subset. No npm/node installation.

Run intentionally when updating/checking vendor assets; never runs at startup.
Only explicit archive members are read and registry SHA-512 is verified.
"""
import base64
import hashlib
import io
import json
from pathlib import Path
import tarfile
import urllib.request

VERSION="0.186.1"
FILES=("build/three.module.js","build/three.core.js","examples/jsm/exporters/GLTFExporter.js",
       "examples/jsm/loaders/GLTFLoader.js","examples/jsm/utils/BufferGeometryUtils.js",
       "examples/jsm/utils/SkeletonUtils.js","LICENSE")


def fetch_package(package, version):
    with urllib.request.urlopen(f"https://registry.npmjs.org/{package}/{version}",timeout=20) as stream:
        metadata=json.load(stream)
    url=metadata["dist"]["tarball"]
    if not url.startswith("https://registry.npmjs.org/"):
        raise ValueError("Unexpected package source")
    with urllib.request.urlopen(url,timeout=30) as stream:
        archive=stream.read(20_000_001)
    if len(archive)>20_000_000:
        raise ValueError("Package archive exceeds download limit")
    expected=metadata["dist"]["integrity"]
    actual="sha512-"+base64.b64encode(hashlib.sha512(archive).digest()).decode()
    if actual!=expected:
        raise ValueError("Package integrity mismatch")
    return metadata,archive


def main():
    metadata,archive=fetch_package("three",VERSION)
    root=Path(__file__).resolve().parents[1]/"assets/rin/web/vendor"
    with tarfile.open(fileobj=io.BytesIO(archive),mode="r:gz") as tar:
        for name in FILES:
            member=tar.getmember("package/"+name)
            if member.size>5_000_000 or not member.isfile():
                raise ValueError("Unexpected package member")
            output=root/name
            output.parent.mkdir(parents=True,exist_ok=True)
            output.write_bytes(tar.extractfile(member).read())
    (root/"version.json").write_text(json.dumps({"package":"three","version":VERSION,"source":metadata["dist"]["tarball"],"integrity":metadata["dist"]["integrity"],"integrity_verified":True},indent=2)+"\n",encoding="utf-8")
    print("Verified and vendored Three.js",VERSION)


if __name__=="__main__":
    main()
