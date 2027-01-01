"""lighten_glb.py hamburger|taco writes a small copy of the model with textures a phone can hold in memory."""
import io
import json
import struct
import sys
from pathlib import Path

from PIL import Image

DISH = sys.argv[1]
ASSETS = Path(__file__).parent.parent / "assets" / DISH


def read_glb(path):
    data = path.read_bytes()
    length = struct.unpack_from("<I", data, 12)[0]
    return json.loads(data[20:20 + length]), data[28 + length:]


def write_glb(path, scene, blob):
    text = json.dumps(scene, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(blob))
                     + struct.pack("<I4s", len(text), b"JSON") + text
                     + struct.pack("<I4s", len(blob), b"BIN\0") + blob)


def shrink(encoded, factor):
    picture = Image.open(io.BytesIO(encoded))
    small = picture.resize((picture.width // factor, picture.height // factor), Image.LANCZOS)
    out = io.BytesIO()
    small.save(out, "JPEG", quality=88, subsampling=0)
    return out.getvalue()


scene, blob = read_glb(ASSETS / f"{DISH}.glb")
factors = {image["bufferView"]: 4 if image["name"].endswith("_orm") else 2 for image in scene["images"]}
packed = bytearray()
for index, view in enumerate(scene["bufferViews"]):
    start = view.get("byteOffset", 0)
    content = blob[start:start + view["byteLength"]]
    if index in factors:
        content = shrink(content, factors[index])
    view["byteOffset"], view["byteLength"] = len(packed), len(content)
    packed += content + bytes(-len(content) % 4)
scene["buffers"][0]["byteLength"] = len(packed)
write_glb(ASSETS / f"{DISH}_small.glb", scene, bytes(packed))
