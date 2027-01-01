# Raw float32 / int32 / uint8 files, so the tinygrad side needs no NumPy.
import json, os
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
def manifest(): return json.load(open(f"{D}/manifest.json"))
