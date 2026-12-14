import json

path = r"f:\Projects\Control of Distrubtion Transformer\ML.ipynb"
with open(path, encoding="utf-8") as f:
    nb = json.load(f)

print("cells", len(nb["cells"]))
print("nbformat", nb.get("nbformat"))
print("metadata keys", list(nb.get("metadata", {}).keys()))
for i, c in enumerate(nb["cells"]):
    src = "".join(c.get("source", []))
    print("=" * 80)
    print(f"CELL {i} type={c['cell_type']} len={len(src)} outputs={len(c.get('outputs', []))}")
    print(src[:4000])
    if len(src) > 4000:
        print("---TRUNC---")
