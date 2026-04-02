from pathlib import Path

IGNORE = {".git", "__pycache__", ".venv", ".idea"}

def generate_tree(path, prefix=""):
    lines = []
    items = [
        p for p in sorted(path.iterdir(), key=lambda x: (x.is_file(), x.name))
        if p.name not in IGNORE
    ]

    for i, item in enumerate(items):
        connector = "└─ " if i == len(items) - 1 else "├─ "
        lines.append(prefix + connector + item.name)

        if item.is_dir():
            extension = "   " if i == len(items) - 1 else "│  "
            lines.extend(generate_tree(item, prefix + extension))

    return lines


script_dir = Path(__file__).resolve().parent   # where the script lives
root = Path.cwd()                               # directory you run it from

tree = [f"{root.name}/"]
tree.extend(generate_tree(root))

output_file = script_dir / "structure.txt"

with open(output_file, "w", encoding="utf-8") as f:
    f.write("\n".join(tree))

print(f"Scanned: {root}")
print(f"Saved to: {output_file}")
