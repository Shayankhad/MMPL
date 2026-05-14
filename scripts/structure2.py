from pathlib import Path

IGNORE = {".git", "__pycache__", ".venv", ".idea"}

total_py_lines = 0
total_yaml_lines = 0


def count_lines(file_path: Path) -> int:
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return sum(1 for _ in f)
    except Exception:
        return 0


def generate_tree(path, prefix=""):
    global total_py_lines, total_yaml_lines

    lines = []
    items = [
        p for p in sorted(path.iterdir(), key=lambda x: (x.is_file(), x.name))
        if p.name not in IGNORE
    ]

    for i, item in enumerate(items):
        connector = "└─ " if i == len(items) - 1 else "├─ "
        name = item.name

        if item.is_file():
            if item.suffix == ".py":
                loc = count_lines(item)
                total_py_lines += loc
                name += f" [py | {loc} lines]"
            elif item.suffix in {".yaml", ".yml"}:
                loc = count_lines(item)
                total_yaml_lines += loc
                name += f" [yaml | {loc} lines]"

        lines.append(prefix + connector + name)

        if item.is_dir():
            extension = "   " if i == len(items) - 1 else "│  "
            lines.extend(generate_tree(item, prefix + extension))

    return lines


script_dir = Path(__file__).resolve().parent
root = Path.cwd()

tree = [f"{root.name}/"]
tree.extend(generate_tree(root))

tree.append("")
tree.append(f"Total Python lines: {total_py_lines}")
tree.append(f"Total YAML lines: {total_yaml_lines}")
tree.append(f"Total lines: {total_py_lines + total_yaml_lines}")

output_file = script_dir / "structure.txt"

with open(output_file, "w", encoding="utf-8") as f:
    f.write("\n".join(tree))

print(f"Scanned: {root}")
print(f"Saved to: {output_file}")
print(f"Python lines: {total_py_lines}")
print(f"YAML lines: {total_yaml_lines}")
print(f"Total lines: {total_py_lines + total_yaml_lines}")
