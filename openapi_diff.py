"""Small OpenAPI JSON/YAML spec comparator for likely breaking changes."""
import json, argparse
from pathlib import Path
try:
    import yaml
except ImportError:
    yaml = None

def load(path):
    text = Path(path).read_text(encoding="utf-8")
    if Path(path).suffix.lower() in {".yaml", ".yml"}:
        if yaml is None: raise RuntimeError("Install pyyaml to read YAML specs")
        return yaml.safe_load(text)
    return json.loads(text)

def compare(old, new):
    changes=[]
    old_paths, new_paths = old.get("paths",{}), new.get("paths",{})
    for path, item in old_paths.items():
        if path not in new_paths:
            changes.append({"severity":"breaking","type":"removed_endpoint","path":path,"detail":"Endpoint removed"}); continue
        for method, operation in item.items():
            if method.startswith("x-") or not isinstance(operation,dict): continue
            if method not in new_paths[path]:
                changes.append({"severity":"breaking","type":"removed_method","path":path,"detail":f"HTTP method {method.upper()} removed"}); continue
            newer=new_paths[path][method]
            old_params={(p.get("in"),p.get("name")):p for p in operation.get("parameters",[])}
            new_params={(p.get("in"),p.get("name")):p for p in newer.get("parameters",[])}
            for key,p in old_params.items():
                if key not in new_params: changes.append({"severity":"breaking","type":"removed_parameter","path":path,"detail":f"{key[1]} ({key[0]}) removed"})
            for key,p in new_params.items():
                if key not in old_params and p.get("required"): changes.append({"severity":"potentially_breaking","type":"new_required_parameter","path":path,"detail":f"New required parameter {key[1]} ({key[0]})"})
            old_codes=set(operation.get("responses",{})); new_codes=set(newer.get("responses",{}))
            for code in sorted(old_codes-new_codes):
                changes.append({"severity":"review","type":"removed_response","path":path,"detail":f"Response {code} removed"})
    for path in new_paths.keys()-old_paths.keys(): changes.append({"severity":"non_breaking","type":"added_endpoint","path":path,"detail":"New endpoint added"})
    return changes

if __name__ == "__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("old"); parser.add_argument("new"); args=parser.parse_args()
    report=compare(load(args.old),load(args.new)); print(json.dumps(report,indent=2)); print(f"\n{len(report)} changes found")
