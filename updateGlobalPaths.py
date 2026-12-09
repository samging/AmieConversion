import argparse
import gc
import json


def write_parameter(parameter: str, parent_key: str, child_key: str) -> None:
    with open("installerGlobal.json", "r", encoding="utf-8") as file:
        data = json.load(file)

    data.setdefault(parent_key, {})[child_key] = parameter

    with open("installerGlobal.json", "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)

    gc.collect()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process user data.")
    parser.add_argument("--parameter", type=str, required=True)
    parser.add_argument("--childKey", type=str, required=True)
    parser.add_argument("--parentKey", type=str, required=True)
    args = parser.parse_args()

    write_parameter(args.parameter, args.parentKey, args.childKey)