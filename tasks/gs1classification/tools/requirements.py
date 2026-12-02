"""Print official rule and field metadata for a brick in the Benelux DIY profile."""

import argparse
import json
import sys
from catalog import TASK

sys.path.insert(0, str(TASK / "assets/python/source-readers"))
sys.path.insert(0, str(TASK / "deliverables/agenttrained/runtime"))
from diy_profile import load_diy, requirements_for


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("brick")
    args = parser.parse_args()
    data = load_diy()
    result = requirements_for(data, args.brick)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
