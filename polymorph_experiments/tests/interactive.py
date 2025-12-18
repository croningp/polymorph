from pathlib import Path
import json
CONFIG = Path(".").resolve() / "configs" / "polymorph_configuration_all.json"

with open(CONFIG) as fd:
    cfg = json.load(fd)

from polymorphcracker import PolymorphManager

mgr = PolymorphManager(cfg)