from typing import Any
import torch.nn as nn
from .cel_purify_v2 import CelPurifyV2
from .cel_purify_v3 import CelPurifyV3


class CelPurify:
    VERSIONS = {
        2: CelPurifyV2,
        3: CelPurifyV3
    }

    def __new__(cls, version: int = 3, **kwargs: Any) -> nn.Module:
        return cls.VERSIONS[version](**kwargs)

