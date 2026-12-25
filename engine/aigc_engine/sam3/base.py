"""`BaseModelConfig` from mlx-vlm 0.8.3 (MIT), models/base.py."""

import inspect


class BaseModelConfig:
    @classmethod
    def from_dict(cls, params):
        if not params:
            return cls()
        return cls(**{k: v for k, v in params.items() if k in inspect.signature(cls).parameters})

    def to_dict(self):
        return {k: v for k, v in self.__dict__.items() if v is not None}
