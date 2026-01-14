from pathlib import Path

import yaml

class PathUtils:
    @staticmethod
    def project_root() -> Path:
        return Path(__file__).parents[2]

    @classmethod
    def config(cls, filename: str):
        file_path = cls.project_root() / "configs" / filename
        with open(file_path, "r") as f:
            return yaml.safe_load(f)

    @classmethod
    def data(cls, filename: str) -> Path:
        return cls.project_root() / "data" / filename