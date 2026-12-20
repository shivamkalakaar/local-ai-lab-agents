"""Include the Next export in distribution wheels; editable checkouts serve web/out."""
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class StaticExport(BuildHookInterface):
    def initialize(self, version, build_data):
        if version == "editable":
            return
        export = Path(self.root) / "web" / "out"
        if not (export / "index.html").is_file():
            raise FileNotFoundError("Build the static interface with npm run build in web/ before packaging.")
        build_data["force_include"][str(export)] = "legal_rag/static"
