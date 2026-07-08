"""ComfyUI-CES (Conditioning Enhancement Suite) extension entry point.

This module registers the CES conditioning manipulation nodes with ComfyUI
using the V3 API extension system.
"""

from typing_extensions import override
from comfy_api.latest import ComfyExtension, io

# Import node classes from nodes submodule
from .nodes import ConditioningFormula, ConditioningSVDEnhancer, ConditioningConsensusBlend


class CESExtension(ComfyExtension):
    """Extension container for ComfyUI-CES conditioning enhancement nodes."""

    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        """Return list of all CES nodes to register.

        Returns:
            List of ComfyNode classes provided by this extension
        """
        return [
            ConditioningFormula,
            ConditioningSVDEnhancer,
            ConditioningConsensusBlend,
        ]

    @override
    async def on_load(self):
        """Optional initialization when extension loads.

        Called once when ComfyUI loads this extension. Use for any
        setup that needs to happen at startup time.
        """
        pass


async def comfy_entrypoint() -> CESExtension:
    """Required entry point function for ComfyUI V3 extension system.

    ComfyUI calls this function to obtain the extension instance.

    Returns:
        CESExtension instance
    """
    return CESExtension()
