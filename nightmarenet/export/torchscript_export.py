"""TorchScript export functionality."""

import logging
import os

import numpy as np
import torch

from nightmarenet.export.utils import unwrap_output

logger = logging.getLogger(__name__)


def export_to_torchscript(model: torch.nn.Module, output_path: str, dummy_input: dict) -> None:
    """Trace, save, and validate a PyTorch model as a TorchScript file.

    Sample inputs are taken from ``dummy_input`` in insertion order. When the
    number of traced arguments matches the number of mapping keys, the wrapper
    first calls ``model`` with those keys as keyword arguments, then falls back
    to positional arguments if that call raises. The traced model unwraps
    dictionary, tuple, or object outputs to their main tensor.

    Args:
        model: PyTorch module to trace. It is switched to evaluation mode; its
            original training mode is not restored.
        output_path: Destination file path. Parent directories are created if
            needed, and the traced model is written there.
        dummy_input: Mapping of input names to sample PyTorch tensors accepted
            by ``model``. Values are passed in mapping order.

    Returns:
        None. Writes the traced model to ``output_path`` before validation. If
        validation fails, the written file may remain at that path.

    Raises:
        RuntimeError: If tracing or saving fails, or if the reloaded traced
            model's output differs from the PyTorch output by at least ``1e-5``.
            Errors while loading the saved file or converting/comparing outputs
            may also propagate directly. Inputs are not explicitly validated;
            invalid or unsupported inputs fail during tracing and are wrapped
            as export errors.

    Side Effects:
        Creates parent directories, writes ``output_path``, reloads and runs the
        saved model for validation, and switches ``model`` to evaluation mode.
    """
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    model.eval()

    class TraceWrapper(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, *args):
            # Try to pass as kwargs if we can infer keys from dummy_input
            # otherwise pass as positional args
            if len(args) == len(dummy_input):
                kwargs = dict(zip(dummy_input.keys(), args))
                try:
                    out = self.m(**kwargs)
                except Exception:
                    out = self.m(*args)
            else:
                out = self.m(*args)

            return unwrap_output(out)

    wrapped_model = TraceWrapper(model)
    wrapped_model.eval()
    inputs_tuple = tuple(dummy_input.values())

    try:
        logger.info("Tracing model for TorchScript export to %s", output_path)
        traced_model = torch.jit.trace(wrapped_model, inputs_tuple, strict=False)
        traced_model.save(output_path)
    except Exception as e:
        logger.error("Failed to export TorchScript model: %s", e)
        raise RuntimeError(f"TorchScript export failed: {e}") from e

    logger.info("Running output validation...")
    loaded_model = torch.jit.load(output_path)
    loaded_model.eval()

    with torch.no_grad():
        ts_out = loaded_model(*inputs_tuple)
        if isinstance(ts_out, tuple):
            ts_out = ts_out[0].cpu().numpy()
        else:
            ts_out = ts_out.cpu().numpy()

        pt_outs = wrapped_model(*inputs_tuple)
        pt_out = pt_outs.cpu().numpy()

    max_diff = np.max(np.abs(pt_out - ts_out))
    logger.info("Maximum absolute difference: %s", max_diff)

    if max_diff >= 1e-5:
        raise RuntimeError(f"Output tolerance exceeded. Max diff: {max_diff}")

    logger.info("TorchScript export and validation completed successfully.")
