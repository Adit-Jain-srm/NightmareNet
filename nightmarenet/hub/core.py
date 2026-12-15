import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

from nightmarenet.hub.model_card import generate_model_card
from nightmarenet.hub.utils import require_hf_hub

logger = logging.getLogger(__name__)


@require_hf_hub
def push_model(model_dir: str, repo_id: str, metadata_path: Optional[str] = None) -> None:
    """Upload a local model artifact directory to the Hugging Face Hub.

    Args:
        model_dir: Local directory containing the model artifacts to upload. The
            directory must already exist and be a directory.
        repo_id: Hugging Face model repository ID, for example
            ``"org-name/model-name"``. The repository is created if it does not
            already exist.
        metadata_path: Optional path to a YAML file containing model metadata.
            The YAML document must be a mapping. When provided, its values are
            used to generate ``README.md`` in ``model_dir`` before uploading.

    Returns:
        None. ``README.md`` may be written or overwritten locally as a side
        effect, followed by creation of the remote repository and upload of the
        complete directory.

    Raises:
        FileNotFoundError: If ``model_dir`` is missing or is not a directory, or
            if ``metadata_path`` is provided but does not exist.
        RuntimeError: If ``HF_TOKEN`` is not set.
        TypeError: If the metadata YAML does not contain a mapping.
        ImportError: If ``huggingface_hub`` is not installed.
        Exception: Any error raised by Hugging Face repository creation or
            upload is propagated to the caller.
    """
    from huggingface_hub import HfApi

    src_path = Path(model_dir)
    if not src_path.exists() or not src_path.is_dir():
        msg = f"Local model artifact directory context not found: {model_dir}"
        raise FileNotFoundError(msg)

    token = os.getenv("HF_TOKEN")
    if not token:
        raise RuntimeError(
            "HF_TOKEN environment variable is required for pushing models to HuggingFace Hub. "
            "Set it with: export HF_TOKEN=your_token"
        )
    api = HfApi(token=token)
    metadata: Dict[str, Any] = {}
    if metadata_path:
        metadata_file = Path(metadata_path)
        if not metadata_file.exists():
            raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
        with open(metadata_path, encoding="utf-8") as f:
            metadata = yaml.safe_load(f) or {}
        if not isinstance(metadata, dict):
            raise TypeError("Metadata YAML must contain a mapping")

    card_content = generate_model_card(repo_id, metadata)
    card_path = src_path / "README.md"
    with open(card_path, "w", encoding="utf-8") as f:
        f.write(card_content)

    logger.info("Pushing to Hub '%s' : '%s'...", model_dir, repo_id)
    api.create_repo(repo_id=repo_id, exist_ok=True, repo_type="model")
    api.upload_folder(folder_path=str(src_path), repo_id=repo_id, repo_type="model")
    logger.info("Pushing to Hub completed successfully.")


@require_hf_hub
def pull_model(repo_id: str, target_dir: str) -> None:
    """Download a model repository snapshot into a local directory.

    Args:
        repo_id: Hugging Face model repository ID, for example
            ``"org-name/model-name"``. The repository must be accessible to the
            current Hugging Face credentials.
        target_dir: Local directory in which to write the downloaded snapshot.
            It is created, including missing parent directories, when necessary.

    Returns:
        None. The repository snapshot is downloaded into ``target_dir`` as a
        local side effect. If ``HF_TOKEN`` is set, it is passed to the Hub client;
        otherwise the download is attempted without an explicit token.

    Raises:
        ImportError: If ``huggingface_hub`` is not installed.
        Exception: Any authentication, repository-access, network, download, or
            file-integrity error raised by ``snapshot_download`` is propagated to
            the caller.
    """
    from huggingface_hub import snapshot_download

    dest_path = Path(target_dir)
    dest_path.mkdir(parents=True, exist_ok=True)

    logger.info("Downloading model... '%s'", repo_id)
    token = os.getenv("HF_TOKEN")
    snapshot_download(repo_id=repo_id, local_dir=str(dest_path), token=token)
    logger.info("Model successfully downloaded to: %s", target_dir)
