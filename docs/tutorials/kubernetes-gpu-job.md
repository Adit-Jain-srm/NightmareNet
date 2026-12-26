# Optional Kubernetes GPU Job: SST-2

This example runs a small, single-cycle SST-2 training job on a Kubernetes node with an NVIDIA GPU. It is an optional deployment example: it does not change the default Docker Compose setup or add a Kubernetes requirement to CI.

The checked-in [training config](../../configs/kubernetes_sst2_gpu.yaml) pins both Hub inputs by commit:

| Input | Hub revision | Run config field |
|---|---|---|
| DistilBERT | [`12040accade4e8a0f71eabdb258fecc2e7e948be`](https://huggingface.co/distilbert/distilbert-base-uncased/tree/12040accade4e8a0f71eabdb258fecc2e7e948be) | `model.revision` |
| GLUE SST-2 | [`c825466d6bf6d570af32b1457f7c903949e239b9`](https://huggingface.co/datasets/nyu-mll/glue/tree/c825466d6bf6d570af32b1457f7c903949e239b9/sst2) | `dataset.revision` |

The revision values are commit identifiers from the Hugging Face Hub, rather than the moving `main` branch. The dataset loader resolves the `glue` alias to `nyu-mll/glue`; with an explicit revision it will not fall back to an unpinned alias if that revision cannot be loaded.

## Requirements

- A Kubernetes cluster with an NVIDIA GPU worker and a compatible NVIDIA device plugin. The plugin advertises GPUs as the extended resource `nvidia.com/gpu`; see the [NVIDIA Kubernetes device plugin](https://github.com/NVIDIA/k8s-device-plugin) setup guide.
- A GPU worker labeled `accelerator=nvidia`, or update `nodeSelector` in the Job to match your cluster's label convention.
- A default StorageClass (or set `storageClassName` in the example PVC) and permission to create a 20 Gi persistent volume claim.
- Docker and `kubectl` locally, and permission to push the built image to a registry accessible by the cluster.

The requested GPU resource is what makes the scheduler place the pod on a GPU node. The NVIDIA device plugin exposes the device to the container; a node label alone does not install the plugin or make CUDA available.

## Build the run image

Build from the source commit you want to reproduce. The supplied [`Dockerfile.gpu-job`](../../docker/Dockerfile.gpu-job) starts from a PyTorch CUDA runtime image and installs the checked-out NightmareNet source.

```bash
SOURCE_COMMIT="$(git rev-parse HEAD)"
IMAGE="ghcr.io/<your-org>/nightmarenet-gpu:${SOURCE_COMMIT}"
docker build -f docker/Dockerfile.gpu-job -t "${IMAGE}" .
docker push "${IMAGE}"
```

Replace `<your-org>` with a registry namespace the cluster can pull from. Use the same source commit in the image tag and in the local checkout when reviewing the run. The Job manifest uses a placeholder image; edit it to the image you pushed.

## Validate and run

Create the ConfigMap from the checked-in YAML so the pod uses that exact config:

```bash
kubectl create configmap nightmarenet-sst2-config \
  --from-file=kubernetes_sst2_gpu.yaml=configs/kubernetes_sst2_gpu.yaml \
  --dry-run=client -o yaml | kubectl apply -f -
```

Update the image field in [`sst2-gpu-job.yaml`](../../examples/kubernetes/sst2-gpu-job.yaml). Validate the manifest before creating resources:

```bash
kubectl apply --dry-run=client -f examples/kubernetes/sst2-gpu-job.yaml
```

`kubectl` needs a configured cluster context for API schema discovery. For offline schema validation, use `kubeconform -strict -summary examples/kubernetes/sst2-gpu-job.yaml` with its Kubernetes schemas available locally. A YAML parser can check syntax without a cluster, but does not validate Kubernetes resource schemas. Either validation checks only the manifest; neither checks that a GPU node, device plugin, registry image, or StorageClass is available. Apply the manifest to create its PVC and Job:

```bash
kubectl apply -f examples/kubernetes/sst2-gpu-job.yaml
kubectl get job,pods -l app=nightmarenet-sst2-gpu -w
```

The Job mounts the PVC at `/results`, saves the exact config used, exports the trained model, and writes evaluation output there. Follow the live logs while it runs; the container also writes them to the PVC with `tee`:

```bash
kubectl logs -f job/nightmarenet-sst2-gpu
```

After completion, the PVC contains:

| File or directory | Contents |
|---|---|
| `run-config.yaml` | The model and dataset commit identifiers and the training settings used. |
| `evaluation_results.json` | Baseline, trained, and comparison metrics. |
| `*_compliance_report.json` / `.md` | Metrics plus runtime identity, including Python and PyTorch versions, platform, and detected GPU model. These are enabled by `tracking.compliance_report: true`; the filename uses the tracker run ID. |
| `runtime.json` and `nvidia-smi.csv` | Python, PyTorch, CUDA runtime, visible GPU model, platform, and NVIDIA driver version captured at container start. |
| `training.log` | Container stdout and stderr captured by `tee`; includes training progress and warnings. |
| `model/` | Exported model and tokenizer. |
| `checkpoints/` | Phase checkpoints created during training. |

The compliance report reads the detected GPU name with `torch.cuda.get_device_name(0)`. The results and logs describe one run; exact numeric metrics can still vary with GPU model, CUDA/driver versions, and nondeterministic kernels. Record the image's source commit and the node's driver/CUDA details alongside results when comparing runs.

Useful inspection commands:

```bash
kubectl describe pod -l app=nightmarenet-sst2-gpu
kubectl get nodes -L accelerator
kubectl get pvc nightmarenet-results
```

The pod's description shows the node it landed on and its allocated resources. The compliance report records the visible GPU and framework/runtime versions from inside the container. The PVC must be mounted in a pod to inspect its files; use your storage provider's workflow or create a temporary inspection pod.

## CPU fallback

To run without a GPU, copy the config and change `model.device` to `cpu`, set `training.use_amp: false`, and reduce `training.batch_size` (for example, to `2`). In a copy of the Job manifest, remove the `nodeSelector` and the `nvidia.com/gpu` request/limit. Keep the pinned Hub revisions and result PVC. The CPU run uses the same inputs and outputs but will take longer; do not use the GPU Job unchanged on a CPU-only cluster.

## Reproducibility notes

- The model and dataset revisions are stored in the config copied to `/results/run-config.yaml` and incorporated in the generated configuration hash.
- The Docker base image tag pins the PyTorch/CUDA runtime family; the built image tag pins the NightmareNet source commit. For long-term archival, also retain the pushed image by digest, since registries can remove tags.
- A local dry run validates only the manifest. A real GPU run additionally verifies that the selected node has a functioning device plugin and compatible NVIDIA driver. Kubernetes is not required for normal development or CI.
