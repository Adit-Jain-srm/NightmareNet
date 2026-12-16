# Setup and Environment Troubleshooting

Use this guide for common installation, local startup, and hardware issues. It
collects the supported versions and commands from the project setup files.

## Python version

**Symptom:** Package installation stops with a version requirement error.

**Representative error:**

```text
ERROR: Package 'nightmarenet' requires a different Python: 3.8.10 not in '>=3.9'
```

**Fix:** NightmareNet supports Python 3.9–3.12 and recommends Python 3.12 for
development. Install Python 3.12, create a fresh virtual environment with it,
activate the environment, and reinstall the project:

```bash
python --version
python3.12 -m venv .venv
```

On Windows, use `py -3.12 -m venv .venv`. Then activate the environment using
the command for your shell and install the development and API dependencies as shown in
[CONTRIBUTING.md](../../CONTRIBUTING.md#install-in-editable-mode-with-all-dev-tools).

**Prevent it:** Check `python --version` before installing and use the version
recorded in `.python-version` (currently 3.12).

## Package cannot be imported

**Symptom:** A Python script or pytest cannot find the installed package.

**Representative error:**

```text
ModuleNotFoundError: No module named 'nightmarenet'
```

**Fix:** Activate the virtual environment, change to the repository root, and
install the project in editable mode:

```bash
python -m pip install -e ".[dev,api]"
python -m pytest
```

Use the same environment's `python` to install, run the CLI, and run tests. If
the package was installed under a different interpreter, activate the intended
environment and repeat the install.

**Prevent it:** Activate `.venv` before working and use `python -m pip` and
`python -m pytest` so commands use the active interpreter.

## Docker does not start

**Symptom:** `docker compose up` cannot connect to the Docker engine, or Compose
cannot start the API and frontend.

**Representative error:**

```text
Cannot connect to the Docker daemon. Is the docker daemon running?
```

**Fix:** Start Docker Desktop or the Docker Engine, then check both the engine
and Compose plugin:

```bash
docker info
docker compose version
docker compose up --build api frontend
```

If the containers start but the API is unhealthy, inspect their logs with
`docker compose logs api frontend` and check the health endpoint at
`http://localhost:8000/api/v1/health`.

**Prevent it:** Start the Docker engine before running Compose and use the
Compose v2 command, `docker compose`.

## Port is already in use

**Symptom:** The API or frontend cannot bind its configured host port.

**Representative error:**

```text
Bind for 0.0.0.0:8000 failed: port is already allocated
```

**Fix:** Find the process using the port and stop it, or choose another host
port. With Compose, set `API_PORT=8001` or `FRONTEND_PORT=3001` in the root
`.env` file. For the local API server, use
`nightmarenet dev serve --api-only --port 8001`.

To inspect and stop a process using port `8000`, use Windows PowerShell:

```powershell
netstat -ano | findstr :8000
Stop-Process -Id <PID>
```

On macOS/Linux, use:

```bash
lsof -i :8000
kill <PID>
```

Repeat for port `3000` if the frontend is affected.

**Prevent it:** Check whether another local server or Compose stack is running
before starting the project, and keep the host port settings in `.env` aligned
with the URL you open.

## `.env` settings are missing or not taking effect

**Symptom:** Compose uses unexpected ports or defaults, or the browser reports
a CORS error when the frontend calls the API directly instead of through its
same-origin rewrite.

**Representative browser error:**

```text
Access to fetch at 'http://localhost:8000/api/v1/health' from origin 'http://localhost:3000' has been blocked by CORS policy: No 'Access-Control-Allow-Origin' header is present on the requested resource.
```

**Fix:** Copy the root example file and update the values you need:

```bash
cp .env.example .env
```

Compose reads root `.env` values such as `API_PORT`, `FRONTEND_PORT`, and
`NIGHTMARENET_CORS_ORIGINS`. For local direct API/frontend development, list
the frontend origin in `NIGHTMARENET_CORS_ORIGINS`, for example:

```dotenv
NIGHTMARENET_CORS_ORIGINS=http://localhost:3000
```

The frontend's separate settings live in `frontend/.env`; create it from
`frontend/.env.example` if needed. You can inspect Compose's resolved
configuration with `docker compose config`.

**Prevent it:** Start from the checked-in example files rather than an old
`.env`, and verify the origin and host ports match the URLs used by the
frontend. Do not commit local secrets from `.env`.

## `make` is not available

**Symptom:** A Makefile command cannot be run from the current shell.

**Representative PowerShell error:**

```text
make : The term 'make' is not recognized as the name of a cmdlet, function, script file, or executable program.
```

**Fix:** On Windows, use Git Bash or WSL for `make` targets, or use the
cross-platform developer CLI instead:

```bash
nightmarenet dev check
nightmarenet dev serve
```

Install the project with the `dev` and `api` extras first so the CLI and its
tools are available; see [CONTRIBUTING.md](../../CONTRIBUTING.md#install-in-editable-mode-with-all-dev-tools).

**Prevent it:** Use `nightmarenet dev <command>` from PowerShell, macOS, or
Linux. The Makefile remains available when GNU Make and Bash are installed.

## pip dependency conflicts

**Symptom:** pip cannot resolve a compatible set of packages or reports
conflicts with packages already installed in the environment.

**Representative pip error:**

```text
ERROR: ResolutionImpossible
```

**Fix:** Create and activate a fresh virtual environment with a supported
Python version, then upgrade pip and install the project extras in that
environment:

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[dev,api]"
python -m pip check
```

If the conflict remains, keep the full pip error output and check which
dependency constraint it names before changing versions. Avoid manually
upgrading one package in a shared environment to work around a conflict.

**Prevent it:** Use a project-specific virtual environment and install the
declared extras together instead of mixing global packages with project
dependencies.

## CUDA or GPU is unavailable

**Symptom:** A GPU is installed but PyTorch does not detect CUDA, or a run
explicitly configured for CUDA fails.

**Representative error when a CUDA-only operation is forced without a usable
driver:**

```text
RuntimeError: Found no NVIDIA driver on your system.
```

The diagnostic `torch.cuda.is_available()` can also print `False`.

**Fix:** Check the NVIDIA driver and the PyTorch build in the active Python
environment:

```bash
nvidia-smi
python -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available())"
```

Install a PyTorch build compatible with the machine's driver and platform using
the official PyTorch installation selector. If no compatible GPU is available,
set the run's `device` to `cpu`.

**Prevent it:** Check CUDA availability in the same virtual environment used to
run NightmareNet, and do not force `device: cuda` unless the installed PyTorch
build and machine can use CUDA.
