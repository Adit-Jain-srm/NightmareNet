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
python3.12 -m venv --clear .venv
```

`--clear` recreates an existing `.venv`; preserve any custom files inside that
directory first. On Windows, use `py -3.12 -m venv --clear .venv`. Then
activate the environment using the command for your shell and install the
development and API dependencies as shown in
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
`docker compose logs api frontend`. Check the health endpoint using the host
port configured by `API_PORT` in the root `.env`; for example, when
`API_PORT=8001`, request `http://localhost:8001/api/v1/health`.

**Prevent it:** Start the Docker engine before running Compose and use the
Compose v2 command, `docker compose`.

## Port is already in use

**Symptom:** The API or frontend cannot bind its configured host port.

**Representative error:**

```text
Bind for 0.0.0.0:8000 failed: port is already allocated
```

**Fix:** Identify the process listening on the local port before stopping
anything. Stop it only after confirming it belongs to a process you own and
can safely restart; otherwise choose another host port.

On Windows PowerShell, filter for the exact local port in the `Listen` state,
then inspect the process name and path:

```powershell
$listener = Get-NetTCPConnection -LocalPort 8000 -State Listen
$listener |
  Select-Object LocalAddress, LocalPort, OwningProcess
Get-Process -Id $listener.OwningProcess | Select-Object Id, ProcessName, Path
# Stop only after confirming this is your process:
Stop-Process -Id $listener.OwningProcess
```

On macOS/Linux, inspect the listener and its command before stopping it:

```bash
listener_pid="$(lsof -nP -t -iTCP:8000 -sTCP:LISTEN)"
ps -p "$listener_pid" -o pid=,comm=,args=
# Stop only after confirming this is your process:
kill "$listener_pid"
```

If Compose is using the port, set `API_PORT=8001` or
`FRONTEND_PORT=3001` in the root `.env`, then recreate the affected service.
For `API_PORT=8001`, check the API at `http://localhost:8001/api/v1/health`.
The Compose frontend still reaches the API at `http://api:8000` over the
internal network. For a separately started local API, use
`nightmarenet dev serve --api-only --port 8001`. Point a separately started
frontend at it before launching the frontend:

```bash
export NEXT_API_REWRITE_URL=http://127.0.0.1:8001
npm run dev
```

For direct browser requests instead of the rewrite, set
`NEXT_PUBLIC_API_URL=http://localhost:8001` and allow the frontend origin in
`NIGHTMARENET_CORS_ORIGINS`.

Repeat the listener check for port `3000` if the frontend port is occupied.

**Prevent it:** Check whether another local server or Compose stack is running
before starting the project, and keep the host port settings in `.env` aligned
with the URL you open.

## `.env` settings are missing or not taking effect

**Symptom:** Compose uses unexpected ports or defaults, or the browser reports
a CORS error when the frontend calls the API directly instead of through its
same-origin rewrite.

**Representative browser error:**

```text
Blocked by CORS policy: No 'Access-Control-Allow-Origin' header is present.
```

**Fix:** Create the root `.env` from the example only when it does not already
exist, so troubleshooting does not overwrite local settings or secrets:

```bash
if [ ! -f .env ]; then
  cp .env.example .env
else
  printf '%s\n' '.env already exists; leaving it unchanged.'
fi

if [ ! -f frontend/.env ] && [ -f frontend/.env.example ]; then
  cp frontend/.env.example frontend/.env
else
  printf '%s\n' 'frontend/.env exists or has no example; leaving it unchanged.'
fi
```

Compose reads root `.env` values such as `API_PORT`, `FRONTEND_PORT`, and
`NIGHTMARENET_CORS_ORIGINS`. For local direct API/frontend development, list
the frontend origin in `NIGHTMARENET_CORS_ORIGINS`, for example:

```dotenv
NIGHTMARENET_CORS_ORIGINS=http://localhost:3000
```

For the local API process, an already-exported shell variable takes
precedence over `.env`, even when it is empty. Check and remove that override
when you want the value from `.env`:

```bash
if [ "${NIGHTMARENET_CORS_ORIGINS+x}" = x ]; then
  printf '%s\n' 'NIGHTMARENET_CORS_ORIGINS is set in this shell.'
fi
unset NIGHTMARENET_CORS_ORIGINS
```

The API reads this setting at startup. Stop and restart the local API after
editing `.env`. With Compose, first unset any shell override, inspect the
resolved value with `docker compose config`, then recreate the API with
`docker compose up -d --force-recreate api`.

**Prevent it:** Create `.env` files from the examples only when they are
missing. Update existing values intentionally, keep secrets local, and
restart the API after changing values it reads at startup.

## `make` is not available

**Symptom:** A Makefile command cannot be run from the current shell.

**Representative PowerShell error:**

```text
make : The term 'make' is not recognized as the name of a cmdlet, function,
script file, or executable program.
```

**Fix:** On Windows, use Git Bash or WSL for `make` targets, or use the
cross-platform developer CLI instead:

```bash
nightmarenet dev check
nightmarenet dev serve
```

Install the project with the `dev` and `api` extras first so the CLI and its
tools are available; see the install instructions in
[CONTRIBUTING.md](../../CONTRIBUTING.md).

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
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

Install a PyTorch build compatible with the machine's driver and platform using
the official PyTorch installation selector. If no compatible GPU is available,
set the run's `device` to `cpu`.

**Prevent it:** Check CUDA availability in the same virtual environment used to
run NightmareNet, and do not force `device: cuda` unless the installed PyTorch
build and machine can use CUDA.
