# Nibrun deployment

This image is a slimmed, single-process build of polyrob for Nibrun's 1 vCPU /
256 MiB guest:

- Runs the multi-tenant web console (`POLYROB_POSTURE=multitenant`) and the
  OpenAI-compatible `/v1` router in one uvicorn process.
- Persists SQLite state under `/app/data` (Nibrun's persistent volume); the
  rest of `/app` is read-only and runs as UID/GID `65534`.
- Uses `deploy/requirements-nibrun.txt`, the hash-pinned `polyrob[server]`
  dependency closure, without browsers or media extras.

## Keyless providers

Built-in keyless providers (no API key and no `Authorization` header sent):

| Provider | Base URL | Models |
| --- | --- | --- |
| `kilo-free` | `https://api.kilo.ai/api/gateway/` | `openrouter/free`, `kilo-auto/free` |
| `pollinations` | `https://text.pollinations.ai/openai` | `openai`, `openai-fast` |
| `apisfreellm` | `https://api.apisfreellm.com/v1` | `free-ai` |
| `vlm-gateway` | `https://gateway.vlm.run/v1/openai/` | `qwen/qwen3.5-0.8b`, `google/diffusiongemma-26b-a4b-it` |
| `ovhcloud` | `https://oai.endpoints.kepler.ai.cloud.ovh.net/v1` | `Qwen3.8-27B` |

`POST /v1/images/generations` generates JPEG images with Pollinations
(`GET https://image.pollinations.ai/prompt/{prompt}`) and returns `b64_json`
(default) or `url`.

The `/v1` model IDs are prefixed with the provider name, for example
`kilo-free/openrouter/free`, `pollinations/openai`, or
`apisfreellm/free-ai` (also listed by authenticated `GET /v1/models`).

## Required Nibrun environment

Set these in the Nibrun app's environment (not in the image):

- `JWT_SECRET_KEY` — at least 32 random characters.
- `POLYROB_OWNER_USERNAME` — console owner username.
- `POLYROB_OWNER_PASSWORD_HASH` — Argon2id hash of the owner password.
- `POLYROB_OWNER_USER_ID=owner` — tenant key used by console and agent.

The entrypoint sets the non-secret defaults (`POLYROB_POSTURE=multitenant`,
`SESSION_REGISTRY_BACKEND=sqlite`, `OPENAI_COMPAT_API_ENABLED=true`,
`DEFAULT_PROVIDER=kilo-free`, `DEFAULT_MODEL=openrouter/free`,
`MEMORY_BACKEND=sqlite`).

## Build locally

```sh
docker build --platform linux/amd64 -f deploy/Dockerfile.nibrun -t polyrob-nibrun .
```

Nibrun's OCI contract does not import the image's `ENTRYPOINT`, `CMD`, `ENV`,
`WORKDIR` or `EXPOSE`, so the artifact records them explicitly:

- program: `/app/deploy/entrypoint.sh`
- working directory: `/app`
- HTTP port: `8080`

The GitHub Actions workflow `.github/workflows/nibrun-image.yml` builds and
pushes `ghcr.io/wokabis/polyrob:latest` for `linux/amd64` and makes the
package public.
