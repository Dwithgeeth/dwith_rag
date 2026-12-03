# Production deployment (Docker + Nginx + TLS)

## 1) Prerequisites on server
- Docker Engine + Docker Compose plugin installed
- Ollama running on the Docker host with `llama3.2:1b` installed. Run `ollama pull llama3.2:1b` if the model is missing.
- DNS `A` record pointing your domain to this server IP
- Ports `80` and `443` open in firewall/security group

On Linux Docker Engine, find the default Docker bridge address with `docker network inspect bridge --format '{{(index .IPAM.Config 0).Gateway}}'`. Set `OLLAMA_HOST` for the Ollama service to that address and port `11434` (for example, `172.17.0.1:11434`), then restart Ollama. This lets the app container reach the API while keeping it on the Docker bridge. [Ollama service configuration](https://docs.ollama.com/faq#how-do-i-configure-ollama-server)

## 2) Configure environment files
1. Ensure `.env` exists and contains:
   - `PINECONE_API_KEY=<your_key>`
   - `OLLAMA_MODEL=<installed-model-tag>` if overriding `llama3.2:1b`
   - `OLLAMA_BASE_URL=<ollama-server-url>` if overriding the Docker default `http://host.docker.internal:11434`
2. Create `.env.production` from [prod.env.example](prod.env.example):
   - `DOMAIN=<your-domain>`
   - `LETSENCRYPT_EMAIL=<your-email>`

## 3) Build images
Run from project root:

- `docker compose -f docker-compose.yml -f docker-compose.prod.yml build`

## 4) Issue first TLS certificate (one-time)
Run the certbot init profile before starting the proxy:

- `docker compose -f docker-compose.yml -f docker-compose.prod.yml --profile init up certbot-init`

This writes certificates into the shared Docker volume used by Nginx.

## 5) Start production stack
- `docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d`

This launches:
- `app` (internal only)
- `proxy` (public on 80/443)
- `certbot-renew` (automatic renewal loop)

## 6) Validate
- `docker compose -f docker-compose.yml -f docker-compose.prod.yml ps`
- Check Ollama from the app container with `docker compose -f docker-compose.yml -f docker-compose.prod.yml exec app sh -c 'curl -fsS "$OLLAMA_BASE_URL/api/tags"'`.
- Open `https://<your-domain>` and ask a question about the indexed document.

## 7) Operational commands
- Logs: `docker compose -f docker-compose.yml -f docker-compose.prod.yml logs -f`
- Restart: `docker compose -f docker-compose.yml -f docker-compose.prod.yml restart`
- Stop: `docker compose -f docker-compose.yml -f docker-compose.prod.yml down`

## Notes
- Nginx config is in [nginx/nginx.conf](nginx/nginx.conf) and [nginx/conf.d/rag.conf.template](nginx/conf.d/rag.conf.template).
- `certbot-renew` runs every 12 hours. After a successful renewal, reload proxy to pick up updated certs:
  - `docker compose -f docker-compose.yml -f docker-compose.prod.yml restart proxy`

## Run locally without Docker

Start Ollama with `ollama serve` if it is not already running. The app uses `http://127.0.0.1:11434` by default when run directly. With the Python dependencies installed and `PINECONE_API_KEY` set in `.env`, run `streamlit run ui.py`.
