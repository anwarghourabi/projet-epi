# Image de l'interface web — build multi-stage.
#   docker build -t epi-frontend frontend
# Utilisée par docker-compose.yml (à la racine) avec l'API.

# --- Étape 1 : build Angular de production ---
FROM node:24-alpine AS build
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY . .
RUN npm run build

# --- Étape 2 : nginx sert les fichiers statiques et relaie /api vers l'API ---
FROM nginx:1.29-alpine
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /app/dist/frontend/browser /usr/share/nginx/html
EXPOSE 80
HEALTHCHECK --interval=30s --timeout=5s CMD wget -qO- http://localhost/ >/dev/null || exit 1
