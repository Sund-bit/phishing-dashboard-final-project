# syntax=docker/dockerfile:1
# Frontend image. Multi-stage: stage 1 builds Angular with Node, stage 2 serves it with Nginx.

############################ Stage 1: build
FROM node:22-alpine AS build
ENV NG_CLI_ANALYTICS=false
WORKDIR /app
COPY package*.json ./
RUN npm ci
COPY . .
RUN npx ng build --configuration production

############################ Stage 2: serve
FROM nginx:1.27-alpine AS runtime
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /app/dist/phishing-dashboard/browser /usr/share/nginx/html
EXPOSE 80
HEALTHCHECK --interval=10s --timeout=5s --start-period=10s --retries=6 \
  CMD wget -q -O /dev/null http://127.0.0.1/ || exit 1
