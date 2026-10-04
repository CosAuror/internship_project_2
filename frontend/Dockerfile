# Сборка
FROM node:22-alpine AS builder

WORKDIR /app

# Копируем package.json
COPY package*.json ./
RUN npm ci

# Копируем исходный код и собираем
COPY . .
ARG VITE_API_URL=http://localhost:8000
ENV VITE_API_URL=$VITE_API_URL
RUN npm run build

# Финальный образ — nginx для отдачи статики
FROM nginx:alpine

COPY --from=builder /app/dist /usr/share/nginx/html

# Конфиг nginx для SPA (всё на index.html)
RUN printf 'server {\n  listen 80;\n  root /usr/share/nginx/html;\n  index index.html;\n  location / {\n    try_files $uri $uri/ /index.html;\n  }\n}\n' > /etc/nginx/conf.d/default.conf

EXPOSE 80
