# Stage 1: Build React SPA
FROM node:20-alpine AS build

WORKDIR /app

COPY frontend/package.json frontend/package-lock.json* ./
RUN npm install

COPY frontend/ ./
RUN npm run build

# Stage 2: Serve with Nginx
FROM nginx:alpine

COPY --from=build /app/dist /usr/share/nginx/html
COPY frontend/nginx.conf /etc/nginx/conf.d/default.conf

# Nginx Alpine master drops worker process privileges to the 'nginx' system user (UID 101) upon binding port 80
EXPOSE 80

CMD ["nginx", "-g", "daemon off;"]
