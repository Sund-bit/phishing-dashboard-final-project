# syntax=docker/dockerfile:1
# Backend image: PHP REST API on Apache. The model runs in the Flask ML service.
# Multi-stage: stage 1 checks the code (syntax + unit tests), stage 2 is the runtime.

############################ Stage 1: check
FROM php:8.3-cli AS check
WORKDIR /app
COPY public ./public
COPY src ./src
COPY tests ./tests
COPY data ./data
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
RUN find public src -name "*.php" -print0 | xargs -0 -n1 php -l \
 && php tests/php/run_tests.php

############################ Stage 2: runtime
FROM php:8.3-apache AS runtime
ENV ML_SERVICE_URL=http://ml:8000 \
    DATA_DIR=/var/www/html/data
COPY apache/api.conf /etc/apache2/sites-available/000-default.conf
WORKDIR /var/www/html
COPY --from=check /app/public ./public
COPY --from=check /app/src ./src
COPY --from=check /app/data ./data
RUN chown -R www-data:www-data /var/www/html

EXPOSE 80
HEALTHCHECK --interval=10s --timeout=5s --start-period=10s --retries=6 \
  CMD php -r "exit(@file_get_contents('http://localhost/api/health') === false ? 1 : 0);"
