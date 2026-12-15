<?php
declare(strict_types=1);

/** Small HTTP helpers: JSON responses and CORS. */
final class Http
{
    /** Origins allowed to call the API from another port (local development). */
    public static function allowedOrigins(): array
    {
        $env = getenv('CORS_ORIGINS') ?: 'http://localhost:4200,http://127.0.0.1:4200';
        return array_values(array_filter(array_map('trim', explode(',', $env))));
    }

    public static function sendCors(?string $origin): void
    {
        if ($origin !== null && in_array($origin, self::allowedOrigins(), true)) {
            header('Access-Control-Allow-Origin: ' . $origin);
            header('Vary: Origin');
            header('Access-Control-Allow-Methods: GET, POST, OPTIONS');
            header('Access-Control-Allow-Headers: Content-Type');
        }
    }

    public static function json(array $body, int $status = 200): void
    {
        http_response_code($status);
        header('Content-Type: application/json');
        echo json_encode($body, JSON_UNESCAPED_SLASHES);
    }
}
