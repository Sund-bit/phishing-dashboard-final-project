<?php
declare(strict_types=1);

/**
 * PhishGuard REST API (PHP).
 * Model work is done by the Flask ML service (container "ml"), see src/Inference.php.
 *
 *   GET  /                      welcome message
 *   GET  /api/health            service status
 *   GET  /api/model             proposed model and its test metrics
 *   GET  /api/results/{name}    research tables: baseline | robustness
 *   POST /api/predict           {"url": "..."} -> phishing / legitimate + reasons
 */
require_once __DIR__ . '/../src/Http.php';
require_once __DIR__ . '/../src/Validator.php';
require_once __DIR__ . '/../src/Inference.php';
require_once __DIR__ . '/../src/Results.php';

Http::sendCors($_SERVER['HTTP_ORIGIN'] ?? null);

$method = $_SERVER['REQUEST_METHOD'] ?? 'GET';
$path = rtrim(parse_url($_SERVER['REQUEST_URI'] ?? '/', PHP_URL_PATH) ?: '/', '/') ?: '/';

if ($method === 'OPTIONS') {           // CORS preflight
    http_response_code(204);
    exit;
}

if ($method === 'GET' && $path === '/') {
    Http::json(['message' => 'Welcome to the PhishGuard PHP backend!',
                'endpoints' => ['/api/health', '/api/model', '/api/results/baseline',
                                '/api/results/robustness', '/api/predict']]);
    exit;
}

if ($method === 'GET' && $path === '/api/health') {
    // PHP itself is healthy; ml_service shows whether the Flask model service answers.
    Http::json(['status' => 'ok', 'backend' => 'php', 'php_version' => PHP_VERSION,
                'ml_service' => Inference::serviceUp() ? 'up' : 'down']);
    exit;
}

if ($method === 'GET' && $path === '/api/model') {
    $info = Inference::modelInfo();
    $info ? Http::json($info + ['served_by' => 'php', 'model_service' => 'flask'])
          : Http::json(['error' => 'ML service (Flask) is not reachable'], 502);
    exit;
}

if ($method === 'GET' && preg_match('#^/api/results/([a-z]+)$#', $path, $m)) {
    $rows = Results::table($m[1]);
    $rows === null
        ? Http::json(['error' => 'Unknown table', 'tables' => array_keys(Results::TABLES)], 404)
        : Http::json(['table' => $m[1], 'rows' => $rows]);
    exit;
}

if ($method === 'POST' && $path === '/api/predict') {
    $body = json_decode((string) file_get_contents('php://input'), true);
    $error = Validator::predictRequest($body);
    if ($error !== null) {
        Http::json(['error' => $error], 400);
        exit;
    }
    [$code, $result] = Inference::predict($body['url']);
    Http::json($code === 200 ? $result + ['served_by' => 'php'] : $result, $code);
    exit;
}

Http::json(['error' => 'Not found', 'path' => $path], 404);
