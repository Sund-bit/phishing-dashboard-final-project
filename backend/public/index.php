<?php
declare(strict_types=1);

/**
 * PhishGuard REST API (PHP).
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
    $model = is_file(Inference::mlDir() . '/model/model.json');
    Http::json(['status' => $model ? 'ok' : 'degraded', 'backend' => 'php',
                'php_version' => PHP_VERSION, 'model_loaded' => $model], $model ? 200 : 503);
    exit;
}

if ($method === 'GET' && $path === '/api/model') {
    $info = Inference::modelInfo();
    $info ? Http::json($info) : Http::json(['error' => 'Model metadata not found'], 500);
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
    if ($code !== 0) {
        Http::json($result + ['error' => 'Prediction failed'], $code === 2 ? 400 : 500);
        exit;
    }
    Http::json($result + ['served_by' => 'php']);
    exit;
}

Http::json(['error' => 'Not found', 'path' => $path], 404);
