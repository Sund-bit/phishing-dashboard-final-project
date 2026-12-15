<?php
declare(strict_types=1);

/**
 * Unit tests for the PHP API (no framework needed).
 *   php backend/tests/php/run_tests.php            -> exit code 0 when all pass
 * Tests that need Python (real predictions) run only when RUN_MODEL_TESTS=1.
 */
require_once __DIR__ . '/../../src/Validator.php';
require_once __DIR__ . '/../../src/Inference.php';
require_once __DIR__ . '/../../src/Results.php';
require_once __DIR__ . '/../../src/Http.php';

$failed = 0;
$passed = 0;
function check(string $name, bool $ok): void
{
    global $failed, $passed;
    $ok ? $passed++ : $failed++;
    echo ($ok ? "  PASS  " : "  FAIL  ") . $name . PHP_EOL;
}

echo "Validator" . PHP_EOL;
check('valid url accepted', Validator::predictRequest(['url' => 'https://example.com']) === null);
check('missing body rejected', Validator::predictRequest(null) !== null);
check('missing url rejected', Validator::predictRequest([]) !== null);
check('empty url rejected', Validator::predictRequest(['url' => '   ']) !== null);
check('number rejected', Validator::predictRequest(['url' => 5]) !== null);
check('too long rejected', Validator::predictRequest(['url' => str_repeat('a', 3000)]) !== null);

echo "Model metadata" . PHP_EOL;
$info = Inference::modelInfo();
check('meta.json readable', $info !== []);
check('45 features', ($info['n_features'] ?? 0) === 45);
check('threshold between 0 and 1', ($info['threshold'] ?? 0) > 0 && ($info['threshold'] ?? 1) < 1);
check('model file present', is_file(Inference::mlDir() . '/model/model.json'));

echo "Results tables" . PHP_EOL;
$base = Results::table('baseline');
check('baseline table has 4 models', is_array($base) && count($base) === 4);
$rob = Results::table('robustness');
check('robustness table has rows', is_array($rob) && count($rob) >= 12);
check('unknown table returns null', Results::table('nope') === null);

echo "CORS" . PHP_EOL;
check('dashboard origin allowed', in_array('http://localhost:4200', Http::allowedOrigins(), true));
check('other origin not allowed', !in_array('http://evil.example', Http::allowedOrigins(), true));

if (getenv('RUN_MODEL_TESTS') === '1') {
    echo "Model (Python)" . PHP_EOL;
    [$c1, $r1] = Inference::predict('http://192.168.4.2:8080/paypal/login.php');
    check('IP + login URL is phishing', $c1 === 0 && ($r1['prediction'] ?? '') === 'phishing');
    [$c2, $r2] = Inference::predict('https://www.wikipedia.org');
    check('wikipedia is legitimate', $c2 === 0 && ($r2['prediction'] ?? '') === 'legitimate');
    check('five reasons returned', count($r1['top_reasons'] ?? []) === 5);
}

echo PHP_EOL . "$passed passed, $failed failed" . PHP_EOL;
exit($failed === 0 ? 0 : 1);
