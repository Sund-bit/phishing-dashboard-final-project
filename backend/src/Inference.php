<?php
declare(strict_types=1);

/**
 * Runs the Python model (backend/ml/predict.py) inside the same container.
 * JSON goes in on stdin and comes back on stdout, so PHP never parses model files itself.
 */
final class Inference
{
    public static function mlDir(): string
    {
        return getenv('ML_DIR') ?: dirname(__DIR__) . '/ml';
    }

    public static function pythonBin(): string
    {
        $env = getenv('PYTHON_BIN');
        if ($env) {
            return $env;
        }
        // Docker image: the Python environment lives in /opt/venv
        return is_executable('/opt/venv/bin/python') ? '/opt/venv/bin/python' : 'python3';
    }

    /** @return array{0:int,1:array} [exit code, decoded JSON] */
    public static function predict(string $url): array
    {
        $cmd = [self::pythonBin(), self::mlDir() . '/predict.py'];
        $spec = [0 => ['pipe', 'r'], 1 => ['pipe', 'w'], 2 => ['pipe', 'w']];
        $proc = proc_open($cmd, $spec, $pipes, self::mlDir());
        if (!is_resource($proc)) {
            return [1, ['error' => 'Could not start the Python model']];
        }
        fwrite($pipes[0], json_encode(['url' => $url]));
        fclose($pipes[0]);
        $out = stream_get_contents($pipes[1]);
        $err = stream_get_contents($pipes[2]);
        fclose($pipes[1]);
        fclose($pipes[2]);
        $code = proc_close($proc);

        $data = json_decode((string) $out, true);
        if (!is_array($data)) {
            error_log('predict.py failed: ' . $err);
            return [1, ['error' => 'Model returned no valid JSON']];
        }
        return [$code, $data];
    }

    /** Model description, read straight from meta.json (no Python needed). */
    public static function modelInfo(): array
    {
        $file = self::mlDir() . '/model/meta.json';
        $meta = json_decode((string) @file_get_contents($file), true);
        if (!is_array($meta)) {
            return [];
        }
        return [
            'defence' => $meta['defence'] ?? null,
            'model' => $meta['model'] ?? null,
            'seed' => $meta['seed'] ?? null,
            'threshold' => $meta['threshold'] ?? null,
            'false_alarm_budget' => $meta['false_alarm_budget'] ?? null,
            'test_metrics' => $meta['test_metrics'] ?? null,
            'n_features' => count($meta['feature_columns'] ?? []),
        ];
    }
}
