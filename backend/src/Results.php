<?php
declare(strict_types=1);

/** Serves the research result tables (CSV) as JSON. */
final class Results
{
    public const TABLES = [
        'baseline' => 'main_four_models.csv',      // 4 models, standard 80/20 benchmark
        'robustness' => 'x5_seed_summary.csv',     // D0-D6, mean of 3 seeds
    ];

    public static function dataDir(): string
    {
        return getenv('DATA_DIR') ?: dirname(__DIR__) . '/data';
    }

    /** @return array<int, array<string, string>>|null */
    public static function table(string $name): ?array
    {
        if (!isset(self::TABLES[$name])) {
            return null;
        }
        $fh = @fopen(self::dataDir() . '/' . self::TABLES[$name], 'r');
        if ($fh === false) {
            return null;
        }
        $header = fgetcsv($fh, null, ',', '"', '\\');
        $rows = [];
        while (($r = fgetcsv($fh, null, ',', '"', '\\')) !== false) {
            if ($header !== false && count($r) === count($header)) {
                $rows[] = array_combine($header, $r);
            }
        }
        fclose($fh);
        return $rows;
    }
}
