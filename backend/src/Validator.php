<?php
declare(strict_types=1);

/** Input validation for the REST API. */
final class Validator
{
    public const MAX_URL_LENGTH = 2048;

    /**
     * Returns an error message, or null when the request body is valid.
     * @param mixed $body decoded JSON body
     */
    public static function predictRequest($body): ?string
    {
        if (!is_array($body)) {
            return 'Send JSON like {"url": "https://example.com"}';
        }
        $url = $body['url'] ?? null;
        if (!is_string($url) || trim($url) === '') {
            return "Field 'url' must be a non-empty string";
        }
        if (strlen($url) > self::MAX_URL_LENGTH) {
            return 'URL longer than ' . self::MAX_URL_LENGTH . ' characters';
        }
        return null;
    }
}
