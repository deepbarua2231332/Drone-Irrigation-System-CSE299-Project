<?php
// /api/export_json.php
header('Content-Type: application/json');

if ($_SERVER['REQUEST_METHOD'] !== 'POST') {
    http_response_code(405);
    echo json_encode(['status' => 'error', 'message' => 'Method not allowed']);
    exit;
}

$jsonDir = $_SERVER['DOCUMENT_ROOT'] . '/json';
if (!is_dir($jsonDir)) {
    mkdir($jsonDir, 0755, true);
}

$filesMap = [
    'sensorreading.json' => 'sensorreading',
    'boundary.json'      => 'boundary',
    'height.json'        => 'height',
    'floor.json'         => 'floor',
    'watering.json'      => 'watering',
    'locations.json'     => 'locations'
];

$rawInput = file_get_contents('php://input');
$payload = json_decode($rawInput, true);

if (!is_array($payload)) {
    http_response_code(400);
    echo json_encode(['status' => 'error', 'message' => 'Invalid JSON payload']);
    exit;
}

foreach ($filesMap as $filename => $key) {
    if (array_key_exists($key, $payload)) {
        $targetPath = $jsonDir . '/' . $filename;
        $written = file_put_contents(
            $targetPath,
            json_encode($payload[$key], JSON_PRETTY_PRINT | JSON_UNESCAPED_SLASHES),
            LOCK_EX
        );
        if ($written === false) {
            http_response_code(500);
            echo json_encode(['status' => 'error', 'message' => "Failed writing $filename"]);
            exit;
        }
    }
}

echo json_encode(['status' => 'success', 'message' => 'JSON files saved']);