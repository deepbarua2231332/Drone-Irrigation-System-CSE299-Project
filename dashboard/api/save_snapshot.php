<?php
header('Content-Type: application/json');

// 1. Configuration
const ESPServer = 'http://10.159.211.148/read';
$jsonFilePath = $_SERVER['DOCUMENT_ROOT'] . '/json/snapshots-1.json';

// 2. Fetch data from the ESP server (with a 5-second timeout)
$context = stream_context_create(['http' => ['timeout' => 5]]);
$espData = @file_get_contents(ESPServer, false, $context);

if ($espData === false) {
    http_response_code(502);
    echo json_encode(['status' => 'error', 'message' => 'Failed to reach ESPServer']);
    exit;
}

// Clean up any trailing newlines or whitespace from the ESP CSV response
$csvData = trim($espData);

// 3. Get current date and time (adjust timezone if needed)
date_default_timezone_set('Asia/Dhaka'); 
$currentDate = date('d-m-Y'); // e.g., "07-12-2026"
$currentTime = date('H:i');   // e.g., "02:06"

// 4. Load existing JSON structure or initialize a new one
if (file_exists($jsonFilePath)) {
    $jsonContent = json_decode(file_get_contents($jsonFilePath), true);
    if (!isset($jsonContent['content']) || !is_array($jsonContent['content'])) {
        $jsonContent = ['content' => []];
    }
} else {
    // Ensure the /json directory exists
    if (!is_dir(dirname($jsonFilePath))) {
        mkdir(dirname($jsonFilePath), 0755, true);
    }
    $jsonContent = ['content' => []];
}

// 5. Create the new snapshot entry
$newEntry = [
    'time' => $currentTime,
    'data' => $csvData
];

// 6. Find today's date key inside "content" and append, or create a new date block
$dateFound = false;
foreach ($jsonContent['content'] as &$dateGroup) {
    if (isset($dateGroup[$currentDate])) {
        $dateGroup[$currentDate][] = $newEntry;
        $dateFound = true;
        break;
    }
}
unset($dateGroup); // break reference

if (!$dateFound) {
    $jsonContent['content'][] = [
        $currentDate => [$newEntry]
    ];
}

// 7. Save back to /json/snapshots-1.json with file locking
$saved = file_put_contents(
    $jsonFilePath,
    json_encode($jsonContent, JSON_PRETTY_PRINT | JSON_UNESCAPED_SLASHES),
    LOCK_EX
);

if ($saved === false) {
    http_response_code(500);
    echo json_encode(['status' => 'error', 'message' => 'Failed to write to snapshots-1.json']);
    exit;
}

echo json_encode([
    'status' => 'success',
    'date' => $currentDate,
    'entry' => $newEntry
]);