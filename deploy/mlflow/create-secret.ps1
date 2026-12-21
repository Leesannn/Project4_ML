#Requires -Version 5.1
$ErrorActionPreference = 'Stop'
$namespace = 'mlops'
$secretName = 'mlflow-db-secret'

$existing = kubectl -n $namespace get secret $secretName --ignore-not-found -o 'go-template={{if and .data.password .data.uri}}ready{{else}}incomplete{{end}}'
if ($LASTEXITCODE -ne 0) { throw 'Could not check the database Secret.' }
if ($existing -eq 'ready') {
    Write-Output "Reusing Secret $namespace/$secretName."
    return
}
if ($existing -eq 'incomplete') {
    throw 'Existing Secret is missing password or uri. Check its configuration before continuing.'
}

$existingData = kubectl -n $namespace get pvc data-mlflow-postgres-0 --ignore-not-found -o name
if ($LASTEXITCODE -ne 0) { throw 'Could not check the PostgreSQL data PVC.' }
if ($existingData) {
    throw 'The PostgreSQL PVC already exists. Restore the matching Secret before continuing.'
}

$rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
try {
    $bytes = New-Object byte[] 32
    $rng.GetBytes($bytes)
    $password = [BitConverter]::ToString($bytes).Replace('-', '').ToLowerInvariant()
    $manifest = @{
        apiVersion = 'v1'
        kind = 'Secret'
        metadata = @{ name = $secretName; namespace = $namespace }
        type = 'Opaque'
        stringData = @{
            password = $password
            uri = "postgresql+psycopg2://mlflow:${password}@mlflow-postgres:5432/mlflow"
        }
    }
    $manifest | ConvertTo-Json -Depth 5 -Compress | kubectl create -f -
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the database Secret.' }
}
finally {
    $rng.Dispose()
    Remove-Variable -Name bytes,password,manifest -ErrorAction SilentlyContinue
}
