param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('Setup', 'Check', 'Train')]
    [string] $Action,
    [ValidateSet('cu118', 'cu126', 'cu128')]
    [string] $CudaWheel = 'cu118',
    [string] $CondaEnv = 'chinese-ner-gpu',
    [string] $CondaPrefix,
    [string] $Config = 'config.toml',
    [switch] $PrepareData
)

$ErrorActionPreference = 'Stop'
if ($PrepareData -and $Action -ne 'Train') { throw '-PrepareData is available with Train.' }
if ($CondaPrefix -and $PSBoundParameters.ContainsKey('CondaEnv')) {
    throw 'Specify either -CondaPrefix or -CondaEnv.'
}
$condaTarget = @('--name', $CondaEnv)
if ($CondaPrefix) {
    $CondaPrefix = (Resolve-Path -LiteralPath $CondaPrefix).Path
    if (-not (Test-Path -LiteralPath (Join-Path $CondaPrefix 'conda-meta') -PathType Container)) {
        throw "This directory is not a Conda environment: $CondaPrefix"
    }
    $condaTarget = @('--prefix', $CondaPrefix)
}

function Invoke-NerPython {
    & conda run --no-capture-output @condaTarget python -s @args
    if ($LASTEXITCODE -ne 0) { throw "Conda Python exited with code $LASTEXITCODE." }
}

Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    Get-Command conda -ErrorAction Stop | Out-Null
    if ($Action -eq 'Setup') {
        if (-not $CondaPrefix) {
            $environments = & conda env list --json
            if ($LASTEXITCODE -ne 0) { throw 'Could not list Conda environments.' }
            $existing = ($environments | Out-String | ConvertFrom-Json).envs |
                Where-Object { (Split-Path $_ -Leaf) -eq $CondaEnv }
            if (-not $existing) {
                & conda env create --name $CondaEnv --file environment.yml
                if ($LASTEXITCODE -ne 0) { throw "Could not create Conda environment '$CondaEnv'." }
            }
        }
        Invoke-NerPython -c "import sys; sys.exit(0 if sys.version_info[:2] == (3,12) else 'Use a Python 3.12 Conda environment.')"
        $torchVersion = Get-Content -LiteralPath 'requirements.txt' | Where-Object { $_ -match '^torch==[^+ ]+$' }
        if (-not $torchVersion) { throw 'Could not find the PyTorch version in requirements.txt.' }
        Invoke-NerPython -m pip install "$torchVersion+$CudaWheel" --index-url "https://download.pytorch.org/whl/$CudaWheel"
        Invoke-NerPython -m pip install -r requirements.txt
    }
    Invoke-NerPython -m pip check
    Invoke-NerPython -c "import torch; from transformers import BertForTokenClassification; from matplotlib.figure import Figure; assert torch.cuda.is_available(), 'CUDA unavailable. Check the NVIDIA driver and the PyTorch CUDA wheel.'; x=torch.ones((8,8), device='cuda', requires_grad=True); (x @ x).sum().backward(); torch.cuda.synchronize(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())"
    if ($Action -eq 'Train') {
        if ($PrepareData) {
            Invoke-NerPython -m ner --config $Config download
            Invoke-NerPython -m ner --config $Config prepare
        }
        Invoke-NerPython -m ner --config $Config train-bert --device cuda
    }
}
finally {
    Pop-Location
}
