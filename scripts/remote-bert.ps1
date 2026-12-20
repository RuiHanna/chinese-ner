param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('Setup', 'Check', 'Train')]
    [string] $Action,
    [ValidateSet('cu118', 'cu126', 'cu128')]
    [string] $CudaWheel = 'cu126',
    [string] $CondaEnv = 'chinese-ner-gpu',
    [string] $Config = 'config.toml',
    [switch] $PrepareData
)

$ErrorActionPreference = 'Stop'
if ($PrepareData -and $Action -ne 'Train') { throw '-PrepareData is available with Train.' }

function Invoke-NerPython {
    & conda run --no-capture-output -n $CondaEnv python -s @args
    if ($LASTEXITCODE -ne 0) { throw "Python in '$CondaEnv' exited with code $LASTEXITCODE." }
}

Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    Get-Command conda -ErrorAction Stop | Out-Null
    if ($Action -eq 'Setup') {
        $environments = & conda env list --json
        if ($LASTEXITCODE -ne 0) { throw 'Could not list Conda environments.' }
        $existing = ($environments | Out-String | ConvertFrom-Json).envs |
            Where-Object { (Split-Path $_ -Leaf) -eq $CondaEnv }
        if (-not $existing) {
            & conda env create --name $CondaEnv --file environment.yml
            if ($LASTEXITCODE -ne 0) { throw "Could not create Conda environment '$CondaEnv'." }
        }
        $torchVersion = Get-Content -LiteralPath 'requirements.txt' | Where-Object { $_ -match '^torch==[^+ ]+$' }
        if (-not $torchVersion) { throw 'Could not find the PyTorch version in requirements.txt.' }
        Invoke-NerPython -m pip install "$torchVersion+$CudaWheel" --index-url "https://download.pytorch.org/whl/$CudaWheel"
        Invoke-NerPython -m pip install -r requirements.txt
        Invoke-NerPython -m pip check
    }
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
