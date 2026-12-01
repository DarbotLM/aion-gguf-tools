Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$script:RepositoryRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..'))

function Invoke-NativeCommand {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)]
        [string] $FilePath,
        [Parameter()]
        [string[]] $Arguments = @()
    )

    & $FilePath @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code ${LASTEXITCODE}: $FilePath $($Arguments -join ' ')"
    }
}

function Get-DotNetProjectPath {
    Join-Path $script:RepositoryRoot 'dotnet\Aion.Gguf.Tools\Aion.Gguf.Tools.fsproj'
}

function Get-DotNetDllPath {
    Join-Path $script:RepositoryRoot 'dotnet\Aion.Gguf.Tools\bin\Release\net11.0\aion-gguf.dll'
}

function Get-TypeScriptCliPath {
    Join-Path $script:RepositoryRoot 'typescript\dist\cli.js'
}

function Build-AionGgufTools {
    [CmdletBinding()]
    param(
        [Parameter()]
        [ValidateSet('All', 'DotNet', 'TypeScript')]
        [string] $Engine = 'All'
    )

    if ($Engine -in @('All', 'DotNet')) {
        if (-not (Get-Command dotnet -ErrorAction SilentlyContinue)) {
            throw 'The .NET 11 SDK is required to build the native F# engine.'
        }
        Invoke-NativeCommand dotnet @(
            'build', (Get-DotNetProjectPath),
            '--configuration', 'Release',
            '--nologo'
        )
    }

    if ($Engine -in @('All', 'TypeScript')) {
        if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
            throw 'Node.js 22.12+ and npm are required to build the TypeScript 7 engine.'
        }
        Push-Location (Join-Path $script:RepositoryRoot 'typescript')
        try {
            Invoke-NativeCommand npm @('ci', '--no-audit', '--no-fund')
            Invoke-NativeCommand npm @('run', 'build')
        }
        finally {
            Pop-Location
        }
    }
}

function Get-AionGgufEngine {
    [CmdletBinding()]
    param(
        [Parameter()]
        [ValidateSet('Auto', 'DotNet', 'TypeScript', 'Python')]
        [string] $Engine = 'Auto'
    )

    $available = [ordered]@{}
    $dotnet = Get-Command dotnet -ErrorAction SilentlyContinue
    $node = Get-Command node -ErrorAction SilentlyContinue
    $python = Get-Command python -ErrorAction SilentlyContinue

    $available.DotNet = [bool]($dotnet -and (Test-Path -LiteralPath (Get-DotNetDllPath)))
    $available.TypeScript = [bool]($node -and (Test-Path -LiteralPath (Get-TypeScriptCliPath)))
    $available.Python = [bool]$python

    $selected = if ($Engine -eq 'Auto') {
        if ($available.DotNet) {
            'DotNet'
        }
        elseif ($available.TypeScript) {
            'TypeScript'
        }
        elseif ($available.Python) {
            'Python'
        }
        else {
            $null
        }
    }
    else {
        $Engine
    }

    [pscustomobject]@{
        Selected  = $selected
        Available = [pscustomobject]$available
        DotNetCli = (Get-DotNetDllPath)
        TypeScriptCli = (Get-TypeScriptCliPath)
    }
}

function ConvertTo-AionGguf {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory, Position = 0)]
        [ValidateNotNullOrEmpty()]
        [string] $ModelDirectory,

        [Parameter()]
        [string] $OutFile = 'aion-q40.gguf',

        [Parameter()]
        [ValidateRange(0, [int]::MaxValue)]
        [int] $MaxLayers,

        [Parameter()]
        [ValidateSet('Auto', 'DotNet', 'TypeScript', 'Python')]
        [string] $Engine = 'Auto',

        [Parameter()]
        [switch] $DryRun,

        [Parameter()]
        [switch] $LogTensors
    )

    $resolvedModelDirectory = (Resolve-Path -LiteralPath $ModelDirectory).ProviderPath
    $engineInfo = Get-AionGgufEngine -Engine $Engine
    if (-not $engineInfo.Selected) {
        throw 'No Aion GGUF converter engine is available. Run Build-AionGgufTools -Engine All.'
    }
    if ($Engine -ne 'Auto' -and -not $engineInfo.Available.($engineInfo.Selected)) {
        throw "$($engineInfo.Selected) engine is not built. Run Build-AionGgufTools -Engine $($engineInfo.Selected)."
    }

    $arguments = @($resolvedModelDirectory, '--outfile', $OutFile)
    if ($PSBoundParameters.ContainsKey('MaxLayers')) {
        $arguments += @('--max-layers', $MaxLayers.ToString([System.Globalization.CultureInfo]::InvariantCulture))
    }
    if ($DryRun) {
        $arguments += '--dry-run'
    }
    if ($LogTensors) {
        $arguments += '--verbose'
    }

    switch ($engineInfo.Selected) {
        'DotNet' {
            $nativeArguments = @($engineInfo.DotNetCli) + $arguments
            Invoke-NativeCommand dotnet $nativeArguments
        }
        'TypeScript' {
            $nativeArguments = @($engineInfo.TypeScriptCli) + $arguments
            Invoke-NativeCommand node $nativeArguments
        }
        'Python' {
            $script = Join-Path $script:RepositoryRoot 'scripts\convert_aion_onnx_to_gguf.py'
            $nativeArguments = @($script) + $arguments
            Invoke-NativeCommand python $nativeArguments
        }
    }
}

Export-ModuleMember -Function @(
    'Build-AionGgufTools',
    'Get-AionGgufEngine',
    'ConvertTo-AionGguf'
)
