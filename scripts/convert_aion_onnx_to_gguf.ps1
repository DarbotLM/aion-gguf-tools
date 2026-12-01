#!/usr/bin/env pwsh
[CmdletBinding()]
param(
    [Parameter(Mandatory, Position = 0)]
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
    [switch] $Build,
    [Parameter()]
    [switch] $DryRun,
    [Parameter()]
    [switch] $LogTensors
)

$modulePath = Join-Path $PSScriptRoot '..\powershell\AionGgufTools\AionGgufTools.psd1'
Import-Module (Resolve-Path -LiteralPath $modulePath).ProviderPath -Force

if ($Build) {
    Build-AionGgufTools -Engine ($Engine -eq 'Auto' -or $Engine -eq 'Python' ? 'All' : $Engine)
}

$convertArguments = @{
    ModelDirectory = $ModelDirectory
    OutFile = $OutFile
    Engine = $Engine
}
if ($PSBoundParameters.ContainsKey('MaxLayers')) {
    $convertArguments.MaxLayers = $MaxLayers
}
if ($DryRun) {
    $convertArguments.DryRun = $true
}
if ($LogTensors) {
    $convertArguments.LogTensors = $true
}

ConvertTo-AionGguf @convertArguments
