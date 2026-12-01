@{
    RootModule        = 'AionGgufTools.psm1'
    ModuleVersion     = '0.1.0'
    GUID              = 'ad48c6b2-622d-4c3f-9bcf-cd1e4c06b5f3'
    Author            = 'DarbotLabs'
    CompanyName       = 'DarbotLabs'
    Copyright         = '(c) DarbotLabs'
    Description       = 'PowerShell launcher and build surface for Aion GGUF converters.'
    PowerShellVersion = '7.4'
    FunctionsToExport = @(
        'Build-AionGgufTools',
        'Get-AionGgufEngine',
        'ConvertTo-AionGguf'
    )
    CmdletsToExport   = @()
    VariablesToExport = @()
    AliasesToExport   = @()
}
