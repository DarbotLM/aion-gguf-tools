# Native Runtime Support

## Supported engines

| Engine | Runtime | Entry point |
|---|---|---|
| F# | .NET 11.0 | `dotnet run --project .\dotnet\Aion.Gguf.Tools --` |
| TypeScript | Node.js 22.12+ / TypeScript 7 | `node .\typescript\dist\cli.js` |
| PowerShell | PowerShell 7.4+ | `.\scripts\convert_aion_onnx_to_gguf.ps1` |
| Python | Python 3.15+ | `python .\scripts\convert_aion_onnx_to_gguf.py` |

The F# and TypeScript implementations are independent converters. They parse the ONNX protobuf graph, load embedded or external tensor payloads, repack MatMulNBits Q4/Q8 weights, write GGUF metadata/tokenizer data, and stream tensor data to the output.

## Build

```powershell
Import-Module .\powershell\AionGgufTools\AionGgufTools.psd1
Build-AionGgufTools -Engine All
```

The .NET build uses `global.json` and the `net11.0` F# project. The TypeScript build uses strict TypeScript 7 with NodeNext modules.

## Convert

```powershell
ConvertTo-AionGguf `
  -ModelDirectory C:\path\to\aion-bundle `
  -OutFile C:\path\to\aion-q40.gguf `
  -Engine Auto
```

Auto-selection order is F#/.NET, TypeScript/Node.js, then Python. `Get-AionGgufEngine` reports the selected and available engines.

## Compatibility contract

All converters accept:

- model directory
- `--outfile`
- `--max-layers`
- `--dry-run`
- `--verbose`

The PowerShell command uses `-LogTensors` instead of the reserved `-Verbose` common parameter.

The native implementations keep the Python CLI as a behavior reference and use the same tensor names, GGUF metadata keys, chat template, Q4_0 nibble layout, and Q8_0 signed-code conversion.
