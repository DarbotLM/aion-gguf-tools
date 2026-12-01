# Aion GGUF Tools

Tools for converting a local Aion-1.0-Instruct Edge ONNX bundle into GGUF and running it with llama.cpp. Conversion is available as native F# on .NET 11, TypeScript 7 on Node.js, PowerShell 7 orchestration, or the original Python implementation.

![Aion Q4_K_M GGUF running in llama.cpp at over 200 tokens per second](media/aion-q4-200tps.gif)

Real Aion Q4_K_M GGUF generation through llama.cpp/Metal on an M4 Max, with decode throughput above 200 tokens/s.

This repo contains only converter, validation, and runner scripts. It does not include model weights, tokenizer files, generated GGUF files, ONNX files, safetensors, or any Aion model data.

## Get The Aion Bundle

Microsoft announced the Aion-1.0-Instruct developer preview for Edge Canary and Dev here:

https://blogs.windows.com/msedgedev/2026/06/02/expanding-on-device-ai-in-microsoft-edge-new-models-and-apis-for-the-web/

To get access to the model today, install Microsoft Edge Canary or Dev and use the Aion Prompt API docs/playground path from the announcement so Edge downloads the local ONNX/external-data bundle. The bundle directory should contain files such as:

```text
model.onnx
model.onnx.data
genai_config.json
tokenizer.json
tokenizer_config.json
```

## Requirements

- One conversion runtime:
  - .NET SDK 11.0 for the native F# converter
  - Node.js 22.12+ and TypeScript 7 for the Node.js converter
  - Python 3.15+ for the compatibility converter
- PowerShell 7.4+ for the unified module/launcher
- A local llama.cpp checkout for running and validating GGUF
- The local Aion Edge ONNX bundle

ONNX-vs-llama.cpp logit validation currently requires Python 3.14 or earlier because ONNX Runtime does not yet publish a Python 3.15 Windows build. On Python 3.15, pass `--skip-onnx-logits` to run the remaining metadata, tokenizer, template, generation, and speed checks.

Example setup:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade -r requirements.txt

# sibling checkout is used by default; override with LLAMA_CPP_DIR if needed
git clone https://github.com/ggml-org/llama.cpp ../llama.cpp
cmake -S ../llama.cpp -B ../llama.cpp/build -DGGML_METAL=ON
cmake --build ../llama.cpp/build --config Release -j
```

Build the native engines from the repository root:

```powershell
pwsh -File .\scripts\convert_aion_onnx_to_gguf.ps1 -ModelDirectory C:\path\to\aion-bundle -Build -DryRun
```

Or build both native implementations explicitly through the PowerShell module:

```powershell
Import-Module .\powershell\AionGgufTools\AionGgufTools.psd1
Build-AionGgufTools -Engine All
```

## Convert To GGUF

```sh
python scripts/convert_aion_onnx_to_gguf.py /path/to/aion-onnx-bundle --outfile /tmp/aion-q40.gguf
```

Native F#/.NET 11:

```powershell
dotnet run --project .\dotnet\Aion.Gguf.Tools -- C:\path\to\aion-bundle --outfile aion-q40.gguf
```

Native TypeScript 7:

```powershell
npm --prefix .\typescript ci
npm --prefix .\typescript run build
node .\typescript\dist\cli.js C:\path\to\aion-bundle --outfile aion-q40.gguf
```

Unified PowerShell selection:

```powershell
.\scripts\convert_aion_onnx_to_gguf.ps1 C:\path\to\aion-bundle -Engine DotNet -OutFile aion-q40.gguf
.\scripts\convert_aion_onnx_to_gguf.ps1 C:\path\to\aion-bundle -Engine TypeScript -OutFile aion-q40.gguf
.\scripts\convert_aion_onnx_to_gguf.ps1 C:\path\to\aion-bundle -Engine Auto -OutFile aion-q40.gguf
```

`Auto` prefers the Release .NET 11/F# engine, falls back to the built TypeScript engine, and finally uses Python for compatibility. Run `Build-AionGgufTools -Engine All` first when switching to a fresh checkout.

This directly repacks the ONNX 4-bit quantized weights into GGUF Q4_0 block format — no dequantization, no precision loss. The output is comparable in size to the original ONNX bundle (~1.3 GB).

Options:

```sh
# Smoke test with only the first 2 layers
python scripts/convert_aion_onnx_to_gguf.py /path/to/aion-onnx-bundle --outfile /tmp/aion-q40.gguf --max-layers 2 --verbose
```

Each native engine supports the same `--outfile`, `--max-layers`, `--dry-run`, and `--verbose` converter contract. The PowerShell wrapper exposes `-LogTensors` for the same logging behavior because `-Verbose` is a reserved PowerShell common parameter.

## Native Runtime Notes

- F#/.NET 11 performs protobuf decoding, external tensor loading, Q4_0/Q8_0 direct repacking, fallback requantization, tokenizer metadata generation, and GGUF writing without Python.
- TypeScript 7 implements the same conversion contract using Node.js and the native Node streams/filesystem APIs.
- PowerShell owns build orchestration, engine detection, argument forwarding, and parity-friendly invocation; conversion remains in the selected native engine.
- `global.json` pins SDK 11.0.100 with forward roll to newer installed 11.x feature SDKs.

## Validate

```sh
python scripts/aion_validate_gguf.py \
  --model-dir /path/to/aion-onnx-bundle \
  --gguf /tmp/aion-q40.gguf \
  --allow-quantized
```

The validation harness checks GGUF metadata, tokenizer/template equivalence, llama.cpp Jinja rendering, ONNX-vs-llama.cpp top logits, deterministic generation, and benchmark speed.

## Run A Demo

```sh
scripts/aion_demo.sh "Write one sentence about Apple Silicon."
```

Defaults:

- `AION_GGUF=/tmp/aion-q40.gguf`
- `LLAMA_CPP_DIR=../llama.cpp`
- `AION_CTX=2048`
- `AION_THREADS=8`
- `AION_MAX_TOKENS=128`
- `AION_TEMP=0.2`
- `AION_TOP_P=0.95`

Use a different model or full context:

```sh
AION_GGUF=/tmp/aion-q40.gguf scripts/aion_demo.sh "Hello"
AION_CTX=8192 scripts/aion_demo.sh "Use the full context limit."
```

## Notes

See [docs/AION_DEMO.md](docs/AION_DEMO.md) for benchmark numbers, prompt-format notes, and fallback commands.
