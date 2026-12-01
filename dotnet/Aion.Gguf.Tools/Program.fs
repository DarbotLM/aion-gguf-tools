open System
open Aion.Gguf.Tools

let usage () =
    eprintfn "Usage: aion-gguf <model-directory> [--outfile <file>] [--max-layers <count>] [--dry-run] [--verbose]"

[<EntryPoint>]
let main argv =
    try
        let mutable modelDirectory = None
        let mutable outputPath = "aion-q40.gguf"
        let mutable maxLayers = None
        let mutable dryRun = false
        let mutable verbose = false
        let mutable index = 0
        while index < argv.Length do
            match argv[index] with
            | "--outfile" when index + 1 < argv.Length ->
                outputPath <- argv[index + 1]
                index <- index + 2
            | "--max-layers" when index + 1 < argv.Length ->
                let parsed = Int32.Parse(argv[index + 1], Globalization.CultureInfo.InvariantCulture)
                if parsed < 0 then failwith "--max-layers requires a non-negative integer"
                maxLayers <- Some parsed
                index <- index + 2
            | "--dry-run" ->
                dryRun <- true
                index <- index + 1
            | "--verbose" ->
                verbose <- true
                index <- index + 1
            | "-h" | "--help" ->
                usage ()
                exit 0
            | value when value.StartsWith("--", StringComparison.Ordinal) ->
                failwith $"unknown option: {value}"
            | value ->
                if modelDirectory.IsSome then failwith $"unexpected argument: {value}"
                modelDirectory <- Some value
                index <- index + 1

        match modelDirectory with
        | None ->
            usage ()
            2
        | Some directory ->
            Converter.convert directory outputPath maxLayers dryRun verbose
            0
    with ex ->
        eprintfn "aion-gguf: %s" ex.Message
        1
