namespace Aion.Gguf.Tools

open System
open System.IO
open System.Text.Json

module Converter =
    let ChatTemplate = "{% for message in messages %}<|{{ message['role'] }}|>{{ message['content'] }}<|end|>{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}"

    let private tokenizerMetadata modelDirectory (config: DecoderConfiguration) =
        let path = Path.Combine(modelDirectory, "tokenizer.json")
        use document = JsonDocument.Parse(File.ReadAllText(path))
        let model = document.RootElement.GetProperty("model")
        let vocabulary = model.GetProperty("vocab")
        let tokens = Array.create config.VocabularySize ""
        for property in vocabulary.EnumerateObject() do
            let id = property.Value.GetInt32()
            if id >= 0 && id < tokens.Length then
                tokens[id] <- property.Name
        let tokenTypes = Array.create config.VocabularySize 1
        match document.RootElement.TryGetProperty("added_tokens") with
        | true, added ->
            for item in added.EnumerateArray() do
                let id = item.GetProperty("id").GetInt32()
                if id >= 0 && id < tokens.Length then
                    tokens[id] <- item.GetProperty("content").GetString()
                    tokenTypes[id] <-
                        match item.TryGetProperty("special") with
                        | true, value when value.GetBoolean() -> 3
                        | _ -> 4
        | _ -> ()
        let missing = tokens |> Array.indexed |> Array.choose (fun (index, token) -> if token = "" then Some index else None)
        if missing.Length > 0 then
            let firstMissing = String.Join(", ", missing |> Array.truncate 10)
            failwith $"tokenizer has missing token IDs, first missing IDs: {firstMissing}"
        let merges =
            match model.TryGetProperty("merges") with
            | true, values ->
                values.EnumerateArray()
                |> Seq.map (fun value ->
                    if value.ValueKind = JsonValueKind.Array then
                        value.EnumerateArray()
                        |> Seq.map (fun part -> part.GetString())
                        |> fun parts -> String.Join(" ", parts)
                    else value.GetString())
                |> Seq.toArray
            | _ -> [||]
        tokens, tokenTypes, merges

    let private metadata bundleDirectory config =
        let tokens, tokenTypes, merges = tokenizerMetadata bundleDirectory config
        [| "general.architecture", GgufString "qwen3"
           "general.name", GgufString "Aion-1.0-Instruct"
           "general.description", GgufString "Aion Edge ONNX bundle converted directly to GGUF"
           "general.file_type", GgufUInt32 2u
           "qwen3.context_length", GgufUInt32(uint32 config.ContextLength)
           "qwen3.embedding_length", GgufUInt32(uint32 config.HiddenSize)
           "qwen3.feed_forward_length", GgufUInt32(uint32 config.IntermediateSize)
           "qwen3.block_count", GgufUInt32(uint32 config.LayerCount)
           "qwen3.attention.head_count", GgufUInt32(uint32 config.AttentionHeads)
           "qwen3.attention.head_count_kv", GgufUInt32(uint32 config.KeyValueHeads)
           "qwen3.attention.key_length", GgufUInt32(uint32 config.HeadSize)
           "qwen3.attention.value_length", GgufUInt32(uint32 config.HeadSize)
           "qwen3.rope.dimension_count", GgufUInt32(uint32 config.HeadSize)
           "qwen3.rope.freq_base", GgufFloat32 config.RopeTheta
           "qwen3.attention.layer_norm_rms_epsilon", GgufFloat32 config.RmsNormEpsilon
           "tokenizer.ggml.model", GgufString "gpt2"
           "tokenizer.ggml.pre", GgufString "qwen2"
           "tokenizer.ggml.tokens", GgufStringArray tokens
           "tokenizer.ggml.token_type", GgufInt32Array tokenTypes
           "tokenizer.ggml.merges", GgufStringArray merges
           "tokenizer.ggml.bos_token_id", GgufUInt32(uint32 config.BosTokenId)
           "tokenizer.ggml.eos_token_id", GgufUInt32(uint32 config.EosTokenId)
           "tokenizer.ggml.padding_token_id", GgufUInt32(uint32 config.PadTokenId)
           "tokenizer.ggml.add_bos_token", GgufBoolean false
           "tokenizer.ggml.add_eos_token", GgufBoolean false
           "tokenizer.chat_template", GgufString ChatTemplate |]

    let private quantPlan name prefix (bundle: Bundle) =
        let node = bundle.FindNode(prefix)
        let width = node.Attributes["K"]
        let rows = node.Attributes["N"]
        let blockBytes = if node.Attributes["bits"] = 8L && node.Attributes["block_size"] = 32L then 34L else 18L
        { Name = name
          Dimensions = [| rows; width |]
          TensorType = if blockBytes = 34L then 8u else 2u
          Length = rows * (width / 32L) * blockBytes
          Load = fun () ->
              let tensor = Onnx.convertQuantized bundle prefix
              tensor.Data }

    let private f32Plan name source (bundle: Bundle) =
        let tensor = bundle.GetTensor(source)
        let elementCount = tensor.Dimensions |> Array.fold (*) 1L
        { Name = name
          Dimensions = tensor.Dimensions
          TensorType = 0u
          Length = elementCount * 4L
          Load = fun () -> Onnx.asFloat32 bundle source }

    let convert modelDirectory outputPath maxLayers dryRun verbose =
        if not (Directory.Exists(modelDirectory)) then failwith $"model directory not found: {modelDirectory}"
        let model = Onnx.loadModel (Path.Combine(modelDirectory, "model.onnx"))
        let bundle = Bundle(modelDirectory, model)
        let config = Onnx.readConfiguration modelDirectory bundle
        let layers = maxLayers |> Option.defaultValue config.LayerCount |> min config.LayerCount
        let plans = ResizeArray<TensorPlan>()
        plans.Add(quantPlan "token_embd.weight" "lm_head" bundle)
        for layer in 0 .. layers - 1 do
            let prefix = $"model.layers.{layer}"
            plans.Add(f32Plan ($"blk.{layer}.attn_norm.weight") $"{prefix}.input_layernorm.weight" bundle)
            plans.Add(quantPlan ($"blk.{layer}.attn_q.weight") $"{prefix}.self_attn.q_proj" bundle)
            plans.Add(f32Plan ($"blk.{layer}.attn_q_norm.weight") $"{prefix}.self_attn.q_norm.weight" bundle)
            plans.Add(quantPlan ($"blk.{layer}.attn_k.weight") $"{prefix}.self_attn.k_proj" bundle)
            plans.Add(f32Plan ($"blk.{layer}.attn_k_norm.weight") $"{prefix}.self_attn.k_norm.weight" bundle)
            plans.Add(quantPlan ($"blk.{layer}.attn_v.weight") $"{prefix}.self_attn.v_proj" bundle)
            plans.Add(quantPlan ($"blk.{layer}.attn_output.weight") $"{prefix}.self_attn.o_proj" bundle)
            plans.Add(f32Plan ($"blk.{layer}.ffn_norm.weight") $"{prefix}.post_attention_layernorm.weight" bundle)
            plans.Add(quantPlan ($"blk.{layer}.ffn_gate.weight") $"{prefix}.mlp.gate_proj" bundle)
            plans.Add(quantPlan ($"blk.{layer}.ffn_down.weight") $"{prefix}.mlp.down_proj" bundle)
            plans.Add(quantPlan ($"blk.{layer}.ffn_up.weight") $"{prefix}.mlp.up_proj" bundle)
        plans.Add(f32Plan "output_norm.weight" "model.norm.weight" bundle)

        if verbose then
            plans |> Seq.iter (fun plan -> printfn "%-38s [%s] type=%d bytes=%d" plan.Name (String.Join(", ", plan.Dimensions)) plan.TensorType plan.Length)

        if dryRun then
            plans |> Seq.iter (fun plan -> plan.Load() |> ignore)
            printfn "dry run complete: %d tensors, Python-free ONNX/GGUF path" plans.Count
        else
            Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(outputPath))) |> ignore
            Gguf.write outputPath (metadata modelDirectory config) (plans.ToArray())
            printfn "wrote %s" outputPath
