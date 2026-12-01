namespace Aion.Gguf.Tools

open System
open System.Buffers.Binary
open System.IO
open System.Text.Json

module Onnx =
    let private required map key =
        match Map.tryFind key map with
        | Some value -> value
        | None -> failwith $"missing MatMulNBits attribute {key}"

    let private elements (tensor: OnnxTensor) =
        tensor.Dimensions |> Array.fold (*) 1L

    let private elementSize dataType =
        match dataType with
        | 1 -> 4
        | 2 | 3 -> 1
        | 6 -> 4
        | 7 -> 8
        | 10 -> 2
        | value -> failwith $"unsupported ONNX tensor dtype {value}"

    let loadModel path =
        let bytes = File.ReadAllBytes(path)
        Proto.readModel bytes

    let tensorData (bundle: Bundle) name =
        let tensor = bundle.GetTensor(name)
        let bytes = bundle.ReadTensor(tensor)
        let expected = elements tensor * int64 (elementSize tensor.DataType)
        if int64 bytes.Length <> expected then
            failwith $"{name}: expected {expected} data bytes, got {bytes.Length}"
        tensor, bytes

    let private halfBytesToSingleBytes (bytes: byte array) =
        let output = Array.zeroCreate<byte> (bytes.Length * 2)
        for index in 0 .. (bytes.Length / 2) - 1 do
            let half = BitConverter.UInt16BitsToHalf(BinaryPrimitives.ReadUInt16LittleEndian(bytes.AsSpan(index * 2, 2)))
            BinaryPrimitives.WriteSingleLittleEndian(output.AsSpan(index * 4, 4), float32 (half))
        output

    let asFloat32 (bundle: Bundle) name =
        let tensor, bytes = tensorData bundle name
        match tensor.DataType with
        | 1 -> bytes
        | 10 -> halfBytesToSingleBytes bytes
        | value -> failwith $"cannot convert ONNX dtype {value} to float32 for {name}"

    let private scaleToHalfBytes dataType (bytes: byte array) =
        match dataType with
        | 10 -> bytes
        | 1 ->
            let output = Array.zeroCreate<byte> (bytes.Length / 2)
            for index in 0 .. (bytes.Length / 4) - 1 do
                let value = BitConverter.ToSingle(bytes, index * 4)
                BinaryPrimitives.WriteHalfLittleEndian(output.AsSpan(index * 2, 2), Half.op_Explicit(value))
            output
        | value -> failwith $"unsupported ONNX scale dtype {value}"

    let private requireWidth (prefix: string) (width: int64) (blockSize: int64) (quantization: string) =
        if width % blockSize <> 0L then
            failwith $"{prefix}: {quantization} requires K divisible by {blockSize}, got K={width}"

    let private unpack (packed: byte array) (bits: int64) (blockSize: int) =
        match bits with
        | 8L -> packed
        | 4L ->
            let unpacked = Array.zeroCreate<byte> (packed.Length * 2)
            for index in 0 .. packed.Length - 1 do
                unpacked[index * 2] <- packed[index] &&& 0x0Fuy
                unpacked[index * 2 + 1] <- packed[index] >>> 4
            unpacked
        | 2L ->
            let unpacked = Array.zeroCreate<byte> (packed.Length * 4)
            for index in 0 .. packed.Length - 1 do
                for valueIndex in 0 .. 3 do
                    unpacked[index * 4 + valueIndex] <- (packed[index] >>> (valueIndex * 2)) &&& 0x03uy
            unpacked
        | value -> failwith $"unsupported quantization bits: {value}"

    let private quantizeF32ToQ4 (data: byte array) width n =
        requireWidth "tensor" width 32L "Q4_0"
        let blocksPerRow = width / 32L
        let output = Array.zeroCreate<byte> (int n * int blocksPerRow * 18)
        let mutable outputPosition = 0
        for row in 0 .. int n - 1 do
            for block in 0 .. int blocksPerRow - 1 do
                let values = Array.zeroCreate<float32> 32
                let maxIndex = ref -1
                let maxMagnitude = ref 0.0f
                for index in 0 .. 31 do
                    let source = (row * int width + block * 32 + index) * 4
                    let value = BitConverter.ToSingle(data, source)
                    values[index] <- value
                    if MathF.Abs(value) > !maxMagnitude then
                        maxMagnitude := MathF.Abs(value)
                        maxIndex := index
                let maxValue = if !maxIndex >= 0 then values[!maxIndex] else 0.0f
                let scale = maxValue / -8.0f
                BinaryPrimitives.WriteHalfLittleEndian(output.AsSpan(outputPosition, 2), Half.op_Explicit(scale))
                outputPosition <- outputPosition + 2
                let codes = Array.zeroCreate<byte> 32
                for index in 0 .. 31 do
                    let quantized =
                        if scale <> 0.0f then
                            Math.Clamp(int (MathF.Truncate(values[index] / scale + 8.5f)), 0, 15)
                        else
                            8
                    codes[index] <- byte quantized
                for index in 0 .. 15 do
                    output[outputPosition + index] <- codes[index] ||| (codes[index + 16] <<< 4)
                outputPosition <- outputPosition + 16
        output

    let private dequantizedFloat32 (bundle: Bundle) (prefix: string) (node: OnnxNode) =
        let width = required node.Attributes "K"
        let rows = required node.Attributes "N"
        let bits = required node.Attributes "bits"
        let blockSize = required node.Attributes "block_size"
        let weightTensor, weight = tensorData bundle node.Inputs[1]
        let _, scaleBytes = tensorData bundle node.Inputs[2]
        let blocksPerRow = (width + blockSize - 1L) / blockSize
        let expected = int rows * int blocksPerRow * int (blockSize * bits / 8L)
        if weight.Length <> expected then
            failwith $"{prefix}: expected packed shape payload {expected}, got {weight.Length}"
        let codes = unpack weight bits (int blockSize)
        let result = Array.zeroCreate<byte> (int rows * int width * 4)
        let scales =
            match bundle.GetTensor(node.Inputs[2]).DataType with
            | 10 ->
                let values = Array.zeroCreate<float32> (int rows * int blocksPerRow)
                for index in 0 .. values.Length - 1 do
                    values[index] <- float32 (BitConverter.UInt16BitsToHalf(BinaryPrimitives.ReadUInt16LittleEndian(scaleBytes.AsSpan(index * 2, 2))))
                values
            | 1 ->
                let values = Array.zeroCreate<float32> (int rows * int blocksPerRow)
                Buffer.BlockCopy(scaleBytes, 0, values, 0, scaleBytes.Length)
                values
            | value -> failwith $"unsupported ONNX scale dtype {value}"
        let zeroPoint = 1 <<< (int bits - 1)
        for row in 0 .. int rows - 1 do
            for block in 0 .. int blocksPerRow - 1 do
                let scale = scales[row * int blocksPerRow + block]
                let sourceBase = (row * int blocksPerRow + block) * int blockSize
                for valueIndex in 0 .. int blockSize - 1 do
                    let column = block * int blockSize + valueIndex
                    if column < int width then
                        let value = (float32 (int codes[sourceBase + valueIndex] - zeroPoint)) * scale
                        BinaryPrimitives.WriteSingleLittleEndian(result.AsSpan((row * int width + column) * 4, 4), value)
        result

    let convertQuantized (bundle: Bundle) prefix =
        let node = bundle.FindNode(prefix)
        let bits = required node.Attributes "bits"
        let blockSize = required node.Attributes "block_size"
        let width = required node.Attributes "K"
        let rows = required node.Attributes "N"
        if bits = 8L && blockSize = 32L then
            requireWidth prefix width 32L "Q8_0"
            let _, packed = tensorData bundle node.Inputs[1]
            let scaleTensor, scaleData = tensorData bundle node.Inputs[2]
            let scales = scaleToHalfBytes scaleTensor.DataType scaleData
            let blocksPerRow = width / 32L
            let output = Array.zeroCreate<byte> (int rows * int blocksPerRow * 34)
            let mutable offset = 0
            for row in 0 .. int rows - 1 do
                for block in 0 .. int blocksPerRow - 1 do
                    let scaleIndex = row * int blocksPerRow + block
                    output[offset] <- scales[scaleIndex * 2]
                    output[offset + 1] <- scales[scaleIndex * 2 + 1]
                    let source = scaleIndex * 32
                    for index in 0 .. 31 do
                        output[offset + 2 + index] <- packed[source + index] - 128uy
                    offset <- offset + 34
            { Data = output; Dimensions = [| rows; width |]; TensorType = 8u }
        else
            requireWidth prefix width 32L "Q4_0"
            if bits = 4L && blockSize = 32L then
                let _, packed = tensorData bundle node.Inputs[1]
                let scaleTensor, scaleData = tensorData bundle node.Inputs[2]
                let scales = scaleToHalfBytes scaleTensor.DataType scaleData
                let blocksPerRow = width / 32L
                let output = Array.zeroCreate<byte> (int rows * int blocksPerRow * 18)
                let mutable offset = 0
                for row in 0 .. int rows - 1 do
                    for block in 0 .. int blocksPerRow - 1 do
                        let scaleIndex = row * int blocksPerRow + block
                        output[offset] <- scales[scaleIndex * 2]
                        output[offset + 1] <- scales[scaleIndex * 2 + 1]
                        let source = scaleIndex * 16
                        let values = Array.zeroCreate<byte> 32
                        for index in 0 .. 15 do
                            values[index * 2] <- packed[source + index] &&& 0x0Fuy
                            values[index * 2 + 1] <- packed[source + index] >>> 4
                        for index in 0 .. 15 do
                            output[offset + 2 + index] <- values[index] ||| (values[index + 16] <<< 4)
                        offset <- offset + 18
                { Data = output; Dimensions = [| rows; width |]; TensorType = 2u }
            else
                let data = dequantizedFloat32 bundle prefix node
                { Data = quantizeF32ToQ4 data width rows
                  Dimensions = [| rows; width |]
                  TensorType = 2u }

    let private readInt (element: JsonElement) (key: string) (defaultValue: int) =
        match element.TryGetProperty(key) with
        | true, value -> value.GetInt32()
        | _ -> defaultValue

    let private readSingle (element: JsonElement) (key: string) (defaultValue: float32) =
        match element.TryGetProperty(key) with
        | true, value -> float32 (value.GetDouble())
        | _ -> defaultValue

    let private firstInt (element: JsonElement) =
        if element.ValueKind = JsonValueKind.Array then element[0].GetInt32() else element.GetInt32()

    let readConfiguration bundlePath (bundle: Bundle) =
        let path = Path.Combine(bundlePath, "genai_config.json")
        use document = JsonDocument.Parse(File.ReadAllText(path))
        let root = document.RootElement.GetProperty("model")
        let decoder = root.GetProperty("decoder")
        let getMergedInt (key: string) =
            match decoder.TryGetProperty(key) with
            | true, value -> value.GetInt32()
            | _ -> root.GetProperty(key).GetInt32()
        let mergedString (key: string) =
            match decoder.TryGetProperty(key) with
            | true, value -> float32 (value.GetDouble())
            | _ ->
                match root.TryGetProperty(key) with
                | true, value -> float32 (value.GetDouble())
                | _ -> 1_000_000.0f
        let eos =
            match decoder.TryGetProperty("eos_token_id") with
            | true, value -> firstInt value
            | _ ->
                match root.TryGetProperty("eos_token_id") with
                | true, value -> firstInt value
                | _ -> 200018
        let intermediateSize =
            match decoder.TryGetProperty("intermediate_size") with
            | true, value -> value.GetInt32()
            | _ ->
                match root.TryGetProperty("intermediate_size") with
                | true, value -> value.GetInt32()
                | _ ->
                    let node = bundle.FindNode("model.layers.0.mlp.gate_proj")
                    int node.Attributes["N"]
        { ContextLength = getMergedInt "context_length"
          HiddenSize = getMergedInt "hidden_size"
          IntermediateSize = intermediateSize
          LayerCount = getMergedInt "num_hidden_layers"
          AttentionHeads = getMergedInt "num_attention_heads"
          KeyValueHeads = getMergedInt "num_key_value_heads"
          HeadSize = getMergedInt "head_size"
          RopeTheta = mergedString "rope_theta"
          RmsNormEpsilon =
              match decoder.TryGetProperty("rms_norm_eps") with
              | true, value -> float32 (value.GetDouble())
              | _ -> readSingle root "rms_norm_eps" 1e-6f
          VocabularySize = getMergedInt "vocab_size"
          BosTokenId = readInt decoder "bos_token_id" (readInt root "bos_token_id" 1)
          EosTokenId = eos
          PadTokenId = readInt decoder "pad_token_id" (readInt root "pad_token_id" 199999) }
