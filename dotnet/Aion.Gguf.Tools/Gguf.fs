namespace Aion.Gguf.Tools

open System
open System.IO
open System.Text

type GgufValue =
    | GgufUInt32 of uint32
    | GgufInt32 of int32
    | GgufFloat32 of float32
    | GgufBoolean of bool
    | GgufString of string
    | GgufStringArray of string array
    | GgufInt32Array of int32 array

module Gguf =
    let Alignment = 32L

    let private writeUInt32 (writer: BinaryWriter) (value: uint32) = writer.Write(value)
    let private writeUInt64 (writer: BinaryWriter) (value: uint64) = writer.Write(value)

    let private writeString (writer: BinaryWriter) (value: string) =
        let bytes = Encoding.UTF8.GetBytes(value)
        writeUInt64 writer (uint64 bytes.LongLength)
        writer.Write(bytes)

    let private valueType =
        function
        | GgufUInt32 _ -> 4u
        | GgufInt32 _ -> 5u
        | GgufFloat32 _ -> 6u
        | GgufBoolean _ -> 7u
        | GgufString _ -> 8u
        | GgufStringArray _ | GgufInt32Array _ -> 9u

    let private writeScalar (writer: BinaryWriter) =
        function
        | GgufUInt32 value -> writeUInt32 writer value
        | GgufInt32 value -> writer.Write(value)
        | GgufFloat32 value -> writer.Write(value)
        | GgufBoolean value -> writer.Write(if value then 1uy else 0uy)
        | GgufString value -> writeString writer value
        | GgufStringArray values ->
            writeUInt32 writer 8u
            writeUInt64 writer (uint64 values.LongLength)
            values |> Array.iter (writeString writer)
        | GgufInt32Array values ->
            writeUInt32 writer 5u
            writeUInt64 writer (uint64 values.LongLength)
            values |> Array.iter (fun value -> writer.Write(value))

    let private align position =
        let remainder = position % Alignment
        if remainder = 0L then position else position + (Alignment - remainder)

    let private expectedLength plan =
        let expected =
            if plan.TensorType = 0u then
                plan.Dimensions |> Array.fold (*) 1L
                |> (*) 4L
            else
                let rows, width =
                    if plan.Dimensions.Length = 2 then plan.Dimensions[0], plan.Dimensions[1] else 1L, plan.Dimensions[0]
                let blockBytes, blockSize =
                    if plan.TensorType = 2u then 18L, 32L
                    elif plan.TensorType = 8u then 34L, 32L
                    else failwith $"unsupported GGUF tensor type {plan.TensorType}"
                rows * (width / blockSize) * blockBytes
        if plan.Length <> expected then
            failwith $"{plan.Name}: planned length {plan.Length} does not match {expected}"

    let write (outputPath: string) (metadata: (string * GgufValue) array) (tensors: TensorPlan array) =
        tensors |> Array.iter expectedLength
        let temporaryPath = outputPath + "." + Guid.NewGuid().ToString("N") + ".tmp"
        try
            let emit () =
                use stream = File.Create(temporaryPath)
                use writer = new BinaryWriter(stream, Encoding.UTF8, false)
                writer.Write(0x46554747u)
                writeUInt32 writer 3u
                writeUInt64 writer (uint64 tensors.LongLength)
                writeUInt64 writer (uint64 metadata.LongLength)

                for key, value in metadata do
                    writeString writer key
                    writeUInt32 writer (valueType value)
                    writeScalar writer value

                let mutable offset = 0L
                for tensor in tensors do
                    writeString writer tensor.Name
                    writeUInt32 writer (uint32 tensor.Dimensions.Length)
                    tensor.Dimensions |> Array.rev |> Array.iter (uint64 >> writeUInt64 writer)
                    writeUInt32 writer tensor.TensorType
                    writeUInt64 writer (uint64 offset)
                    offset <- offset + tensor.Length

                let aligned = align stream.Position
                while stream.Position < aligned do
                    writer.Write(0uy)

                for tensor in tensors do
                    let data = tensor.Load()
                    if int64 data.LongLength <> tensor.Length then
                        failwith $"{tensor.Name}: loaded {data.LongLength} bytes, expected {tensor.Length}"
                    writer.Write(data)
                writer.Flush()
                stream.Flush(true)

            emit()
            File.Move(temporaryPath, outputPath, true)
        finally
            if File.Exists(temporaryPath) then File.Delete(temporaryPath)
