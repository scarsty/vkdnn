param(
    [Parameter(Mandatory = $true)][string]$Tools,
    [Parameter(Mandatory = $true)][string]$Source,
    [Parameter(Mandatory = $true)][string]$Output,
    [switch]$Index64,
    [switch]$Weights,
    [switch]$SoftmaxVector,
    [switch]$SoftmaxBackward,
    [switch]$CrossEntropyAligned,
    [switch]$CrossEntropyBinary,
    [switch]$PointFilter,
    [ValidateSet('tail', 'k16', 'plain', 'reuse', 'packed', 'direct')][string]$NnTile
)

$ErrorActionPreference = 'Stop'

function Invoke-ShaderTool([string]$Name, [string[]]$Arguments) {
    & (Join-Path $Tools "$Name.exe") @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Name failed with exit code $LASTEXITCODE"
    }
}

# Match the float-controls script mode in cmake/vkdnn.cmake and publish the header only after validation.
$raw = "$Output.raw.spv"
$assemblyFile = "$Output.asm"
$binary = "$Output.spv"
try {
    $flags = @('--target-env=vulkan1.2', '-O')
    if ($Index64) { $flags += '-DVKDNN_INDEX64' }
    if ($NnTile) { $flags += "-DNN_$($NnTile.ToUpperInvariant())" }
    if ($Weights) { $flags += '-DDX_F43_WEIGHTS=1' }
    if ($SoftmaxVector) { $flags += '-DSOFTMAX_VECTOR' }
    if ($SoftmaxBackward) { $flags += '-DSOFTMAX_BACKWARD' }
    if ($CrossEntropyAligned) { $flags += '-DCROSS_ENTROPY_ALIGNED' }
    if ($CrossEntropyBinary) { $flags += '-DCROSS_ENTROPY_BINARY' }
    if ($PointFilter) { $flags += '-DPOINT_FILTER=1' }
    Invoke-ShaderTool glslc ($flags + @($Source, '-o', $raw))
    Invoke-ShaderTool spirv-dis @($raw, '-o', $assemblyFile)

    $assemblyPath = (Get-Item -LiteralPath $assemblyFile).FullName
    $assembly = [IO.File]::ReadAllText($assemblyPath)
    $decorations = foreach ($operation in [regex]::Matches($assembly, '(%[0-9]+) = OpF(?:Mul|Add|Sub) ')) {
        $id = $operation.Groups[1].Value
        if ($assembly -notmatch "OpDecorate $id NoContraction[\r\n]") {
            "               OpDecorate $id NoContraction`n"
        }
    }
    $position = $assembly.IndexOf('               OpDecorate', [StringComparison]::Ordinal)
    if ($position -lt 0) { throw 'No SPIR-V annotation section' }
    $assembly = $assembly.Insert($position, ($decorations -join ''))
    $assembly = $assembly.Replace('OpCapability Shader', "OpCapability SignedZeroInfNanPreserve`n               OpCapability Shader")
    $assembly = $assembly -replace '(OpExecutionMode (%[0-9]+) LocalSize [^\r\n]+)', ('$1' + "`n" + '               OpExecutionMode $2 SignedZeroInfNanPreserve 32')
    [IO.File]::WriteAllText($assemblyPath, $assembly)

    Invoke-ShaderTool spirv-as @('--preserve-numeric-ids', '--target-env', 'spv1.5', $assemblyFile, '-o', $binary)
    Invoke-ShaderTool spirv-val @('--target-env', 'vulkan1.2', $binary)
    $bytes = [IO.File]::ReadAllBytes((Get-Item -LiteralPath $binary).FullName)
    $header = [Text.StringBuilder]::new('{')
    for ($i = 0; $i -lt $bytes.Length; $i += 4) {
        [void]$header.AppendFormat('0x{0:x8},', [BitConverter]::ToUInt32($bytes, $i))
    }
    [void]$header.Append('}')
    Set-Content -LiteralPath $Output -Value $header.ToString() -Encoding Ascii -NoNewline
}
finally {
    foreach ($file in $raw, $assemblyFile, $binary) {
        if (Test-Path -LiteralPath $file) { Remove-Item -LiteralPath $file }
    }
}
