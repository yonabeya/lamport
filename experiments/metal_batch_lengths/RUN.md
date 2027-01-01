# Reproduction

[Design and fixed split](PROTOCOL.md) · [Challenge 2](../../HACKATHON.md#2-calibrate-your-gpu)

Start in the Lamport root. The analysis needs no GPU. Use Python 3.12,
this checkout's Rust extension, and a new directory for derived files.
All model inputs, weights and native build outputs stay outside this
repository. Run Python with assertions enabled.

```sh
uv sync --locked
uv run --no-sync maturin develop --uv --release --locked
e=experiments/metal_batch_lengths
m=m5-ultra-80-fp16
out=$(mktemp -d)
uv run --no-sync lamport check "machines/$m.yaml"
uv run --no-sync python "$e/length_profile.py"
uv run --no-sync lamport calibrate kit "machines/$m.yaml" > "$out/template.yaml"
uv run --no-sync python "$e/length_replay.py" kit "$out"
uv run --no-sync lamport calibrate fit "$out/measurements.yaml" -o "$out/$m.calib.yaml"
uv run --no-sync python "$e/length_replay.py" freeze "$out"
uv run --no-sync python -m pytest -q "$e"
rev=de4a684d1f24b73cd6fafbf26d98c7151c18b44c
uv run --no-sync python "$e/length_replay.py" heldout "$out/heldout.yaml" "$rev"
diff "$e/heldout.yaml" "$out/heldout.yaml"
uv run --no-sync python experiments/hackathon/score.py calibration "$out/$m.calib.yaml" "$out/heldout.yaml"
uv run --no-sync python "$e/length_report.py"
```

The kit reads only the device and fit directories. Freezing uses shapes
with missing values in memory. The held-out files can be absent. The
report checks regenerated predictions against the frozen file to a
relative tolerance of 1e−8.

## Build on the measuring Mac

Hardware and software used here were one 80-core Apple M5 Ultra,
96 GiB, macOS 27.3 (26C62), system Metal and MPS, arm64, Apple clang
21.0.0, CMake 4.5.2, Python 3.12.13 and Lamport 0.5.0. The probe from
[#466](https://github.com/inferphysics/lamport/pull/466) has identity checks
for a 20-core Pro. Adjust just these checks and strings in a temporary
copy, leaving its kernels, traversal and numeric checks intact.

```sh
root="$PWD"
e="$root/experiments/metal_batch_lengths"
s=$(mktemp -d)
cd "$s"
mkdir bench
sed -e 's/M5 Pro/M5 Ultra/g' -e 's/cores == 20/cores == 80/' -e 's/20-core/80-core/' \
  "$root/experiments/m5_pro/capture.swift" > bench/f16.swift
xcrun swiftc -O -module-cache-path "$s/swift-modules" bench/f16.swift -o bench/f16

git clone --depth 1 --branch v1.3.0 https://github.com/ggml-org/llama.cpp.git llama
git -C llama rev-parse HEAD > source-rev
test "$(cat source-rev)" = f1abd29bce8675f9c57a8d970e8a520b37f87b2a
cmake -S llama -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
  -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF \
  -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_CCACHE=OFF -DGGML_NATIVE=ON
cmake --build build --target llama -j 6
c++ -std=c++17 -O3 -Wall -Wextra -Werror -isystem llama/include \
  -isystem llama/ggml/include "$e/capture.cpp" -Lbuild/bin \
  -Wl,-rpath,"$s/build/bin" -lllama -o bench/capture
```

For the conversion use a separate environment. This run used PyTorch
2.14.0, Transformers 5.25.1, NumPy 2.4.6, safetensors 0.8.0,
tokenizers 0.23.3, SentencePiece 0.2.3 and the converter's in-tree
GGUF module. The model is [Qwen3-0.6B-Base at da87bfb](https://huggingface.co/Qwen/Qwen3-0.6B-Base/tree/da87bfb608c14b7cf20ba1ce41287e8de496c0cd).
Use exactly the files in [the checkpoint manifest](../metal_arrivals/checkpoint.json).
Keep the directory name. Set `convert` to the Python interpreter in
that environment. No model code is needed.

```sh
"$convert" llama/convert_hf_to_gguf.py Qwen3-0.6B-Base --outtype f16 --outfile q3-f16.gguf
shasum -a 256 q3-f16.gguf
# f263fcc871b353eecbbbe92a79d63716744af731cc9ecc0e5724e5486f9e85b3
printf '448 0\n960 0\n1472 0\n960 512\n' | bench/capture q3-f16.gguf 2 31
```

## New captures

Use a fresh checkout for new measurements. The records contain only
the structured rows, hardware identification, timestamps and digests.
Keep the engine's stderr logs local. Confirm Metal reports the requested
settings. The program reads a different cache for every stream and checks
positions. Input IDs are fixed in `capture.cpp`. No text is retained.

```sh
mkdir -p data/device
for i in 0 1 2; do bench/f16 "$i" > "data/device/run-$i.json" || exit 1; done
python3.12 "$e/record.py" fit "$s" "$s/data"
```

To analyze new measurements, work in a separate copy with the new
`device/` and `fit/` in place of the archived inputs. Generate its new
machine with `length_profile.py --write` at an absent machine path.
Build and freeze its predictions as above. Preserve the freeze before
executing the second command below. Preserve all attempted split logs
if a capture aborts.

```sh
cd "$s"
python3.12 "$e/record.py" hold "$s" "$s/data"
```

Run the report on the matching measurements and frozen files. A
calibration describes one engine, device and timing procedure. Keep
the original files together when reproducing the published score.
