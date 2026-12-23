#!/bin/sh
# The converter turns a tokenizer.json carrying Qwen3's regex (letters without
# marks) into the "qwen3" pre-type, which encodes Unicode under the NFC check.
# Before, it wrote "qwen35-ascii", and every non-ASCII prompt encoded to nothing.
# Fixture: a byte-level vocabulary of a, Ã, ©, and the merge "Ã ©" (é in UTF-8).
# Run from the repository root after `make qwen35_to_gguf qwen35_tokenize`.
set -eu
d=$(mktemp -d "${TMPDIR:-/tmp}/qwen35tok.XXXXXX")
trap 'rm -r "$d"' EXIT
cat > "$d/tokenizer.json" <<'EOF'
{"model":{"type":"BPE","vocab":{"a":0,"Ã":1,"©":2,"Ã©":3},"merges":["Ã ©"]},
 "normalizer":{"type":"NFC"},
 "pre_tokenizer":{"type":"Sequence","pretokenizers":[
  {"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},
  {"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}]},
 "added_tokens":[]}
EOF
./qwen35_to_gguf --tokenizer "$d/tokenizer.json" "$d/tok.gguf" > /dev/null
printf '%s\n' '{"id":"ascii","prompt":"a"}' '{"id":"latin","prompt":"aé"}' | ./qwen35_tokenize "$d/tok.gguf" > "$d/ids"
printf 'ascii\t0\nlatin\t0 3\n' | cmp - "$d/ids"
echo "PASS: Qwen3's regex converts to a tokenizer that encodes é as one merged token"
