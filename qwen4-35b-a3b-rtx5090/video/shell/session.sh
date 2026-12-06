#!/usr/bin/env bash
# The shell session that gets recorded: real commands against the running server, nothing sped up.
HERE=$(cd "$(dirname "$0")" && pwd)
chat() { python3 "$HERE/chat.py" "$1"; }
# show a command the way a shell echoes it as it is typed, then run it
run() {
  printf '\033[1;32m$\033[0m '
  local s="$1" i
  for ((i = 0; i < ${#s}; i++)); do printf '%s' "${s:i:1}"; sleep 0.012; done
  printf '\n'
  eval "$1"
}
clear
run "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"
sleep 0.6
run "chat 'Explain how a GPU runs an LLM one token at a time. About 450 words.'"
sleep 0.9
run "chat 'Generate 40 user records as a JSON array, one per line: id, name, email, city, active, score.'"
sleep 1.8
