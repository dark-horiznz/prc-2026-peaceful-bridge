#!/bin/bash
# usage: dl_day.sh <outdir> <url1> <url2> ...   (parallel range download of each part, then concatenated in order)
out=$1; shift
mkdir -p "$out"
i=0
for url in "$@"; do
  name=$(basename "$url")
  size=$(curl -sIL "$url" | tr -d '\r' | awk 'tolower($1)=="content-length:"{s=$2} END{print s}')
  N=8; chunk=$(( (size + N - 1) / N ))
  for k in $(seq 0 $((N-1))); do
    s=$(( k * chunk )); e=$(( s + chunk - 1 )); if [ $e -ge $size ]; then e=$(( size - 1 )); fi
    ( curl -s -L --retry 5 --retry-delay 2 -r $s-$e -o "$out/$name.piece$k" "$url" ) &
  done
  wait
  cat $(for k in $(seq 0 $((N-1))); do echo "$out/$name.piece$k"; done) > "$out/$name"
  rm -f "$out/$name".piece*
  echo "done $name $(stat -f%z "$out/$name") bytes (expected $size)"
done
echo ALLDONE
